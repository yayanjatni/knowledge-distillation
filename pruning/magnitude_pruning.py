"""
Magnitude-based Weight Pruning

Unstructured pruning that removes individual weights based on magnitude.
Supports:
- Global and local unstructured pruning
- Layer-wise sparsity targets
- Gradual pruning schedule
- Lottery Ticket Hypothesis (LTH) rewinding
"""

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import numpy as np
import copy
from typing import Dict, List, Optional, Tuple, Union


class MagnitudePruning:
    """
    Magnitude-based unstructured weight pruning.

    Prunes weights with the smallest absolute values, setting them to zero.
    Supports both global (across all layers) and local (per-layer) pruning.
    """

    def __init__(
        self,
        model: nn.Module,
        pruning_ratio: float = 0.5,
        global_pruning: bool = False,
        prune_biases: bool = False,
        exclude_layers: Optional[List[str]] = None,
    ):
        """
        Args:
            model: PyTorch model to prune
            pruning_ratio: Fraction of weights to prune (0.0 to 1.0)
            global_pruning: If True, prune globally across all layers
            prune_biases: If True, also prune bias parameters
            exclude_layers: List of layer name patterns to exclude
        """
        self.model = model
        self.pruning_ratio = pruning_ratio
        self.global_pruning = global_pruning
        self.prune_biases = prune_biases
        self.exclude_layers = exclude_layers or []
        self.pruning_applied = False
        self.sparsity_per_layer = {}

    def _should_prune(self, name: str) -> bool:
        """Check if a parameter should be pruned."""
        for exclude in self.exclude_layers:
            if exclude in name:
                return False
        if ".bias" in name and not self.prune_biases:
            return False
        return ".weight" in name or (".bias" in name and self.prune_biases)

    def _get_prunable_params(self) -> List[Tuple[str, nn.Module, str]]:
        """Get list of (name, module, param_name) tuples for prunable parameters."""
        params = []
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
                if self._should_prune(name):
                    params.append((name, module, "weight"))
                    if self.prune_biases and hasattr(module, "bias") and module.bias is not None:
                        params.append((name, module, "bias"))
        return params

    def _global_prune(self):
        """Apply global magnitude pruning across all prunable parameters."""
        params = self._get_prunable_params()

        # Collect all weights
        all_weights = []
        for _, module, param_name in params:
            all_weights.append(module._parameters[param_name].data.abs().view(-1))

        all_weights = torch.cat(all_weights)
        k = int(self.pruning_ratio * all_weights.numel())
        if k == 0:
            return

        # Find threshold
        threshold, _ = torch.kthvalue(all_weights, k)
        if k < all_weights.numel():
            threshold = all_weights.kthvalue(k).values

        # Apply pruning
        for name, module, param_name in params:
            param = module._parameters[param_name].data
            mask = param.abs() >= threshold
            prune.custom_from_mask(module, name=param_name, mask=mask)
            current_sparsity = 1.0 - mask.float().mean().item()
            self.sparsity_per_layer[name] = current_sparsity

    def _local_prune(self):
        """Apply per-layer magnitude pruning."""
        params = self._get_prunable_params()

        for name, module, param_name in params:
            prune.l1_unstructured(module, name=param_name, amount=self.pruning_ratio)
            # Record sparsity
            param = getattr(module, param_name)
            mask = getattr(module, f"{param_name}_mask")
            self.sparsity_per_layer[name] = 1.0 - mask.float().mean().item()

    def apply(self) -> nn.Module:
        """Apply pruning to the model."""
        if self.global_pruning:
            self._global_prune()
        else:
            self._local_prune()
        self.pruning_applied = True

        # Compute overall sparsity
        total_params = 0
        total_zeros = 0
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                if hasattr(module, "weight_mask"):
                    mask = module.weight_mask
                    total_params += mask.numel()
                    total_zeros += (mask == 0).sum().item()

        overall_sparsity = total_zeros / total_params if total_params > 0 else 0.0
        print(f"Pruning applied. Overall sparsity: {overall_sparsity:.4f} ({100*overall_sparsity:.1f}%)")
        return self.model

    def remove_pruning(self):
        """Permanently remove pruning reparameterization (makes pruning permanent)."""
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
                try:
                    prune.remove(module, "weight")
                except ValueError:
                    pass
                try:
                    prune.remove(module, "bias")
                except ValueError:
                    pass
        print("Pruning reparameterization removed (pruning is now permanent).")

    def get_sparsity_report(self) -> Dict[str, float]:
        """Return per-layer sparsity report."""
        return self.sparsity_per_layer


class GradualPruning:
    """
    Gradual magnitude pruning schedule (Zhu & Gupta, 2017).

    Increases sparsity linearly or exponentially over training steps.
    Supports iterative pruning during training.
    """

    def __init__(
        self,
        model: nn.Module,
        initial_sparsity: float = 0.0,
        final_sparsity: float = 0.9,
        start_step: int = 0,
        end_step: int = 1000,
        schedule: str = "exponential",
        frequency: int = 100,
    ):
        """
        Args:
            model: Model to prune
            initial_sparsity: Starting sparsity level
            final_sparsity: Target sparsity level
            start_step: Training step to begin pruning
            end_step: Training step to reach final sparsity
            schedule: 'exponential' or 'linear' sparsity increase
            frequency: Apply pruning every N steps
        """
        self.model = model
        self.initial_s = initial_sparsity
        self.final_s = final_sparsity
        self.start_step = start_step
        self.end_step = end_step
        self.schedule = schedule
        self.frequency = frequency
        self.current_step = 0

    def _get_target_sparsity(self, step: int) -> float:
        """Compute target sparsity at a given step."""
        if step <= self.start_step:
            return self.initial_s
        if step >= self.end_step:
            return self.final_s

        t = (step - self.start_step) / (self.end_step - self.start_step)

        if self.schedule == "exponential":
            sparsity = self.final_s ** t
        else:  # linear
            sparsity = self.initial_s + (self.final_s - self.initial_s) * t

        return sparsity

    def step(self) -> Optional[float]:
        """
        Call at each training step. Returns target sparsity if pruning was applied.
        """
        self.current_step += 1

        if self.current_step < self.start_step:
            return None

        if (self.current_step - self.start_step) % self.frequency != 0:
            return None

        target_s = self._get_target_sparsity(self.current_step)
        pruner = MagnitudePruning(
            self.model, pruning_ratio=target_s, global_pruning=True
        )
        pruner.apply()
        return target_s


class LotteryTicketHypothesis:
    """
    Lottery Ticket Hypothesis: Iterative pruning with weight rewinding.

    Finds sparse sub-networks that can be trained from scratch
    to similar accuracy as the full network.
    """

    def __init__(self, model: nn.Module, pruning_ratio: float = 0.8):
        self.original_model = model
        self.pruning_ratio = pruning_ratio
        self.initial_state = copy.deepcopy(model.state_dict())

    def find_ticket(self, train_fn, val_fn, iterations=5, epochs_per_iter=50):
        """
        Iteratively prune and re-train to find winning tickets.

        Args:
            train_fn: Callable that trains the model for one epoch
            val_fn: Callable that evaluates the model
            iterations: Number of prune-train iterations
            epochs_per_iter: Training epochs per iteration
        Returns:
            The winning ticket (pruned model)
        """
        model = self.original_model
        current_mask = None

        for it in range(iterations):
            # Train
            for epoch in range(epochs_per_iter):
                train_fn(model)

            # Prune
            pruner = MagnitudePruning(
                model, pruning_ratio=self.pruning_ratio, global_pruning=True
            )
            pruner.apply()

            # Rewind weights to initial values (preserving mask)
            if current_mask is None:
                # First iteration: save the mask
                for name, param in model.named_parameters():
                    if hasattr(param, "mask"):
                        pass
            else:
                # Rewind only masked weights to initial state
                with torch.no_grad():
                    for name, param in model.named_parameters():
                        if name in self.initial_state:
                            param.data.copy_(self.initial_state[name])

            current_sparsity = pruner.get_sparsity_report()
            val_acc = val_fn(model)
            print(
                f"Iter {it + 1}/{iterations} | "
                f"Sparsity: {np.mean(list(current_sparsity.values())):.4f} | "
                f"Val Acc: {val_acc:.2f}%"
            )

        return model


def prune_model(model_path: str, sparsity: float = 0.5, output_path: str = "pruned.pt"):
    """
    CLI-friendly function: load a model, prune it, save it.
    """
    model = torch.load(model_path, map_location="cpu")
    if isinstance(model, dict) and "model_state_dict" in model:
        state_dict = model["model_state_dict"]
        raise ValueError(
            "Loading raw state_dict requires model architecture. "
            "Please load the full model object."
        )

    pruner = MagnitudePruning(model, pruning_ratio=sparsity, global_pruning=True)
    pruner.apply()
    pruner.remove_pruning()
    torch.save(model.state_dict(), output_path)
    print(f"Pruned model saved to {output_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Magnitude-based Weight Pruning")
    parser.add_argument("--model", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--sparsity", type=float, default=0.5, help="Pruning ratio")
    parser.add_argument("--global-prune", action="store_true", help="Use global pruning")
    parser.add_argument("--output", type=str, default="pruned.pt", help="Output path")
    args = parser.parse_args()

    prune_model(args.model, args.sparsity, args.output)


if __name__ == "__main__":
    main()
