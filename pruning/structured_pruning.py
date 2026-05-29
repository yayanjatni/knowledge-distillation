"""
Structured Pruning — Channel/Filter Pruning

Removes entire filters/channels rather than individual weights.
Enables actual speedup on hardware.

Techniques:
- L1-norm based filter pruning (Li et al., 2017)
- Network slimming via BN scaling factors (Liu et al., 2017)
- Fine-tuning after pruning
"""

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import numpy as np
from copy import deepcopy
from typing import Dict, List, Optional, Tuple


class L1FilterPruning:
    """
    L1-norm based filter pruning (Li et al., 2017).

    Prunes convolutional filters with smallest L1-norm.
    Entire filters (input and output channels) are removed.
    """

    def __init__(
        self,
        model: nn.Module,
        pruning_ratio: float = 0.5,
        skip_last: bool = True,
    ):
        """
        Args:
            model: Model to prune
            pruning_ratio: Fraction of filters to prune per layer (0.0 to 1.0)
            skip_last: If True, skip the last layer (classifier)
        """
        self.original_model = deepcopy(model)
        self.model = model
        self.pruning_ratio = pruning_ratio
        self.skip_last = skip_last
        self.conv_layers = self._get_prunable_convs()

    def _get_prunable_convs(self) -> List[Tuple[str, nn.Conv2d]]:
        """Get list of (name, module) for convolutional layers."""
        convs = []
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                convs.append((name, module))
        if self.skip_last and len(convs) > 1:
            convs = convs[:-1]
        return convs

    def _prune_single_conv(self, conv: nn.Conv2d):
        """
        Prune filters of a single conv layer based on L1-norm.
        """
        l1_norm = conv.weight.data.abs().sum(dim=(1, 2, 3))
        num_filters = l1_norm.size(0)
        num_keep = max(1, int(num_filters * (1 - self.pruning_ratio)))

        _, keep_indices = torch.topk(l1_norm, num_keep)

        mask = torch.zeros_like(l1_norm, dtype=torch.bool)
        mask[keep_indices] = True

        with torch.no_grad():
            conv.weight.data[~mask] = 0.0
            if conv.bias is not None:
                conv.bias.data[~mask] = 0.0

        return mask, keep_indices

    def apply(self) -> nn.Module:
        """Apply filter pruning to all convolutional layers."""
        print("Applying L1-norm filter pruning...")

        for name, conv in self.conv_layers:
            if conv.out_channels <= 1:
                continue
            mask, keep_idx = self._prune_single_conv(conv)
            n_pruned = (~mask).sum().item()
            n_total = mask.size(0)
            print(f"  {name}: pruned {n_pruned}/{n_total} filters ({100 * n_pruned / n_total:.1f}%)")

        return self.model

    def remove_pruned_filters(self) -> nn.Module:
        """
        Construct a new model with physically removed filters.
        Creates thinner layers for actual speedup.
        """
        for name, conv in self.conv_layers:
            l1_norm = conv.weight.data.abs().sum(dim=(1, 2, 3))
            keep_mask = l1_norm > 0

            if keep_mask.sum() == l1_norm.size(0):
                continue

            kept_weights = conv.weight.data[keep_mask]
            kept_bias = conv.bias.data[keep_mask] if conv.bias is not None else None

            new_conv = nn.Conv2d(
                in_channels=conv.in_channels,
                out_channels=int(keep_mask.sum()),
                kernel_size=conv.kernel_size,
                stride=conv.stride,
                padding=conv.padding,
                dilation=conv.dilation,
                groups=conv.groups,
                bias=conv.bias is not None,
            )

            new_conv.weight.data.copy_(kept_weights)
            if kept_bias is not None:
                new_conv.bias.data.copy_(kept_bias)

            parent_name, child_name = name.rsplit(".", 1)
            parent = dict(self.model.named_modules())[parent_name]
            setattr(parent, child_name, new_conv)

        print("Physical filter removal complete.")
        return self.model


class NetworkSlimming:
    """
    Network Slimming (Liu et al., 2017).

    Uses L1 regularization on BatchNorm scaling factors (gamma) during
    training to identify unimportant channels. Channels with small
    scaling factors are pruned.
    """

    def __init__(self, model: nn.Module, sparsity: float = 1e-5):
        """
        Args:
            model: Model with BatchNorm layers
            sparsity: L1 regularization strength for BN gamma
        """
        self.model = model
        self.sparsity = sparsity
        self.bn_layers = []

    def register_bn_layers(self):
        """Identify all BatchNorm layers in the model."""
        self.bn_layers = []
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                self.bn_layers.append((name, module))

    def sparsity_regularization(self) -> torch.Tensor:
        """
        Compute L1 regularization loss on BN gamma (weight) parameters.
        Add this loss to the main training loss.
        """
        reg_loss = 0.0
        for name, bn in self.bn_layers:
            if bn.weight is not None:
                reg_loss += bn.weight.abs().sum()
        return self.sparsity * reg_loss

    def prune_channels(self, pruning_ratio: float = 0.5):
        """
        Prune channels based on BN gamma magnitude.

        Args:
            pruning_ratio: Fraction of channels to prune
        """
        self.register_bn_layers()

        all_gammas = []
        bn_info = []

        for name, bn in self.bn_layers:
            if bn.weight is not None:
                gamma = bn.weight.data.abs()
                all_gammas.append(gamma.view(-1))
                bn_info.append((name, bn, gamma))

        all_gammas = torch.cat(all_gammas)
        threshold = np.percentile(all_gammas.cpu().numpy(), pruning_ratio * 100)

        print(f"Network Slimming: pruning channels with |gamma| < {threshold:.6f}")

        for name, bn, gamma in bn_info:
            keep_mask = gamma >= threshold
            n_pruned = (~keep_mask).sum().item()
            if n_pruned > 0:
                print(f"  {name}: pruned {n_pruned}/{gamma.size(0)} channels")
                bn.weight.data[~keep_mask] = 0.0
                bn.bias.data[~keep_mask] = 0.0


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Structured Pruning")
    parser.add_argument("--model", type=str, required=True, help="Path to model")
    parser.add_argument("--method", type=str, default="l1",
                        choices=["l1", "slimming"], help="Pruning method")
    parser.add_argument("--ratio", type=float, default=0.5, help="Pruning ratio")
    parser.add_argument("--sparsity", type=float, default=1e-5,
                        help="BN sparsity regularization weight (slimming)")
    parser.add_argument("--output", type=str, default="pruned_structured.pt")
    args = parser.parse_args()

    model = torch.load(args.model, map_location="cpu")

    if args.method == "l1":
        pruner = L1FilterPruning(model, pruning_ratio=args.ratio)
        pruner.apply()
    elif args.method == "slimming":
        slimmer = NetworkSlimming(model, sparsity=args.sparsity)
        slimmer.prune_channels(pruning_ratio=args.ratio)

    torch.save(model.state_dict(), args.output)
    print(f"Pruned model saved to {args.output}")


if __name__ == "__main__":
    main()
