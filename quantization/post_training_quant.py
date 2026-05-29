"""
Post-Training Quantization

Implements:
- Dynamic quantization (weights int8, activations float)
- Static quantization (weights + activations int8 with calibration)
- Quantization-Aware Training (QAT) setup
- ONNX export with quantization
"""

import torch
import torch.nn as nn
import torch.quantization as quant
import numpy as np
from typing import Optional, Callable


class PostTrainingQuantization:
    """
    Post-training quantization utilities.

    Supports dynamic, static, and quantization-aware training (QAT).
    """

    def __init__(self, model: nn.Module, device: str = "cpu"):
        """
        Args:
            model: Model to quantize
            device: Target device ('cpu' for quantization)
        """
        self.model = model
        self.device = device
        self.quantized_model = None

    def dynamic_quantization(
        self,
        dtype: torch.dtype = torch.qint8,
        inplace: bool = False,
    ) -> nn.Module:
        """
        Dynamic quantization: weights quantized to int8, activations
        computed in float and dynamically quantized.

        Best for LSTM/RNN/Transformer models where activation ranges
        vary significantly across inputs.

        Args:
            dtype: Quantization dtype (qint8, quint8, etc.)
            inplace: Modify model in-place
        Returns:
            Quantized model
        """
        print("Applying dynamic quantization (weights int8)...")

        # Specify which modules to quantize
        qconfig = quant.QConfig(
            weight=quant.default_dynamic_weight_observer,
            activation=quant.default_dynamic_activation_observer,
        )

        self.model.qconfig = qconfig

        modules_to_quantize = {nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d}

        quantized_model = quant.quantize_dynamic(
            self.model,
            qconfig_spec=modules_to_quantize,
            dtype=dtype,
            inplace=inplace,
        )

        self.quantized_model = quantized_model

        # Report size reduction
        orig_size = sum(p.numel() * p.element_size() for p in self.model.parameters())
        if not inplace:
            quant_size = sum(
                p.numel() * (p.element_size() if not p.is_quantized else 1)
                for p in quantized_model.parameters()
            )
            ratio = (1 - quant_size / orig_size) * 100
            print(f"  Original size: {orig_size / 1024:.1f} KB")
            print(f"  Quantized size: {quant_size / 1024:.1f} KB")
            print(f"  Reduction: {ratio:.1f}%")

        return quantized_model

    @staticmethod
    def _get_default_qconfig():
        """Get default quantization configuration for static quantization."""
        return quant.QConfig(
            weight=quant.default_weight_observer,
            activation=quant.default_activation_observer,
        )

    def _fuse_modules(self):
        """Fuse compatible modules for quantization (e.g., Conv+BN+ReLU)."""
        # Common fusion patterns
        for module_name, module in self.model.named_children():
            if isinstance(module, nn.Sequential):
                fusions = []
                prev = None
                for i, (name, child) in enumerate(module.named_children()):
                    if isinstance(child, (nn.Conv2d, nn.Linear)):
                        prev = (module_name, name)
                    elif isinstance(child, nn.BatchNorm2d) and prev is not None:
                        fusions.append(
                            {prev[0]: prev[1], module_name: name}
                        )
                        # Simplified: in practice need Conv+BN+ReLU triplets
                    elif isinstance(child, nn.ReLU) and prev is not None:
                        pass  # Will fuse in full implementation

        # Use torch.quantization.fuse_modules for actual fusion
        try:
            # Example fusion for common models
            self.model = quant.fuse_modules(
                self.model,
                [["conv1", "bn1", "relu"]],
                inplace=True,
            )
            print("Model modules fused for quantization.")
        except Exception as e:
            print(f"Module fusion skipped: {e}")

    def prepare_static_quantization(self) -> nn.Module:
        """
        Prepare model for static quantization (insert observers).

        Returns:
            Model with observers inserted (ready for calibration)
        """
        print("Preparing model for static quantization...")

        # Set quantization config
        self.model.qconfig = quant.get_default_qconfig("fbgemm")

        # Fuse modules
        self._fuse_modules()

        # Prepare
        prepared_model = quant.prepare(self.model, inplace=False)
        self.quantized_model = prepared_model

        return prepared_model

    def calibrate(self, calibration_loader: torch.utils.data.DataLoader, num_batches: int = 100):
        """
        Run calibration data through the prepared model to determine
        activation quantization ranges.

        Args:
            calibration_loader: DataLoader with representative data
            num_batches: Number of batches to use for calibration
        """
        if self.quantized_model is None:
            raise RuntimeError("Call prepare_static_quantization() first.")

        print(f"Calibrating with {num_batches} batches...")
        self.quantized_model.eval()

        with torch.no_grad():
            for i, (inputs, _) in enumerate(calibration_loader):
                if i >= num_batches:
                    break
                self.quantized_model(inputs)

        print("Calibration complete.")

    def convert_to_static_quantized(self) -> nn.Module:
        """
        Convert calibrated model to statically quantized model.

        Returns:
            Quantized model
        """
        if self.quantized_model is None:
            raise RuntimeError("Call prepare_static_quantization() first.")

        self.quantized_model = quant.convert(self.quantized_model, inplace=False)
        print("Static quantization conversion complete.")
        return self.quantized_model


class QuantizationAwareTraining:
    """
    Quantization-Aware Training (QAT).

    Simulates quantization during training (fake quantization) so the
    model learns to compensate for quantization effects.
    """

    def __init__(self, model: nn.Module, learning_rate: float = 1e-3):
        self.model = model
        self.learning_rate = learning_rate
        self.optimizer = None

    def setup_qat(self):
        """
        Prepare model for quantization-aware training.
        """
        print("Setting up Quantization-Aware Training...")

        # Set QAT config
        self.model.qconfig = quant.get_default_qat_qconfig("fbgemm")

        # Fuse modules
        try:
            self.model = quant.fuse_modules_qat(
                self.model,
                [["conv1", "bn1", "relu"]],
                inplace=True,
            )
        except Exception:
            pass

        # Prepare for QAT
        self.model = quant.prepare_qat(self.model, inplace=False)

        # Setup optimizer
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=self.learning_rate,
            momentum=0.9,
            weight_decay=1e-4,
        )

        print("QAT setup complete. Model is ready for training with fake quantization.")
        return self.model

    def train_epoch(self, train_loader):
        """Train for one epoch with QAT."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        criterion = nn.CrossEntropyLoss()

        for inputs, targets in train_loader:
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        avg_loss = total_loss / total
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy

    def convert_to_quantized(self) -> nn.Module:
        """
        Convert QAT model to fully quantized model.
        """
        self.model.eval()
        quantized_model = quant.convert(self.model, inplace=False)
        print("QAT model converted to quantized inference model.")
        return quantized_model


class ONNXQuantization:
    """
    ONNX export with quantization support.
    """

    def __init__(self, model: nn.Module, dummy_input: torch.Tensor):
        self.model = model
        self.dummy_input = dummy_input

    def export_to_onnx(
        self,
        path: str = "model.onnx",
        opset_version: int = 13,
    ):
        """
        Export model to ONNX format.
        """
        self.model.eval()
        torch.onnx.export(
            self.model,
            self.dummy_input,
            path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        )
        print(f"Model exported to {path}")

    @staticmethod
    def quantize_onnx_model(
        onnx_path: str,
        quantized_path: str = "model_quantized.onnx",
    ):
        """
        Apply dynamic quantization to an ONNX model.
        Requires onnxruntime.
        """
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
        except ImportError:
            print("onnxruntime not installed. Install with: pip install onnxruntime")
            return

        quantize_dynamic(
            onnx_path,
            quantized_path,
            weight_type=QuantType.QInt8,
        )
        print(f"ONNX model quantized and saved to {quantized_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Post-Training Quantization")
    parser.add_argument("--model", type=str, required=True, help="Path to model")
    parser.add_argument("--method", type=str, default="dynamic",
                        choices=["dynamic", "static", "qat", "onnx"])
    parser.add_argument("--output", type=str, default="quantized.pt")
    parser.add_argument("--calibration-batches", type=int, default=100)
    args = parser.parse_args()

    model = torch.load(args.model, map_location="cpu")
    model.eval()

    if args.method == "dynamic":
        qt = PostTrainingQuantization(model)
        quantized = qt.dynamic_quantization()
        torch.save(quantized.state_dict(), args.output)
        print(f"Dynamic quantized model saved to {args.output}")

    elif args.method == "static":
        qt = PostTrainingQuantization(model)
        prepared = qt.prepare_static_quantization()

        from methods.logit_distill import get_cifar_loaders
        train_loader, _ = get_cifar_loaders(batch_size=32)
        qt.calibrate(train_loader, num_batches=args.calibration_batches)
        quantized = qt.convert_to_static_quantized()
        torch.save(quantized.state_dict(), args.output)
        print(f"Static quantized model saved to {args.output}")

    elif args.method == "qat":
        from methods.logit_distill import get_cifar_loaders
        train_loader, val_loader = get_cifar_loaders()

        qat = QuantizationAwareTraining(model)
        qat_model = qat.setup_qat()

        for epoch in range(5):
            train_loss, train_acc = qat.train_epoch(train_loader)
            print(f"QAT Epoch {epoch+1}: loss={train_loss:.4f} acc={train_acc:.2f}%")

        quantized = qat.convert_to_quantized()
        torch.save(quantized.state_dict(), args.output)
        print(f"QAT model saved to {args.output}")

    elif args.method == "onnx":
        dummy = torch.randn(1, 3, 32, 32)
        onnx_exp = ONNXQuantization(model, dummy)
        onnx_exp.export_to_onnx(args.output.replace(".pt", ".onnx"))
        onnx_exp.quantize_onnx_model(
            args.output.replace(".pt", ".onnx"),
            args.output.replace(".pt", "_quantized.onnx"),
        )


if __name__ == "__main__":
    main()
