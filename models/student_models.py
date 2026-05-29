"""
Student Model Zoo

Compact student models for knowledge distillation.
Supports ResNet-18, MobileNetV2, ShuffleNet, and custom tiny CNNs.
Width-multiplier configuration for scaling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Optional


def create_student(
    model_name: str = "resnet18",
    num_classes: int = 10,
    width_mult: float = 1.0,
) -> nn.Module:
    """
    Create a compact student model.

    Args:
        model_name: Student architecture name
        num_classes: Number of output classes
        width_mult: Width multiplier (scales channels)

    Returns:
        Student model
    """
    model_name = model_name.lower()

    if model_name == "resnet18":
        model = models.resnet18(weights=None, num_classes=num_classes)
        if width_mult != 1.0:
            model = _apply_width_mult(model, width_mult)

    elif model_name == "mobilenetv2":
        model = models.mobilenet_v2(weights=None, num_classes=num_classes)
        if width_mult != 1.0:
            model = _apply_width_mult(model, width_mult)

    elif model_name == "mobilenetv3":
        model = models.mobilenet_v3_small(weights=None, num_classes=num_classes)
        if width_mult != 1.0:
            model = _apply_width_mult(model, width_mult)

    elif model_name == "shufflenet":
        model = models.shufflenet_v2_x1_0(weights=None, num_classes=num_classes)
        if width_mult != 1.0:
            model = _apply_width_mult(model, width_mult)

    elif model_name == "efficientnet":
        model = models.efficientnet_b0(weights=None, num_classes=num_classes)
        if width_mult != 1.0:
            model = _apply_width_mult(model, width_mult)

    elif model_name == "tiny_cnn":
        model = TinyCNN(num_classes=num_classes, width_mult=width_mult)

    elif model_name == "mini_cnn":
        model = MiniCNN(num_classes=num_classes, width_mult=width_mult)

    else:
        raise ValueError(
            f"Unknown student model: {model_name}. "
            f"Available: resnet18, mobilenetv2/3, shufflenet, efficientnet, tiny_cnn, mini_cnn"
        )

    return model


def _apply_width_mult(model: nn.Module, width_mult: float) -> nn.Module:
    """Apply width multiplier to scale channel dimensions."""
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.out_features > 10:
            new_features = max(10, int(module.in_features * width_mult))
            parent_name = name.rsplit(".", 1)[0] if "." in name else ""
            if parent_name:
                parent = dict(model.named_modules())[parent_name]
                if hasattr(parent, name.split(".")[-1]):
                    setattr(parent, name.split(".")[-1], nn.Linear(module.in_features, new_features))
            break
    return model


class TinyCNN(nn.Module):
    """
    A tiny convolutional network for small-scale distillation experiments.
    Only ~50K parameters at width_mult=1.0.
    """

    def __init__(self, num_classes: int = 10, width_mult: float = 1.0):
        super().__init__()
        w = width_mult

        self.features = nn.Sequential(
            nn.Conv2d(3, int(32 * w), kernel_size=3, padding=1),
            nn.BatchNorm2d(int(32 * w)),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(32 * w), int(64 * w), kernel_size=3, padding=1),
            nn.BatchNorm2d(int(64 * w)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(int(64 * w), int(128 * w), kernel_size=3, padding=1),
            nn.BatchNorm2d(int(128 * w)),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(128 * w), int(128 * w), kernel_size=3, padding=1),
            nn.BatchNorm2d(int(128 * w)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(int(128 * w), int(64 * w)),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(int(64 * w), num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class MiniCNN(nn.Module):
    """
    An even smaller CNN (~15K params) for extreme compression.
    """

    def __init__(self, num_classes: int = 10, width_mult: float = 1.0):
        super().__init__()
        w = width_mult

        self.features = nn.Sequential(
            nn.Conv2d(3, int(16 * w), kernel_size=3, padding=1),
            nn.BatchNorm2d(int(16 * w)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(int(16 * w), int(32 * w), kernel_size=3, padding=1),
            nn.BatchNorm2d(int(32 * w)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(int(32 * w), int(64 * w), kernel_size=3, padding=1),
            nn.BatchNorm2d(int(64 * w)),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(int(64 * w), num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def main():
    """Demonstrate student model creation."""
    for name in ["resnet18", "mobilenetv2", "shufflenet", "tiny_cnn", "mini_cnn"]:
        try:
            model = create_student(name, num_classes=10)
            n_params = sum(p.numel() for p in model.parameters())
            print(f"{name:20s} | Params: {n_params/1e3:.1f}K | Output: {model(torch.randn(2,3,32,32)).shape}")
        except Exception as e:
            print(f"{name:20s} | Error: {e}")


if __name__ == "__main__":
    main()
