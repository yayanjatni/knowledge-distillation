"""
Teacher Model Zoo

Pretrained teacher models for knowledge distillation.
Supports ResNet variants, WideResNet, and Vision Transformer.
Configurable for CIFAR and ImageNet datasets.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional


def create_teacher(
    model_name: str = "resnet34",
    num_classes: int = 10,
    pretrained: bool = True,
    dataset: str = "cifar10",
) -> nn.Module:
    """
    Create a teacher model for knowledge distillation.

    Args:
        model_name: Teacher architecture name
        num_classes: Number of output classes
        pretrained: Load pretrained weights (ImageNet)
        dataset: Target dataset ('cifar10', 'cifar100', 'imagenet')

    Returns:
        Teacher model
    """
    model_name = model_name.lower()

    # ResNet family
    if model_name == "resnet18":
        model = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        model = _adapt_for_dataset(model, num_classes, dataset, model_name)

    elif model_name == "resnet34":
        model = models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        model = _adapt_for_dataset(model, num_classes, dataset, model_name)

    elif model_name == "resnet50":
        model = models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        model = _adapt_for_dataset(model, num_classes, dataset, model_name)

    elif model_name == "resnet101":
        model = models.resnet101(weights="IMAGENET1K_V2" if pretrained else None)
        model = _adapt_for_dataset(model, num_classes, dataset, model_name)

    elif model_name == "resnet152":
        model = models.resnet152(weights="IMAGENET1K_V2" if pretrained else None)
        model = _adapt_for_dataset(model, num_classes, dataset, model_name)

    # WideResNet
    elif model_name == "wideresnet50":
        model = models.wide_resnet50_2(weights="IMAGENET1K_V2" if pretrained else None)
        model = _adapt_for_dataset(model, num_classes, dataset, model_name)

    elif model_name == "wideresnet101":
        model = models.wide_resnet101_2(weights="IMAGENET1K_V2" if pretrained else None)
        model = _adapt_for_dataset(model, num_classes, dataset, model_name)

    # Vision Transformer
    elif model_name == "vit_b_16":
        model = models.vit_b_16(weights="IMAGENET1K_V1" if pretrained else None)
        model = _adapt_for_dataset(model, num_classes, dataset, model_name)

    elif model_name == "vit_l_16":
        model = models.vit_l_16(weights="IMAGENET1K_V1" if pretrained else None)
        model = _adapt_for_dataset(model, num_classes, dataset, model_name)

    else:
        raise ValueError(
            f"Unknown teacher model: {model_name}. "
            f"Available: resnet18/34/50/101/152, wideresnet50/101, vit_b_16, vit_l_16"
        )

    return model


def _adapt_for_dataset(
    model: nn.Module,
    num_classes: int,
    dataset: str,
    model_name: str,
) -> nn.Module:
    """
    Adapt model for the target dataset (different input sizes and classes).
    """
    if dataset in ("cifar10", "cifar100"):
        if "vit" in model_name:
            if model.heads.head.in_features != num_classes:
                in_features = model.heads.head.in_features
                model.heads.head = nn.Linear(in_features, num_classes)
        elif "resnet" in model_name or "wideresnet" in model_name:
            # Replace first conv layer for CIFAR (smaller spatial dims)
            model.conv1 = nn.Conv2d(
                3, model.conv1.out_channels,
                kernel_size=3, stride=1, padding=1, bias=False,
            )
            model.maxpool = nn.Identity()

            # Replace classifier
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, num_classes)

    elif dataset == "imagenet":
        if num_classes != 1000:
            if "vit" in model_name:
                in_features = model.heads.head.in_features
                model.heads.head = nn.Linear(in_features, num_classes)
            elif "resnet" in model_name or "wideresnet" in model_name:
                in_features = model.fc.in_features
                model.fc = nn.Linear(in_features, num_classes)

    return model


def get_hint_layers(model_name: str) -> list:
    """
    Recommended hint layers for feature distillation.
    """
    hints = {
        "resnet18": ["layer1", "layer2", "layer3", "layer4"],
        "resnet34": ["layer1", "layer2", "layer3", "layer4"],
        "resnet50": ["layer1", "layer2", "layer3", "layer4"],
        "resnet101": ["layer1", "layer2", "layer3", "layer4"],
        "wideresnet50": ["layer1", "layer2", "layer3", "layer4"],
        "vit_b_16": ["encoder.layers.0", "encoder.layers.4", "encoder.layers.8"],
    }
    return hints.get(model_name, ["layer4"])


def main():
    """Demonstrate teacher model creation."""
    for name in ["resnet34", "resnet50", "wideresnet50", "vit_b_16"]:
        try:
            model = create_teacher(name, num_classes=10, dataset="cifar10")
            n_params = sum(p.numel() for p in model.parameters())
            print(f"{name:20s} | Params: {n_params/1e6:.2f}M | Output: {model(torch.randn(2,3,32,32)).shape}")
        except Exception as e:
            print(f"{name:20s} | Error: {e}")


if __name__ == "__main__":
    main()
