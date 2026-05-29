"""
Feature-based Knowledge Distillation

Implements:
- FitNets: Hint-based transfer learning via intermediate layer regression
- Attention Transfer (AT): Transferring attention maps from teacher to student
- Activation-based and gradient-based transfer methods
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import List, Optional, Tuple


class HintLoss(nn.Module):
    """
    FitNets: Hint-based training via intermediate layer regression.
    L2 loss between teacher and student feature maps at a 'hint' layer.

    The student's intermediate feature maps are projected to match
    teacher dimensions via a trainable regressor.
    """

    def __init__(self, student_channels: int, teacher_channels: int):
        super().__init__()
        self.regressor = nn.Sequential(
            nn.Conv2d(student_channels, teacher_channels, kernel_size=1),
            nn.BatchNorm2d(teacher_channels),
        )

    def forward(self, student_feat: torch.Tensor, teacher_feat: torch.Tensor) -> torch.Tensor:
        """Compute MSE loss between aligned student and teacher features."""
        projected = self.regressor(student_feat)
        # Spatial dimensions may differ; upsample if needed
        if projected.shape[2:] != teacher_feat.shape[2:]:
            projected = F.interpolate(
                projected, size=teacher_feat.shape[2:], mode="bilinear", align_corners=False
            )
        return F.mse_loss(projected, teacher_feat.detach())


class AttentionTransferLoss(nn.Module):
    """
    Attention Transfer (Zagoruyko & Komodakis, 2017).

    Transfers spatial attention maps: sum of squared feature activations
    across channels, normalized to unit sum.
    """

    def __init__(self, beta: float = 1e-3):
        """
        Args:
            beta: Weight for attention transfer loss
        """
        super().__init__()
        self.beta = beta

    @staticmethod
    def attention_map(features: torch.Tensor) -> torch.Tensor:
        """Compute spatial attention map from feature tensor."""
        # Sum of squared activations across channels
        sq = features.pow(2).sum(dim=1, keepdim=True)
        # Normalize to unit sum
        norm = sq.view(sq.size(0), -1).sum(dim=1, keepdim=True).view(
            sq.size(0), 1, 1, 1
        ) + 1e-8
        return sq / norm

    def forward(
        self,
        student_features: List[torch.Tensor],
        teacher_features: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute attention transfer loss over paired feature maps.

        Args:
            student_features: List of student feature maps
            teacher_features: List of teacher feature maps (same length)
        Returns:
            Weighted attention transfer loss
        """
        assert len(student_features) == len(teacher_features)
        loss = 0.0
        for s_feat, t_feat in zip(student_features, teacher_features):
            s_attn = self.attention_map(s_feat)
            t_attn = self.attention_map(t_feat)
            if s_attn.shape[2:] != t_attn.shape[2:]:
                s_attn = F.interpolate(
                    s_attn, size=t_attn.shape[2:], mode="bilinear", align_corners=False
                )
            loss += F.mse_loss(s_attn, t_attn.detach())
        return self.beta * loss


class FeatureDistillationLoss(nn.Module):
    """
    Combined feature distillation loss:
    - Hint loss (intermediate feature regression)
    - Attention transfer loss
    - Optional logit distillation loss
    """

    def __init__(
        self,
        student_channels: int,
        teacher_channels: int,
        beta: float = 1e-3,
        gamma: float = 0.5,
        temperature: float = 4.0,
    ):
        """
        Args:
            student_channels: Student feature channels at hint layer
            teacher_channels: Teacher feature channels at hint layer
            beta: Attention transfer loss weight
            gamma: Hint loss weight
            temperature: Temperature for logit distillation (if used)
        """
        super().__init__()
        self.gamma = gamma
        self.temperature = temperature
        self.hint_loss = HintLoss(student_channels, teacher_channels)
        self.attention_loss = AttentionTransferLoss(beta=beta)
        self.ce_loss = nn.CrossEntropyLoss()
        self.kl_div = nn.KLDivLoss(reduction="batchmean")

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        student_hint: torch.Tensor,
        teacher_hint: torch.Tensor,
        student_attentions: List[torch.Tensor],
        teacher_attentions: List[torch.Tensor],
        targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute combined feature distillation loss.

        Returns:
            total_loss, loss_components dict
        """
        losses = {}

        # Hint loss (intermediate feature regression)
        hint = self.hint_loss(student_hint, teacher_hint)
        losses["hint"] = hint.item()

        # Attention transfer loss
        at_loss = self.attention_loss(student_attentions, teacher_attentions)
        losses["attention"] = at_loss.item()

        # Logit distillation (KL divergence)
        soft_s = F.log_softmax(student_logits / self.temperature, dim=1)
        soft_t = F.softmax(teacher_logits / self.temperature, dim=1)
        kd_loss = self.kl_div(soft_s, soft_t) * (self.temperature ** 2)
        losses["kd"] = kd_loss.item()

        # Hard target loss
        ce_loss = self.ce_loss(student_logits, targets)
        losses["ce"] = ce_loss.item()

        # Weighted total
        total_loss = ce_loss + self.gamma * hint + at_loss + kd_loss
        losses["total"] = total_loss.item()

        return total_loss, losses


class FeatureDistillation:
    """
    High-level API for feature-based distillation training.
    """

    def __init__(
        self,
        teacher_model,
        student_model,
        teacher_hint_layer,
        student_hint_layer,
        device=None,
        beta=1e-3,
        gamma=0.5,
        temperature=4.0,
        learning_rate=1e-3,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.teacher = teacher_model.to(self.device)
        self.student = student_model.to(self.device)
        self.teacher_hint_layer = teacher_hint_layer
        self.student_hint_layer = student_hint_layer

        # Get channel dimensions for hint loss
        teacher_channels = self._get_channels(teacher_model, teacher_hint_layer)
        student_channels = self._get_channels(student_model, student_hint_layer)

        self.criterion = FeatureDistillationLoss(
            student_channels=student_channels,
            teacher_channels=teacher_channels,
            beta=beta,
            gamma=gamma,
            temperature=temperature,
        )

        self.optimizer = optim.Adam(
            self.student.parameters(), lr=learning_rate, weight_decay=1e-4
        )

        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

    def _get_channels(self, model, layer_name):
        """Get number of output channels from a specific layer."""
        for name, module in model.named_modules():
            if name == layer_name:
                if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                    return module.out_channels
                elif isinstance(module, nn.BatchNorm2d):
                    return module.num_features
                elif isinstance(module, nn.Linear):
                    return module.out_features
        raise ValueError(f"Layer {layer_name} not found in model")

    def _get_features(self, model, layer_name, input_tensor):
        """Extract intermediate features using forward hooks."""
        features = {}

        def hook_fn(name):
            def hook(module, input, output):
                features[name] = output
            return hook

        handle = None
        for name, module in model.named_modules():
            if name == layer_name:
                handle = module.register_forward_hook(hook_fn(layer_name))
                break

        if handle is None:
            raise ValueError(f"Layer {layer_name} not found")

        model(input_tensor)
        handle.remove()
        return features[layer_name]

    def _get_attention_maps(self, model, input_tensor, num_pairs=3):
        """Extract attention maps from multiple intermediate layers."""
        attention_maps = []
        count = 0
        hooks = []

        def attn_hook_fn(module, input, output):
            nonlocal count
            if count < num_pairs:
                attention_maps.append(output)
                count += 1

        # Register hooks on Conv2d layers
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d) and count < num_pairs:
                hooks.append(module.register_forward_hook(attn_hook_fn))

        model(input_tensor)
        for h in hooks:
            h.remove()

        return attention_maps

    def train_epoch(self, train_loader):
        """Train student for one epoch."""
        self.student.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            self.optimizer.zero_grad()

            with torch.no_grad():
                teacher_logits = self.teacher(inputs)
                teacher_hint = self._get_features(
                    self.teacher, self.teacher_hint_layer, inputs
                )
                teacher_attentions = self._get_attention_maps(self.teacher, inputs)

            student_logits = self.student(inputs)
            student_hint = self._get_features(
                self.student, self.student_hint_layer, inputs
            )
            student_attentions = self._get_attention_maps(self.student, inputs)

            loss, _ = self.criterion(
                student_logits, teacher_logits,
                student_hint, teacher_hint,
                student_attentions, teacher_attentions,
                targets,
            )

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            _, predicted = student_logits.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        avg_loss = total_loss / total
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy

    @torch.no_grad()
    def evaluate(self, loader):
        """Evaluate student model."""
        self.student.eval()
        correct = 0
        total = 0
        total_loss = 0.0
        ce_loss = nn.CrossEntropyLoss()

        for inputs, targets in loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            logits = self.student(inputs)
            loss = ce_loss(logits, targets)
            total_loss += loss.item() * inputs.size(0)
            _, predicted = logits.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        avg_loss = total_loss / total
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy

    def fit(self, train_loader, val_loader, epochs=100, save_path="student_feature_distilled.pt"):
        """Full training loop."""
        best_acc = 0.0

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.evaluate(val_loader)

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(self.student.state_dict(), save_path)

            if epoch % 10 == 0 or epoch == 1:
                print(
                    f"Epoch {epoch:3d}/{epochs} | "
                    f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
                    f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% | "
                    f"Best: {best_acc:.2f}%"
                )

        return best_acc


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Feature-based Knowledge Distillation")
    parser.add_argument("--teacher", type=str, default="resnet34")
    parser.add_argument("--student", type=str, default="resnet18")
    parser.add_argument("--teacher-hint", type=str, default="layer4")
    parser.add_argument("--student-hint", type=str, default="layer4")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save", type=str, default="student_feature_distilled.pt")
    args = parser.parse_args()

    from models.teacher_models import create_teacher
    from models.student_models import create_student

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    teacher = create_teacher(args.teacher, num_classes=10)
    student = create_student(args.student, num_classes=10)

    distiller = FeatureDistillation(
        teacher_model=teacher,
        student_model=student,
        teacher_hint_layer=args.teacher_hint,
        student_hint_layer=args.student_hint,
        device=device,
        learning_rate=args.lr,
    )

    from methods.logit_distill import get_cifar_loaders
    train_loader, test_loader = get_cifar_loaders(args.batch_size)

    best_acc = distiller.fit(train_loader, test_loader, epochs=args.epochs, save_path=args.save)
    print(f"Feature distillation complete. Best accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    main()
