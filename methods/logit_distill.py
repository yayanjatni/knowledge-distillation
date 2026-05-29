"""
Logit-based Knowledge Distillation (Hinton et al., 2015)

Distills teacher knowledge by minimizing KL divergence between softened
teacher and student logit distributions.

Usage:
    python -m methods.logit_distill --teacher resnet34 --student mobilenetv2
"""

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os


class LogitDistillationLoss(nn.Module):
    """
    Distillation loss combining:
    - Soft target loss: KL(softmax(teacher_logits / T) || softmax(student_logits / T))
    - Hard target loss: CE(student_logits, ground_truth)
    """

    def __init__(self, alpha: float = 0.7, temperature: float = 4.0):
        """
        Args:
            alpha: Weight for soft target loss (hard target gets 1-alpha)
            temperature: Softening temperature for logits
        """
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.kl_div = nn.KLDivLoss(reduction="batchmean")
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, student_logits, teacher_logits, targets):
        """
        Args:
            student_logits: Raw logits from student model
            teacher_logits: Raw logits from teacher model
            targets: Ground truth labels
        Returns:
            Combined distillation loss
        """
        # Soft target loss (KL divergence at temperature T)
        soft_student = F.log_softmax(student_logits / self.temperature, dim=1)
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=1)
        soft_loss = self.kl_div(soft_student, soft_teacher) * (self.temperature ** 2)

        # Hard target loss (standard cross-entropy)
        hard_loss = self.ce_loss(student_logits, targets)

        # Weighted combination
        total_loss = self.alpha * soft_loss + (1.0 - self.alpha) * hard_loss
        return total_loss


class LogitDistillation:
    """
    High-level API for logit-based distillation training.
    Handles model loading, training loop, and evaluation.
    """

    def __init__(
        self,
        teacher_model,
        student_model,
        device=None,
        alpha=0.7,
        temperature=4.0,
        learning_rate=1e-3,
        weight_decay=1e-4,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.teacher = teacher_model.to(self.device)
        self.student = student_model.to(self.device)
        self.criterion = LogitDistillationLoss(alpha=alpha, temperature=temperature)
        self.optimizer = optim.Adam(
            self.student.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=200)

        # Set teacher to eval mode (no gradients needed)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

    def train_epoch(self, train_loader):
        """Train student for one epoch using distillation."""
        self.student.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            self.optimizer.zero_grad()

            with torch.no_grad():
                teacher_logits = self.teacher(inputs)

            student_logits = self.student(inputs)
            loss = self.criterion(student_logits, teacher_logits, targets)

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

        for inputs, targets in loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            logits = self.student(inputs)
            loss = F.cross_entropy(logits, targets)
            total_loss += loss.item() * inputs.size(0)
            _, predicted = logits.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        avg_loss = total_loss / total
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy

    def fit(self, train_loader, val_loader, epochs=100, save_path="student_distilled.pt"):
        """Full training loop with evaluation and checkpointing."""
        best_acc = 0.0

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.evaluate(val_loader)
            self.scheduler.step()

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(self.student.state_dict(), save_path)

            if epoch % 10 == 0 or epoch == 1:
                print(
                    f"Epoch {epoch:3d}/{epochs} | "
                    f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
                    f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% | "
                    f"Best Val Acc: {best_acc:.2f}%"
                )

        return best_acc


def get_cifar_loaders(batch_size=128):
    """Create CIFAR-10/100 data loaders."""
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    train_set = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
    test_set = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=4)
    return train_loader, test_loader


def main():
    parser = argparse.ArgumentParser(description="Logit-based Knowledge Distillation")
    parser.add_argument("--teacher", type=str, default="resnet34", help="Teacher model name")
    parser.add_argument("--student", type=str, default="resnet18", help="Student model name")
    parser.add_argument("--dataset", type=str, default="cifar10", help="Dataset")
    parser.add_argument("--alpha", type=float, default=0.7, help="Soft target loss weight")
    parser.add_argument("--temperature", type=float, default=4.0, help="Distillation temperature")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--save", type=str, default="student_distilled.pt", help="Save path")
    args = parser.parse_args()

    # Lazy imports to avoid circular dependencies
    from models.teacher_models import create_teacher
    from models.student_models import create_student

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    teacher = create_teacher(args.teacher, num_classes=10)
    student = create_student(args.student, num_classes=10)

    train_loader, test_loader = get_cifar_loaders(args.batch_size)

    distiller = LogitDistillation(
        teacher_model=teacher,
        student_model=student,
        device=device,
        alpha=args.alpha,
        temperature=args.temperature,
        learning_rate=args.lr,
    )

    best_acc = distiller.fit(
        train_loader, test_loader,
        epochs=args.epochs,
        save_path=args.save,
    )
    print(f"Distillation complete. Best validation accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    main()
