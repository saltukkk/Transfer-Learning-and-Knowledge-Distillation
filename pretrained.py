"""Standalone pretrained ResNet-18 evaluation on CIFAR-10."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision import models


@dataclass
class PretrainedEvalConfig:
    """Configuration for standalone pretrained model evaluation.

    Attributes:
        data_dir: Dataset root directory.
        batch_size: Mini-batch size for evaluation.
        num_workers: Number of dataloader worker processes.
        num_classes: Number of output classes.
    """

    data_dir: str = "./data"
    batch_size: int = 1
    num_workers: int = 1
    num_classes: int = 10


def build_model(num_classes: int, device: torch.device) -> nn.Module:
    """Load pretrained ResNet-18 and replace classifier head.

    Args:
        num_classes: Number of output classes.
        device: Device to place the model on.

    Returns:
        Configured model instance.
    """
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)


def build_test_loader(config: PretrainedEvalConfig) -> DataLoader:
    """Create CIFAR-10 test dataloader.

    Args:
        config: Standalone evaluation configuration.

    Returns:
        Test data loader.
    """
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010)),
    ])

    test_dataset = torchvision.datasets.CIFAR10(
        root=config.data_dir,
        train=False,
        download=True,
        transform=transform_test,
    )
    return DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """Evaluate model and return accuracy and average loss.

    Args:
        model: Model instance in evaluation mode.
        loader: Evaluation data loader.
        device: Device used for computation.

    Returns:
        Tuple of ``(accuracy_percent, average_loss)``.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()

    correct = 0
    total = 0
    running_loss = 0.0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    avg_loss = running_loss / len(loader)
    return accuracy, avg_loss


def main() -> None:
    """Execute standalone pretrained evaluation script.

    Returns:
        None.
    """
    config = PretrainedEvalConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(config.num_classes, device)
    loader = build_test_loader(config)

    accuracy, avg_loss = evaluate(model, loader, device)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Average loss: {avg_loss:.4f}")


if __name__ == "__main__":
    main()
