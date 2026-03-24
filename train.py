"""Training utilities for dataset loading, optimization, and validation."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from parameters import AppConfig


def get_transforms(config: AppConfig, train: bool = True) -> transforms.Compose:
    """Build image transforms for training or evaluation.

    Args:
        config: Application configuration with dataset/model options.
        train: Whether to build train-time transforms.

    Returns:
        A torchvision compose object with preprocessing steps.
    """
    use_pretrained = config.model.pretrained
    adaptation = config.model.adaptation
    resize_size = config.model.resize_size

    mean: tuple[float, ...]
    std: tuple[float, ...]
    if use_pretrained:
        mean, std = config.data.imagenet_mean, config.data.imagenet_std
    else:
        mean, std = config.data.mean, config.data.std

    if config.data.dataset == "mnist":
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    pre_ops: list[transforms.Transform] = []
    if use_pretrained and adaptation == "resize_freeze":
        pre_ops.append(transforms.Resize((resize_size, resize_size)))

    if train:
        crop = transforms.RandomCrop(resize_size, padding=4) if pre_ops else transforms.RandomCrop(32, padding=4)
        return transforms.Compose([
            *pre_ops,
            crop,
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    return transforms.Compose([
        *pre_ops,
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def get_loaders(config: AppConfig) -> tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders.

    Args:
        config: Application configuration with dataset and loader settings.

    Returns:
        Tuple of ``(train_loader, val_loader)``.
    """
    train_tf = get_transforms(config, train=True)
    val_tf = get_transforms(config, train=False)

    if config.data.dataset == "mnist":
        train_ds = datasets.MNIST(config.data.data_dir, train=True, download=True, transform=train_tf)
        val_ds = datasets.MNIST(config.data.data_dir, train=False, download=True, transform=val_tf)
    else:
        train_ds = datasets.CIFAR10(config.data.data_dir, train=True, download=True, transform=train_tf)
        val_ds = datasets.CIFAR10(config.data.data_dir, train=False, download=True, transform=val_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
    )
    return train_loader, val_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    log_interval: int,
) -> tuple[float, float]:
    """Train a model for one epoch.

    Args:
        model: Model to optimize.
        loader: Training data loader.
        optimizer: Optimizer instance.
        criterion: Loss function.
        device: Device used for computation.
        log_interval: Number of batches between progress logs.

    Returns:
        Tuple of ``(average_loss, accuracy)`` for the epoch.
    """
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.detach().item() * images.size(0)
        correct += outputs.argmax(1).eq(labels).sum().item()
        total += images.size(0)

        if (batch_idx + 1) % log_interval == 0:
            print(f"  [{batch_idx + 1}/{len(loader)}] loss: {total_loss / total:.4f}  acc: {correct / total:.4f}")

    return total_loss / total, correct / total


def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate model performance on a validation loader.

    Args:
        model: Model to evaluate.
        loader: Validation data loader.
        criterion: Loss function.
        device: Device used for computation.

    Returns:
        Tuple of ``(average_loss, accuracy)``.
    """
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.detach().item() * images.size(0)
            correct += outputs.argmax(1).eq(labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def run_training(model: nn.Module, config: AppConfig, device: torch.device) -> None:
    """Run full training loop and save the best checkpoint.

    Args:
        model: Model to train.
        config: Application configuration with optimization settings.
        device: Device used for computation.

    Returns:
        None.
    """
    train_loader, val_loader = get_loaders(config)
    criterion = nn.CrossEntropyLoss()
    trainable_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(
        trainable_params,
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"Trainable parameters: {trainable_count}/{total_params}")

    best_acc = 0.0
    best_weights: dict[str, Tensor] | None = None

    for epoch in range(1, config.training.epochs + 1):
        print(f"\nEpoch {epoch}/{config.training.epochs}")
        tr_loss, tr_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            config.training.log_interval,
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()

        print(f"  Train loss: {tr_loss:.4f}  acc: {tr_acc:.4f}")
        print(f"  Val   loss: {val_loss:.4f}  acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, config.training.save_path)
            print(f"  Saved best model (val_acc={best_acc:.4f})")

    if best_weights is not None:
        model.load_state_dict(best_weights)

    config.training.best_val_acc = best_acc
    print(f"\nTraining done. Best val accuracy: {best_acc:.4f}")
