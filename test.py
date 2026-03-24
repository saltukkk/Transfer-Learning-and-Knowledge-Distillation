"""Evaluation and experiment logging utilities."""

from __future__ import annotations

import csv
import os
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

from parameters import AppConfig
from train import get_transforms


def _append_experiment_result(config: AppConfig, test_acc: float) -> None:
    """Append an experiment summary row to the CSV log.

    Args:
        config: Application configuration with logging paths and metadata.
        test_acc: Final test-set accuracy to record.

    Returns:
        None.
    """
    path = config.training.results_file
    file_exists = os.path.exists(path)

    best_val_acc = ""
    if config.training.best_val_acc is not None:
        best_val_acc = f"{config.training.best_val_acc:.4f}"

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": config.data.dataset,
        "model": config.model.model,
        "pretrained": config.model.pretrained,
        "adaptation": config.model.adaptation,
        "resize_size": config.model.resize_size,
        "freeze_stages": config.model.freeze_stages,
        "epochs": config.training.epochs,
        "learning_rate": config.training.learning_rate,
        "best_val_acc": best_val_acc,
        "test_acc": f"{test_acc:.4f}",
        "save_path": config.training.save_path,
    }

    fieldnames = list(row.keys())
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    print(f"\nLogged experiment row to: {path}")


@torch.no_grad()
def run_test(model: nn.Module, config: AppConfig, device: torch.device) -> None:
    """Evaluate a checkpoint on the test split and log metrics.

    Args:
        model: Model instance to evaluate.
        config: Application configuration with dataset and checkpoint settings.
        device: Device used for computation.

    Returns:
        None.
    """
    tf = get_transforms(config, train=False)

    if config.data.dataset == "mnist":
        test_ds = datasets.MNIST(config.data.data_dir, train=False, download=True, transform=tf)
    else:
        test_ds = datasets.CIFAR10(config.data.data_dir, train=False, download=True, transform=tf)

    loader = DataLoader(
        test_ds,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
    )

    model.load_state_dict(torch.load(config.training.save_path, map_location=device))
    model.eval()

    correct, total = 0, 0
    class_correct = [0] * config.data.num_classes
    class_total = [0] * config.data.num_classes

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        preds = model(images).argmax(1)
        correct += preds.eq(labels).sum().item()
        total += images.size(0)
        for pred, target in zip(preds, labels):
            class_correct[target] += int(pred == target)
            class_total[target] += 1

    overall_acc = correct / total
    print("\n=== Test Results ===")
    print(f"Overall accuracy: {overall_acc:.4f}  ({correct}/{total})\n")

    for class_idx in range(config.data.num_classes):
        class_acc = class_correct[class_idx] / class_total[class_idx]
        print(f"  Class {class_idx}: {class_acc:.4f}  ({class_correct[class_idx]}/{class_total[class_idx]})")

    _append_experiment_result(config, overall_acc)
