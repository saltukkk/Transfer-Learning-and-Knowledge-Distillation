"""CIFAR-10 knowledge distillation experiments for Part B requirements."""

from __future__ import annotations

import argparse
import csv
import importlib
import os
import random
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from models.CNN import SimpleCNN
from models.ResNet import BasicBlock, ResNet
from models.mobilenet import MobileNetV2


@dataclass
class RunMetrics:
    """Container for experiment-level metrics."""

    name: str
    val_acc: float
    test_acc: float
    flops: int
    params: int
    checkpoint_path: str


def parse_args() -> argparse.Namespace:
    """Parse command-line flags for the experiment suite."""
    parser = argparse.ArgumentParser(description="CIFAR-10 Part B distillation experiments")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--val_size", type=int, default=5000)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--output_dir", type=str, default="checkpoints")
    parser.add_argument("--results_file", type=str, default="distillation_results.csv")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(requested: str) -> torch.device:
    """Resolve the runtime torch device."""
    if requested == "cuda":
        return torch.device("cuda")
    if requested == "mps":
        return torch.device("mps")
    if requested == "cpu":
        return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_loaders(
    data_dir: str,
    batch_size: int,
    num_workers: int,
    val_size: int,
    seed: int,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create CIFAR-10 train/validation/test dataloaders."""
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2023, 0.1994, 0.2010)

    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    full_train_ds = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_tf)
    test_ds = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_tf)

    if val_size <= 0 or val_size >= len(full_train_ds):
        raise ValueError("val_size must be in (0, 50000) for CIFAR-10 train split")

    train_size = len(full_train_ds) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(full_train_ds, [train_size, val_size], generator=generator)

    # Keep eval preprocessing on the validation subset.
    val_ds.dataset.transform = test_tf

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """Compute average cross-entropy loss and accuracy."""
    criterion = nn.CrossEntropyLoss()
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        correct += logits.argmax(dim=1).eq(labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


def profile_model(model: nn.Module, device: torch.device) -> tuple[int, int]:
    """Measure FLOPs and parameter count for 32x32 CIFAR input."""
    params = sum(parameter.numel() for parameter in model.parameters())
    model.eval()
    dummy = torch.randn(1, 3, 32, 32, device=device)

    try:
        thop_module = importlib.import_module("thop")
        flops, profiled_params = thop_module.profile(model, inputs=(dummy,), verbose=False)
        return int(flops), int(profiled_params)
    except Exception:
        pass

    flops = 0
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def conv_hook(module: nn.Conv2d, inputs: tuple[torch.Tensor], output: torch.Tensor) -> None:
        nonlocal flops
        batch_size = output.shape[0]
        out_channels = output.shape[1]
        out_h = output.shape[2]
        out_w = output.shape[3]
        kernel_h, kernel_w = module.kernel_size
        in_channels = module.in_channels
        groups = module.groups
        macs_per_out = (kernel_h * kernel_w * in_channels) // groups
        flops += batch_size * out_channels * out_h * out_w * macs_per_out

    def linear_hook(module: nn.Linear, inputs: tuple[torch.Tensor], output: torch.Tensor) -> None:
        nonlocal flops
        batch_size = output.shape[0] if output.ndim > 1 else 1
        flops += batch_size * module.in_features * module.out_features

    for submodule in model.modules():
        if isinstance(submodule, nn.Conv2d):
            hooks.append(submodule.register_forward_hook(conv_hook))
        elif isinstance(submodule, nn.Linear):
            hooks.append(submodule.register_forward_hook(linear_hook))

    with torch.no_grad():
        _ = model(dummy)

    for handle in hooks:
        handle.remove()

    return int(flops), int(params)


def train_supervised(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    save_path: str,
    label_smoothing: float = 0.0,
) -> tuple[nn.Module, float]:
    """Train one model with standard supervised cross-entropy."""
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            running_correct += logits.argmax(dim=1).eq(labels).sum().item()
            total += images.size(0)

        scheduler.step()

        train_loss = running_loss / total
        train_acc = running_correct / total
        val_loss, val_acc = evaluate(model, val_loader, device)

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=device))
    print(f"Best validation accuracy for {os.path.basename(save_path)}: {best_acc:.4f}")
    return model, best_acc


def kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    alpha: float,
) -> torch.Tensor:
    """Standard KD loss mixing hard CE and soft KL."""
    soft_teacher = F.softmax(teacher_logits / temperature, dim=1)
    soft_student_log = F.log_softmax(student_logits / temperature, dim=1)
    kd_term = F.kl_div(soft_student_log, soft_teacher, reduction="batchmean") * (temperature**2)
    ce_term = F.cross_entropy(student_logits, labels)
    return alpha * kd_term + (1.0 - alpha) * ce_term


def train_kd_standard(
    student: nn.Module,
    teacher: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    save_path: str,
    temperature: float,
    alpha: float,
) -> tuple[nn.Module, float]:
    """Train student with classic Hinton KD objective."""
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False

    optimizer = torch.optim.Adam(student.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        student.train()
        running_loss = 0.0
        running_correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            with torch.no_grad():
                teacher_logits = teacher(images)

            optimizer.zero_grad()
            student_logits = student(images)
            loss = kd_loss(student_logits, teacher_logits, labels, temperature=temperature, alpha=alpha)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            running_correct += student_logits.argmax(dim=1).eq(labels).sum().item()
            total += images.size(0)

        scheduler.step()

        train_loss = running_loss / total
        train_acc = running_correct / total
        val_loss, val_acc = evaluate(student, val_loader, device)

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(student.state_dict(), save_path)

    student.load_state_dict(torch.load(save_path, map_location=device))
    print(f"Best validation accuracy for {os.path.basename(save_path)}: {best_acc:.4f}")
    return student, best_acc


def build_true_class_distribution(
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    temperature: float,
) -> torch.Tensor:
    """Create soft targets: teacher confidence on true class, others uniform."""
    teacher_probs = F.softmax(teacher_logits / temperature, dim=1)
    p_true = teacher_probs.gather(1, labels.unsqueeze(1))
    rest_prob = (1.0 - p_true) / (num_classes - 1)

    targets = torch.full_like(teacher_probs, 0.0)
    targets += rest_prob
    targets.scatter_(1, labels.unsqueeze(1), p_true)
    return targets


def train_kd_true_class_prob(
    student: nn.Module,
    teacher: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    save_path: str,
    temperature: float,
    alpha: float,
    num_classes: int,
) -> tuple[nn.Module, float]:
    """Train student using teacher-informed probability on true class only."""
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False

    optimizer = torch.optim.Adam(student.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        student.train()
        running_loss = 0.0
        running_correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            with torch.no_grad():
                teacher_logits = teacher(images)
                target_probs = build_true_class_distribution(
                    teacher_logits,
                    labels,
                    num_classes=num_classes,
                    temperature=temperature,
                )

            optimizer.zero_grad()
            student_logits = student(images)

            student_log_probs = F.log_softmax(student_logits, dim=1)
            kd_term = F.kl_div(student_log_probs, target_probs, reduction="batchmean")
            ce_term = F.cross_entropy(student_logits, labels)
            loss = alpha * kd_term + (1.0 - alpha) * ce_term

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            running_correct += student_logits.argmax(dim=1).eq(labels).sum().item()
            total += images.size(0)

        scheduler.step()

        train_loss = running_loss / total
        train_acc = running_correct / total
        val_loss, val_acc = evaluate(student, val_loader, device)

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(student.state_dict(), save_path)

    student.load_state_dict(torch.load(save_path, map_location=device))
    print(f"Best validation accuracy for {os.path.basename(save_path)}: {best_acc:.4f}")
    return student, best_acc


def append_results(rows: list[RunMetrics], output_file: str) -> None:
    """Append experiment results to CSV."""
    file_exists = os.path.exists(output_file)
    with open(output_file, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "timestamp",
                "experiment",
                "val_acc",
                "test_acc",
                "flops",
                "params",
                "checkpoint_path",
            ],
        )
        if not file_exists:
            writer.writeheader()

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for row in rows:
            writer.writerow(
                {
                    "timestamp": timestamp,
                    "experiment": row.name,
                    "val_acc": f"{row.val_acc:.4f}",
                    "test_acc": f"{row.test_acc:.4f}",
                    "flops": row.flops,
                    "params": row.params,
                    "checkpoint_path": row.checkpoint_path,
                }
            )


def print_summary(rows: list[RunMetrics]) -> None:
    """Print concise experiment summary."""
    print("\n=== Part B Summary ===")
    print(f"{'Experiment':35s} {'Val Acc':>8s} {'Test Acc':>9s} {'FLOPs':>14s} {'Params':>12s}")
    for row in rows:
        print(
            f"{row.name:35s} {row.val_acc:8.4f} {row.test_acc:9.4f} "
            f"{row.flops:14,d} {row.params:12,d}"
        )


def main() -> None:
    """Run all requested Part B experiments."""
    args = parse_args()
    set_seed(args.seed)

    device = resolve_device(args.device)
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    train_loader, val_loader, test_loader = build_loaders(
        args.data_dir,
        args.batch_size,
        args.num_workers,
        args.val_size,
        args.seed,
    )

    rows: list[RunMetrics] = []

    print("\n[1/5] Training SimpleCNN baseline")
    simple_cnn = SimpleCNN(num_classes=10).to(device)
    cnn_path = os.path.join(args.output_dir, "simple_cnn_supervised.pth")
    simple_cnn, cnn_val_acc = train_supervised(
        model=simple_cnn,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        save_path=cnn_path,
        label_smoothing=0.0,
    )
    _, cnn_test_acc = evaluate(simple_cnn, test_loader, device)
    cnn_flops, cnn_params = profile_model(simple_cnn, device)
    rows.append(
        RunMetrics(
            name="SimpleCNN supervised",
            val_acc=cnn_val_acc,
            test_acc=cnn_test_acc,
            flops=cnn_flops,
            params=cnn_params,
            checkpoint_path=cnn_path,
        )
    )

    print("\n[2/5] Training ResNet from scratch without label smoothing")
    resnet_no_ls = ResNet(BasicBlock, [2, 2, 2, 2], num_classes=10).to(device)
    resnet_no_ls_path = os.path.join(args.output_dir, "resnet18_no_ls.pth")
    resnet_no_ls, r0_val_acc = train_supervised(
        model=resnet_no_ls,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        save_path=resnet_no_ls_path,
        label_smoothing=0.0,
    )
    _, r0_test_acc = evaluate(resnet_no_ls, test_loader, device)
    r0_flops, r0_params = profile_model(resnet_no_ls, device)
    rows.append(
        RunMetrics(
            name="ResNet18 no label smoothing",
            val_acc=r0_val_acc,
            test_acc=r0_test_acc,
            flops=r0_flops,
            params=r0_params,
            checkpoint_path=resnet_no_ls_path,
        )
    )

    print("\n[3/5] Training ResNet from scratch with label smoothing")
    resnet_ls = ResNet(BasicBlock, [2, 2, 2, 2], num_classes=10).to(device)
    resnet_ls_path = os.path.join(args.output_dir, "resnet18_ls.pth")
    resnet_ls, r1_val_acc = train_supervised(
        model=resnet_ls,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        save_path=resnet_ls_path,
        label_smoothing=args.label_smoothing,
    )
    _, r1_test_acc = evaluate(resnet_ls, test_loader, device)
    r1_flops, r1_params = profile_model(resnet_ls, device)
    rows.append(
        RunMetrics(
            name=f"ResNet18 label smoothing={args.label_smoothing}",
            val_acc=r1_val_acc,
            test_acc=r1_test_acc,
            flops=r1_flops,
            params=r1_params,
            checkpoint_path=resnet_ls_path,
        )
    )

    if r1_val_acc >= r0_val_acc:
        teacher = resnet_ls
        teacher_name = "resnet18_ls"
        teacher_flops = r1_flops
        teacher_params = r1_params
        print("\nSelected teacher: ResNet with label smoothing")
    else:
        teacher = resnet_no_ls
        teacher_name = "resnet18_no_ls"
        teacher_flops = r0_flops
        teacher_params = r0_params
        print("\nSelected teacher: ResNet without label smoothing")

    print("\n[4/5] Distilling selected ResNet teacher into SimpleCNN")
    student_cnn = SimpleCNN(num_classes=10).to(device)
    kd_cnn_path = os.path.join(args.output_dir, "simple_cnn_kd.pth")
    student_cnn, kd_cnn_val_acc = train_kd_standard(
        student=student_cnn,
        teacher=teacher,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        save_path=kd_cnn_path,
        temperature=args.temperature,
        alpha=args.alpha,
    )
    _, kd_cnn_test_acc = evaluate(student_cnn, test_loader, device)
    kd_cnn_flops, kd_cnn_params = profile_model(student_cnn, device)
    rows.append(
        RunMetrics(
            name=f"SimpleCNN KD (teacher={teacher_name})",
            val_acc=kd_cnn_val_acc,
            test_acc=kd_cnn_test_acc,
            flops=kd_cnn_flops,
            params=kd_cnn_params,
            checkpoint_path=kd_cnn_path,
        )
    )

    print("\n[5/5] Distilling selected ResNet teacher into MobileNet with true-class teacher confidence")
    student_mobilenet = MobileNetV2(num_classes=10).to(device)
    kd_mnet_path = os.path.join(args.output_dir, "mobilenet_true_class_kd.pth")
    student_mobilenet, kd_mnet_val_acc = train_kd_true_class_prob(
        student=student_mobilenet,
        teacher=teacher,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        save_path=kd_mnet_path,
        temperature=args.temperature,
        alpha=args.alpha,
        num_classes=10,
    )
    _, kd_mnet_test_acc = evaluate(student_mobilenet, test_loader, device)
    kd_mnet_flops, kd_mnet_params = profile_model(student_mobilenet, device)
    rows.append(
        RunMetrics(
            name=f"MobileNet true-class KD (teacher={teacher_name})",
            val_acc=kd_mnet_val_acc,
            test_acc=kd_mnet_test_acc,
            flops=kd_mnet_flops,
            params=kd_mnet_params,
            checkpoint_path=kd_mnet_path,
        )
    )

    print_summary(rows)
    append_results(rows, args.results_file)

    print("\nTeacher vs student complexity highlights:")
    print(f"ResNet teacher FLOPs/params: {teacher_flops:,} / {teacher_params:,}")
    print(f"SimpleCNN KD FLOPs/params:  {kd_cnn_flops:,} / {kd_cnn_params:,}")
    print(f"MobileNet KD FLOPs/params:  {kd_mnet_flops:,} / {kd_mnet_params:,}")


if __name__ == "__main__":
    main()
