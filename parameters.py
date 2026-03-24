"""Typed configuration parsing for training and evaluation scripts."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Literal

Mode = Literal["train", "test", "both"]
DatasetName = Literal["mnist", "cifar10"]
ModelName = Literal["mlp", "cnn", "vgg", "resnet", "mobilenet"]
AdaptationName = Literal["resize_freeze", "conv_finetune"]
VGGDepth = Literal["11", "13", "16", "19"]


@dataclass
class DataConfig:
    """Dataset and normalization settings.

    Attributes:
        dataset: Dataset identifier.
        data_dir: Root directory used for downloads/caching.
        num_workers: Number of dataloader worker processes.
        mean: Dataset mean for normalization.
        std: Dataset standard deviation for normalization.
        imagenet_mean: ImageNet mean used by pretrained backbones.
        imagenet_std: ImageNet standard deviation used by pretrained backbones.
        input_size: Flattened input size for MLP-style models.
        num_classes: Number of output classes.
    """

    dataset: DatasetName
    data_dir: str
    num_workers: int
    mean: tuple[float, ...]
    std: tuple[float, ...]
    imagenet_mean: tuple[float, float, float]
    imagenet_std: tuple[float, float, float]
    input_size: int
    num_classes: int


@dataclass
class ModelConfig:
    """Model-selection and architecture settings.

    Attributes:
        model: Model family identifier.
        pretrained: Whether to load pretrained torchvision weights.
        adaptation: CIFAR adaptation strategy for pretrained models.
        resize_size: Target side length for resize-based adaptation.
        freeze_stages: Number of early stages to freeze.
        hidden_sizes: Hidden layer widths for MLP.
        dropout: Dropout rate for MLP.
        vgg_depth: VGG depth preset.
        resnet_layers: Block counts for each ResNet stage.
    """

    model: ModelName
    pretrained: bool
    adaptation: AdaptationName
    resize_size: int
    freeze_stages: int
    hidden_sizes: list[int]
    dropout: float
    vgg_depth: VGGDepth
    resnet_layers: tuple[int, int, int, int]


@dataclass
class TrainingConfig:
    """Training hyperparameters and run artifacts.

    Attributes:
        epochs: Number of training epochs.
        batch_size: Mini-batch size.
        learning_rate: Optimizer learning rate.
        weight_decay: Optimizer weight decay.
        save_path: Checkpoint output path.
        results_file: CSV path for experiment logs.
        log_interval: Batch interval for progress logging.
        best_val_acc: Best validation accuracy observed in training.
    """

    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    save_path: str
    results_file: str
    log_interval: int
    best_val_acc: float | None = None


@dataclass
class RuntimeConfig:
    """Runtime controls for execution mode and device.

    Attributes:
        mode: Execution mode (train/test/both).
        seed: Global random seed.
        device: Requested device string.
    """

    mode: Mode
    seed: int
    device: str


@dataclass
class AppConfig:
    """Top-level grouped configuration used across the repository.

    Attributes:
        data: Dataset-specific settings.
        model: Model-specific settings.
        training: Optimization and logging settings.
        runtime: Execution and environment settings.
    """

    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    runtime: RuntimeConfig


def _build_parser() -> argparse.ArgumentParser:
    """Build and return the command-line parser.

    Returns:
        Configured ``argparse.ArgumentParser`` instance.
    """
    parser = argparse.ArgumentParser(description="Deep Learning on MNIST / CIFAR-10")

    parser.add_argument("--mode", choices=["train", "test", "both"], default="both")
    parser.add_argument("--dataset", choices=["mnist", "cifar10"], default="mnist")
    parser.add_argument("--model", choices=["mlp", "cnn", "vgg", "resnet", "mobilenet"], default="mlp")
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Use torchvision pretrained backbone (supported: resnet, vgg on cifar10)",
    )
    parser.add_argument(
        "--adaptation",
        choices=["resize_freeze", "conv_finetune"],
        default="resize_freeze",
        help="CIFAR-10 adaptation strategy for pretrained models",
    )
    parser.add_argument(
        "--resize_size",
        type=int,
        default=224,
        help="Target image size for resize_freeze adaptation",
    )
    parser.add_argument(
        "--freeze_stages",
        type=int,
        default=2,
        help="How many early stages to freeze for resize_freeze",
    )
    parser.add_argument(
        "--results_file",
        type=str,
        default="experiment_results.csv",
        help="CSV file where experiment summaries are appended",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--vgg_depth", choices=["11", "13", "16", "19"], default="16")
    parser.add_argument(
        "--resnet_layers",
        type=int,
        nargs=4,
        default=[2, 2, 2, 2],
        metavar=("L1", "L2", "L3", "L4"),
        help="Number of blocks per ResNet layer (default: 2 2 2 2 = ResNet-18)",
    )
    return parser


def _validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Validate argument combinations before creating dataclasses.

    Args:
        args: Parsed command-line arguments.
        parser: Parser used to surface validation errors.

    Returns:
        None.
    """
    if args.pretrained:
        if args.dataset != "cifar10":
            parser.error("--pretrained currently supports only --dataset cifar10")
        if args.model not in ("resnet", "vgg"):
            parser.error("--pretrained currently supports only --model resnet or --model vgg")
        if args.resize_size < 32:
            parser.error("--resize_size must be >= 32")

    if args.adaptation == "conv_finetune" and args.freeze_stages != 0:
        parser.error("--freeze_stages must be 0 for --adaptation conv_finetune")


def _dataset_stats(dataset: DatasetName) -> tuple[int, tuple[float, ...], tuple[float, ...]]:
    """Return flattened input size and normalization statistics.

    Args:
        dataset: Dataset identifier.

    Returns:
        Tuple of ``(input_size, mean, std)``.
    """
    if dataset == "mnist":
        return 784, (0.1307,), (0.3081,)

    return 3072, (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)


def get_params() -> AppConfig:
    """Parse CLI arguments and build the full application configuration.

    Returns:
        Structured ``AppConfig`` object.
    """
    parser = _build_parser()
    args = parser.parse_args()
    _validate_args(args, parser)

    input_size, mean, std = _dataset_stats(args.dataset)

    data_config = DataConfig(
        dataset=args.dataset,
        data_dir="./data",
        num_workers=2,
        mean=mean,
        std=std,
        imagenet_mean=(0.485, 0.456, 0.406),
        imagenet_std=(0.229, 0.224, 0.225),
        input_size=input_size,
        num_classes=10,
    )

    model_config = ModelConfig(
        model=args.model,
        pretrained=args.pretrained,
        adaptation=args.adaptation,
        resize_size=args.resize_size,
        freeze_stages=args.freeze_stages,
        hidden_sizes=[512, 256, 128],
        dropout=0.3,
        vgg_depth=args.vgg_depth,
        resnet_layers=tuple(args.resnet_layers),
    )

    training_config = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=1e-4,
        save_path="best_model.pth",
        results_file=args.results_file,
        log_interval=100,
    )

    runtime_config = RuntimeConfig(
        mode=args.mode,
        seed=42,
        device=args.device,
    )

    return AppConfig(
        data=data_config,
        model=model_config,
        training=training_config,
        runtime=runtime_config,
    )
