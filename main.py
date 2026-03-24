"""Entry point for model build, train, and test workflows."""

from __future__ import annotations

import random
import ssl

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torchvision import models as tv_models

from models.MLP import MLP
from models.CNN import SimpleCNN
from models.ResNet import BasicBlock, ResNet
from models.VGG import VGG
from models.mobilenet import MobileNetV2
from parameters import AppConfig, get_params
from test import run_test
from train import run_training


# Fix for macOS SSL certificate verification error when downloading MNIST.
ssl._create_default_https_context = ssl._create_unverified_context


def set_seed(seed: int) -> None:
    """Set deterministic random seeds for reproducible training.

    Args:
        seed: Integer seed used for Python, NumPy, and PyTorch RNGs.

    Returns:
        None.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _replace_classifier(model_name: str, model: nn.Module, num_classes: int) -> None:
    """Replace classifier head layers for supported pretrained backbones.

    Args:
        model_name: Backbone identifier (for example, "resnet" or "vgg").
        model: Torchvision model instance to modify in-place.
        num_classes: Number of output classes for the final layer.

    Returns:
        None.

    Raises:
        ValueError: If ``model_name`` is not supported.
    """
    if model_name == "resnet":
        cast_model = model
        cast_model.fc = nn.Linear(cast_model.fc.in_features, num_classes)
        return

    if model_name == "vgg":
        cast_model = model
        cast_model.classifier[6] = nn.Linear(cast_model.classifier[6].in_features, num_classes)
        return

    raise ValueError(f"Unsupported pretrained model: {model_name}")


def _freeze_early_layers(model_name: str, model: nn.Module, freeze_stages: int) -> None:
    """Freeze early backbone stages for transfer learning.

    Args:
        model_name: Backbone identifier.
        model: Model whose parameter flags are updated in-place.
        freeze_stages: Number of early stage groups to freeze.

    Returns:
        None.

    Raises:
        ValueError: If ``model_name`` is not supported.
    """
    if freeze_stages <= 0:
        return

    if model_name == "resnet":
        stages = [model.conv1, model.bn1, model.layer1, model.layer2, model.layer3, model.layer4]
        for stage in stages[:freeze_stages]:
            for parameter in stage.parameters():
                parameter.requires_grad = False
        return

    if model_name == "vgg":
        conv_blocks: list[list[nn.Module]] = []
        current_block: list[nn.Module] = []
        for layer in model.features:
            current_block.append(layer)
            if isinstance(layer, nn.MaxPool2d):
                conv_blocks.append(current_block)
                current_block = []

        if current_block:
            conv_blocks.append(current_block)

        for block in conv_blocks[:freeze_stages]:
            for layer in block:
                for parameter in layer.parameters():
                    parameter.requires_grad = False
        return

    raise ValueError(f"Unsupported pretrained model for freezing: {model_name}")


def _modify_early_layers_for_cifar(model_name: str, model: nn.Module) -> None:
    """Modify early layers to better match CIFAR-10 spatial resolution.

    Args:
        model_name: Backbone identifier.
        model: Model to adjust in-place.

    Returns:
        None.

    Raises:
        ValueError: If ``model_name`` is not supported.
    """
    if model_name == "resnet":
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        return

    if model_name == "vgg":
        for idx, layer in enumerate(model.features):
            if isinstance(layer, nn.MaxPool2d):
                model.features[idx] = nn.Identity()
                break
        return

    raise ValueError(f"Unsupported pretrained model for conv modification: {model_name}")


def build_pretrained_model(config: AppConfig) -> nn.Module:
    """Build and adapt a pretrained torchvision model.

    Args:
        config: Application configuration containing model settings.

    Returns:
        Adapted pretrained model.

    Raises:
        ValueError: If model name or adaptation mode is unsupported.
    """
    model_name = config.model.model

    if model_name == "resnet":
        model = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
    elif model_name == "vgg":
        model = tv_models.vgg16(weights=tv_models.VGG16_Weights.DEFAULT)
    else:
        raise ValueError(f"Unsupported pretrained model: {model_name}")

    _replace_classifier(model_name, model, config.data.num_classes)

    if config.model.adaptation == "resize_freeze":
        _freeze_early_layers(model_name, model, config.model.freeze_stages)
    elif config.model.adaptation == "conv_finetune":
        _modify_early_layers_for_cifar(model_name, model)
    else:
        raise ValueError(f"Unknown adaptation: {config.model.adaptation}")

    return model


def build_model(config: AppConfig) -> nn.Module:
    """Create a model instance for selected dataset and architecture settings.

    Args:
        config: Application configuration.

    Returns:
        Instantiated model ready for device placement.

    Raises:
        ValueError: If the model/dataset combination is invalid or unknown.
    """
    model_name = config.model.model
    dataset = config.data.dataset

    if config.model.pretrained:
        return build_pretrained_model(config)

    if model_name == "mlp":
        return MLP(
            input_size=config.data.input_size,
            hidden_sizes=config.model.hidden_sizes,
            num_classes=config.data.num_classes,
            dropout=config.model.dropout,
        )

    if model_name == "cnn":
        if dataset == "mnist":
            raise ValueError("SimpleCNN is designed for 3-channel images; use cifar10 with cnn.")
        return SimpleCNN(num_classes=config.data.num_classes)

    if model_name == "vgg":
        if dataset == "mnist":
            raise ValueError("VGG is designed for 3-channel images; use cifar10 with vgg.")
        return VGG(dept=config.model.vgg_depth, num_class=config.data.num_classes)

    if model_name == "resnet":
        if dataset == "mnist":
            raise ValueError("ResNet is designed for 3-channel images; use cifar10 with resnet.")
        return ResNet(BasicBlock, list(config.model.resnet_layers), num_classes=config.data.num_classes)

    if model_name == "mobilenet":
        if dataset == "mnist":
            raise ValueError("MobileNetV2 is designed for 3-channel images; use cifar10 with mobilenet.")
        return MobileNetV2(num_classes=config.data.num_classes)

    raise ValueError(f"Unknown model: {model_name}")


def _resolve_device(requested_device: str) -> torch.device:
    """Resolve a usable runtime device.

    Args:
        requested_device: Preferred device string from configuration.

    Returns:
        Selected torch device, with graceful fallback behavior.
    """
    if requested_device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")

    if requested_device == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def main() -> None:
    """Run training/testing pipelines according to configured mode.

    Returns:
        None.
    """
    config = get_params()

    set_seed(config.runtime.seed)
    print(f"Seed set to: {config.runtime.seed}")
    print(f"Dataset: {config.data.dataset}  |  Model: {config.model.model}")

    device = _resolve_device(config.runtime.device)
    print(f"Using device: {device}")

    model = build_model(config).to(device)
    print(model)

    if config.runtime.mode in ("train", "both"):
        run_training(model, config, device)

    if config.runtime.mode in ("test", "both"):
        run_test(model, config, device)


if __name__ == "__main__":
    main()
