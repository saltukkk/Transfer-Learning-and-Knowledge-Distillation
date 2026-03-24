"""VGG family implementation for CIFAR-style image classification."""

from __future__ import annotations

from typing import Callable

import torch.nn as nn
from torch import Tensor


class VGG(nn.Module):
    """Configurable VGG model with selectable depth presets."""

    def __init__(
        self,
        dept: str,
        norm: Callable[[int], nn.Module] = nn.BatchNorm2d,
        num_class: int = 10,
    ) -> None:
        """Initialize VGG feature extractor and classifier blocks.

        Args:
            dept: VGG depth preset key ("11", "13", "16", or "19").
            norm: Normalization layer factory.
            num_class: Number of output classes.

        Returns:
            None.
        """
        super().__init__()
        self.features = self.make_layers_vgg(dept, norm)
        self.classifier = nn.Sequential(
            nn.Linear(512, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, num_class),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Run VGG forward pass and produce logits.

        Args:
            x: Input tensor of shape ``(batch_size, 3, height, width)``.

        Returns:
            Class logits of shape ``(batch_size, num_class)``.
        """
        output = self.features(x)
        output = output.view(output.size(0), -1)
        output = self.classifier(output)
        return output

    def make_layers_vgg(
        self,
        dept: str,
        norm: Callable[[int], nn.Module] = nn.BatchNorm2d,
    ) -> nn.Sequential:
        """Construct the feature extractor stack for a VGG depth preset.

        Args:
            dept: VGG depth preset key.
            norm: Normalization layer factory.

        Returns:
            Feature extractor as ``nn.Sequential``.

        Raises:
            KeyError: If ``dept`` is not present in supported presets.
        """
        layers: list[nn.Module] = []
        in_channels = 3
        cfg: dict[str, list[int | str]] = {
            "11": [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
            "13": [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
            "16": [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"],
            "19": [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M", 512, 512, 512, 512, "M", 512, 512, 512, 512, "M"],
        }

        for value in cfg[dept]:
            if value == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
                continue

            out_channels = int(value)
            conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
            layers.extend([conv2d, norm(out_channels), nn.ReLU(inplace=True)])
            in_channels = out_channels

        return nn.Sequential(*layers)
