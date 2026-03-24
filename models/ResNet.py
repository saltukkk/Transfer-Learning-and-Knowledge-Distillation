"""ResNet components used for CIFAR-10 classification."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class LambdaLayer(nn.Module):
    """Apply an inline tensor transform inside a module graph."""

    def __init__(self, lambd: Callable[[Tensor], Tensor]) -> None:
        """Initialize with a callable tensor transform.

        Args:
            lambd: Callable applied to input tensors in ``forward``.

        Returns:
            None.
        """
        super().__init__()
        self.lambd = lambd

    def forward(self, x: Tensor) -> Tensor:
        """Apply the configured lambda transform.

        Args:
            x: Input tensor.

        Returns:
            Transformed tensor.
        """
        return self.lambd(x)


class BasicBlock(nn.Module):
    """Basic residual block with two 3x3 convolutions."""

    expansion = 1

    def __init__(
        self,
        in_channels: int,
        channels: int,
        stride: int = 1,
        norm: Callable[[int], nn.Module] = nn.BatchNorm2d,
        option: str = "B",
    ) -> None:
        """Initialize block layers and shortcut behavior.

        Args:
            in_channels: Number of input channels.
            channels: Number of output channels for main path convolutions.
            stride: Stride for the first convolution.
            norm: Normalization layer factory.
            option: Shortcut option ("A" or "B").

        Returns:
            None.
        """
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = norm(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = norm(channels)
        self.shortcut: nn.Module = nn.Sequential()

        if stride != 1 or in_channels != channels:
            if option == "A":
                self.shortcut = LambdaLayer(
                    lambda x: F.pad(
                        x[:, :, ::2, ::2],
                        (0, 0, 0, 0, channels // 4, channels // 4),
                        "constant",
                        0,
                    )
                )
            elif option == "B":
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_channels, self.expansion * channels, kernel_size=1, stride=stride, bias=False),
                    norm(self.expansion * channels),
                )

    def forward(self, x: Tensor) -> Tensor:
        """Run residual block forward pass.

        Args:
            x: Input tensor of shape ``(batch_size, channels, height, width)``.

        Returns:
            Output tensor with residual connection applied.
        """
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    """CIFAR-style ResNet backbone and classifier head."""

    def __init__(
        self,
        block: type[BasicBlock],
        num_blocks: list[int],
        norm: Callable[[int], nn.Module] = nn.BatchNorm2d,
        num_classes: int = 10,
    ) -> None:
        """Initialize stem, residual stages, and classifier.

        Args:
            block: Residual block class used to build stages.
            num_blocks: Number of blocks per stage.
            norm: Normalization layer factory.
            num_classes: Number of output classes.

        Returns:
            None.
        """
        super().__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = norm(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], norm=norm, stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], norm=norm, stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], norm=norm, stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], norm=norm, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(
        self,
        block: type[BasicBlock],
        channels: int,
        num_blocks: int,
        norm: Callable[[int], nn.Module],
        stride: int,
    ) -> nn.Sequential:
        """Construct one residual stage.

        Args:
            block: Residual block class used to instantiate blocks.
            channels: Output channels for the stage.
            num_blocks: Number of blocks in the stage.
            norm: Normalization layer factory.
            stride: Stride for the first block in the stage.

        Returns:
            Residual stage as ``nn.Sequential``.
        """
        strides = [stride] + [1] * (num_blocks - 1)
        layers: list[nn.Module] = []

        for block_stride in strides:
            layers.append(block(self.in_channels, channels, block_stride, norm))
            self.in_channels = channels * block.expansion

        return nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """Compute class logits for an input image batch.

        Args:
            x: Input tensor of shape ``(batch_size, 3, height, width)``.

        Returns:
            Class logits of shape ``(batch_size, num_classes)``.
        """
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out
