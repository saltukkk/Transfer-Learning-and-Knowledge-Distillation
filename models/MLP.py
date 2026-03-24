"""Multilayer perceptron architectures for vectorized image inputs."""

from __future__ import annotations

from typing import Sequence

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class MLP(nn.Module):
	"""Batch-normalized MLP classifier with dropout regularization."""

	def __init__(
		self,
		input_size: int,
		hidden_sizes: Sequence[int],
		num_classes: int,
		dropout: float = 0.3,
	) -> None:
		"""Initialize a configurable MLP stack.

		Args:
			input_size: Flattened input dimension.
			hidden_sizes: Hidden-layer widths in order.
			num_classes: Number of output classes.
			dropout: Dropout probability used after each hidden layer.

		Returns:
			None.
		"""
		super().__init__()
		layers: list[nn.Module] = []
		in_dim = input_size

		for hidden_dim in hidden_sizes:
			layers.extend([
				nn.Linear(in_dim, hidden_dim),
				nn.BatchNorm1d(hidden_dim),
				nn.ReLU(),
				nn.Dropout(dropout),
			])
			in_dim = hidden_dim

		layers.append(nn.Linear(in_dim, num_classes))
		self.net = nn.Sequential(*layers)

	def forward(self, x: Tensor) -> Tensor:
		"""Run a forward pass after flattening input tensors per batch item.

		Args:
			x: Input tensor of shape ``(batch_size, ...)``.

		Returns:
			Class logits of shape ``(batch_size, num_classes)``.
		"""
		x = x.view(x.size(0), -1)
		return self.net(x)


class MLP2(nn.Module):
	"""Alternative MLP variant using explicit hidden-layer module lists."""

	def __init__(
		self,
		input_dim: int = 784,
		hidden_dims: Sequence[int] = (512, 256),
		num_classes: int = 10,
	) -> None:
		"""Initialize hidden and output layers.

		Args:
			input_dim: Flattened input dimension.
			hidden_dims: Hidden-layer widths.
			num_classes: Number of output classes.

		Returns:
			None.
		"""
		super().__init__()
		layers: list[nn.Module] = []
		prev_dim = input_dim

		for hidden_dim in hidden_dims:
			layers.append(nn.Linear(prev_dim, hidden_dim))
			prev_dim = hidden_dim

		self.hidden_layers = nn.ModuleList(layers)
		self.output_layer = nn.Linear(prev_dim, num_classes)

	def forward(self, x: Tensor) -> Tensor:
		"""Compute logits from flattened input features.

		Args:
			x: Input tensor of shape ``(batch_size, ...)``.

		Returns:
			Class logits of shape ``(batch_size, num_classes)``.
		"""
		x = x.view(x.size(0), -1)
		for layer in self.hidden_layers:
			x = F.relu(layer(x))
		return self.output_layer(x)
