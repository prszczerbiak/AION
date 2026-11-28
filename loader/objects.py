from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def normalize_hidden_layers(hidden_layers: Sequence[int] | int) -> tuple[int, ...]:
    """Normalizes hidden layer specification (int or sequence of ints) into a validated tuple."""
    if isinstance(hidden_layers, bool):
        raise ValueError("hidden_layers cannot be a boolean")
    if isinstance(hidden_layers, int):
        if hidden_layers <= 0:
            raise ValueError(
                "Hidden layer size must be positive; pass () for a network with no hidden layers"
            )
        return (hidden_layers,)

    normalized = tuple(int(size) for size in hidden_layers)
    if any(isinstance(size, bool) or size <= 0 for size in hidden_layers):
        raise ValueError("All hidden layer sizes must be positive integers")
    return normalized


@dataclass
class DataSet:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    n_inputs: int
    hidden_layers: tuple[int, ...] = (16,)
    n_outputs: int = 10

    def __post_init__(self) -> None:
        if self.n_inputs <= 0:
            raise ValueError("n_inputs must be a positive integer")
        if self.n_outputs <= 0:
            raise ValueError("n_outputs must be a positive integer")
        self.hidden_layers = normalize_hidden_layers(self.hidden_layers)

    @property
    def n_hidden_layers(self) -> int:
        """Number of hidden layers in the network."""
        return len(self.hidden_layers)

    @property
    def layer_sizes(self) -> list[int]:
        """Full network layer sizes: [n_inputs, *hidden_layers, n_outputs]."""
        return [self.n_inputs, *self.hidden_layers, self.n_outputs]

    @property
    def genes_per_neuron(self) -> list[int]:
        """Number of genes per NeuronBlock (prev_layer_size + 1 bias) for each trainable layer."""
        return [prev_size + 1 for prev_size in self.layer_sizes[:-1]]

    @property
    def genes_per_layer(self) -> list[int]:
        """Number of genes in each trainable layer: curr_size * (prev_size + 1)."""
        return [
            curr_size * (prev_size + 1)
            for prev_size, curr_size in zip(self.layer_sizes[:-1], self.layer_sizes[1:])
        ]

    @property
    def total_genes(self) -> int:
        """Total number of genes (weights + biases) in the chromosome."""
        return sum(self.genes_per_layer)

    @property
    def dimension(self) -> int:
        """Alias for total_genes."""
        return self.total_genes
