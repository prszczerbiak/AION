from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class DataSet:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    n_inputs: int
    n_hidden: int = 16
    n_outputs: int = 10

    @property
    def genes_per_block(self) -> int:
        """Number of genes in a single hidden neuron block: n_inputs + 1 (bias) + n_outputs."""
        return self.n_inputs + 1 + self.n_outputs

    @property
    def total_genes(self) -> int:
        """Total number of genes in the chromosome: n_hidden * genes_per_block + n_outputs."""
        return self.n_hidden * self.genes_per_block + self.n_outputs

    @property
    def layer_sizes(self) -> list[int]:
        """Network layer sizes: [n_inputs, n_hidden, n_outputs]."""
        return [self.n_inputs, self.n_hidden, self.n_outputs]

    @property
    def dimension(self) -> int:
        """Alias for total_genes."""
        return self.total_genes
