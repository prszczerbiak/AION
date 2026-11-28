from __future__ import annotations

import random
from typing import Sequence

from loader.objects import DataSet, normalize_hidden_layers
from objects import Individual, NeuronBlock, Population


def create_random_individual(
    layer_sizes: Sequence[int],
    low: float = -1.0,
    high: float = 1.0,
) -> Individual:
    """Builds a single individual grouped into layers of neuron blocks:
    for each consecutive pair (prev_size, curr_size) in layer_sizes, creates curr_size
    NeuronBlocks, each with [prev_size input_weights | 1 bias].
    """
    sizes = list(layer_sizes)
    if len(sizes) < 2:
        raise ValueError("layer_sizes must contain at least input and output sizes")
    if any(size <= 0 for size in sizes):
        raise ValueError("All layer sizes must be positive integers")

    layers: list[list[NeuronBlock]] = []
    for prev_size, curr_size in zip(sizes[:-1], sizes[1:]):
        layer = [
            NeuronBlock(
                input_weights=[random.uniform(low, high) for _ in range(prev_size)],
                bias=random.uniform(low, high),
            )
            for _ in range(curr_size)
        ]
        layers.append(layer)

    return Individual(layers=layers)


def initialization_nn(
    size: int,
    dataset: DataSet,
    n_inputs: int | None = None,
    hidden_layers: Sequence[int] | int | None = None,
    n_outputs: int | None = None,
    low: float = -1.0,
    high: float = 1.0,
) -> Population:
    """Initializes a population of individuals for a network of shape
    n_inputs -> *hidden_layers -> n_outputs.
    """
    inputs = n_inputs if n_inputs is not None else dataset.n_inputs
    hidden = (
        normalize_hidden_layers(hidden_layers)
        if hidden_layers is not None
        else dataset.hidden_layers
    )
    outputs = n_outputs if n_outputs is not None else dataset.n_outputs

    layer_sizes = [inputs, *hidden, outputs]
    individuals = [
        create_random_individual(layer_sizes=layer_sizes, low=low, high=high)
        for _ in range(size)
    ]
    return Population(individuals=individuals)
