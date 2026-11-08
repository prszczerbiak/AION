from __future__ import annotations

import random

from loader.objects import DataSet
from objects import Individual, NeuronBlock, Population


def create_random_individual(
    n_inputs: int,
    n_hidden: int,
    n_outputs: int,
    low: float = -1.0,
    high: float = 1.0,
) -> Individual:
    """Builds a single individual grouped into hidden neuron blocks:
    - n_hidden blocks, each: [n_inputs input_weights | 1 bias | n_outputs output_weights]
    - n_outputs genes at the end representing output layer biases
    """
    blocks: list[NeuronBlock] = []
    for _ in range(n_hidden):
        input_weights = [random.uniform(low, high) for _ in range(n_inputs)]
        bias = random.uniform(low, high)
        output_weights = [random.uniform(low, high) for _ in range(n_outputs)]
        blocks.append(NeuronBlock(input_weights=input_weights, bias=bias, output_weights=output_weights))

    output_biases = [random.uniform(low, high) for _ in range(n_outputs)]
    return Individual(blocks=blocks, output_biases=output_biases)


def initialization_nn(
    size: int,
    dataset: DataSet,
    n_inputs: int | None = None,
    n_hidden: int | None = None,
    n_outputs: int | None = None,
    low: float = -1.0,
    high: float = 1.0,
) -> Population:
    """Initializes a population of individuals for a network of shape n_inputs -> n_hidden -> n_outputs."""
    inputs = n_inputs if n_inputs is not None else dataset.n_inputs
    hidden = n_hidden if n_hidden is not None else dataset.n_hidden
    outputs = n_outputs if n_outputs is not None else dataset.n_outputs

    individuals = [
        create_random_individual(
            n_inputs=inputs,
            n_hidden=hidden,
            n_outputs=outputs,
            low=low,
            high=high,
        )
        for _ in range(size)
    ]
    return Population(individuals=individuals)
