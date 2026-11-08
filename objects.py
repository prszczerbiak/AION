from __future__ import annotations

from dataclasses import dataclass
from functools import total_ordering
from typing import Callable, Sequence


@dataclass
class NeuronBlock:
    """Single hidden neuron block H_i:
    [n_inputs input_weights | 1 bias | n_outputs output_weights]
    """

    input_weights: list[float]
    bias: float
    output_weights: list[float]

    @property
    def genes(self) -> list[float]:
        """Returns flattened block genes: [*input_weights, bias, *output_weights]."""
        return [*self.input_weights, self.bias, *self.output_weights]

    def __len__(self) -> int:
        return len(self.input_weights) + 1 + len(self.output_weights)

    def copy(self) -> NeuronBlock:
        return NeuronBlock(
            input_weights=self.input_weights.copy(),
            bias=self.bias,
            output_weights=self.output_weights.copy(),
        )

    @classmethod
    def from_genes(cls, genes: Sequence[float], n_inputs: int, n_outputs: int) -> NeuronBlock:
        expected = n_inputs + 1 + n_outputs
        if len(genes) != expected:
            raise ValueError(f"NeuronBlock requires {expected} genes, got {len(genes)}")
        input_weights = list(genes[:n_inputs])
        bias = float(genes[n_inputs])
        output_weights = list(genes[n_inputs + 1 : expected])
        return cls(input_weights=input_weights, bias=bias, output_weights=output_weights)


class Population:
    individuals: list[Individual]
    generation: int

    def __init__(
        self,
        individuals: list[Individual] | None = None,
        generation: int = 0,
    ):
        self.individuals = individuals if individuals is not None else []
        self.generation = generation

    def __len__(self) -> int:
        return len(self.individuals)

    def __iter__(self):
        return iter(self.individuals)

    def append(self, individual: Individual):
        self.individuals.append(individual)

    def extend(self, individuals: list[Individual]):
        self.individuals.extend(individuals)

    @property
    def best_individual(self) -> Individual | None:
        if not self.individuals:
            return None
        return max(
            self.individuals,
            key=lambda ind: ind.fitness if ind.fitness is not None else float("-inf"),
        )

    def copy(self) -> Population:
        return Population(
            individuals=[ind.copy() for ind in self.individuals],
            generation=self.generation,
        )

    def __repr__(self) -> str:
        best_fit = getattr(self.best_individual, "fitness", None)
        return f"Population(size={len(self.individuals)}, generation={self.generation}, best_fitness={best_fit})"


@total_ordering
class Individual:
    """Individual chromosome grouped by hidden neuron blocks:
    - `blocks`: n_hidden hidden neuron blocks, each [n_inputs input_weights | bias | n_outputs output_weights]
    - `output_biases`: n_outputs output layer biases
    """

    blocks: list[NeuronBlock]
    output_biases: list[float]
    fitness: float | None

    def __init__(
        self,
        blocks: list[NeuronBlock] | None = None,
        output_biases: list[float] | None = None,
        genes: list[float] | None = None,
        n_inputs: int | None = None,
        n_hidden: int | None = None,
        n_outputs: int | None = None,
        fitness: float | None = None,
    ):
        self.fitness = fitness

        if blocks is not None and output_biases is not None:
            self.blocks = blocks
            self.output_biases = output_biases
        elif genes is not None and n_inputs is not None and n_hidden is not None and n_outputs is not None:
            parsed = self.from_genes(
                genes,
                n_inputs=n_inputs,
                n_hidden=n_hidden,
                n_outputs=n_outputs,
                fitness=fitness,
            )
            self.blocks = parsed.blocks
            self.output_biases = parsed.output_biases
        else:
            self.blocks = blocks if blocks is not None else []
            self.output_biases = output_biases if output_biases is not None else []

    @property
    def genes(self) -> list[float] | None:
        """Returns the full flat chromosome: [Block H1, Block H2, ..., Block H_{n_hidden}, output_biases]."""
        if not self.blocks and not self.output_biases:
            return None
        flat: list[float] = []
        for block in self.blocks:
            flat.extend(block.genes)
        flat.extend(self.output_biases)
        return flat

    @classmethod
    def from_genes(
        cls,
        genes: Sequence[float],
        n_inputs: int,
        n_hidden: int,
        n_outputs: int,
        fitness: float | None = None,
    ) -> Individual:
        """Builds an Individual (blocks H1..H_{n_hidden} + output_biases) from a flat gene vector."""
        genes_per_block = n_inputs + 1 + n_outputs
        total_genes = n_hidden * genes_per_block + n_outputs
        if len(genes) != total_genes:
            raise ValueError(
                f"Invalid number of genes: expected {total_genes} "
                f"({n_hidden} * {genes_per_block} + {n_outputs}), got {len(genes)}"
            )

        blocks: list[NeuronBlock] = []
        for i in range(n_hidden):
            start = i * genes_per_block
            end = start + genes_per_block
            blocks.append(NeuronBlock.from_genes(genes[start:end], n_inputs=n_inputs, n_outputs=n_outputs))

        output_biases = list(genes[n_hidden * genes_per_block :])
        return cls(blocks=blocks, output_biases=output_biases, fitness=fitness)

    def __repr__(self) -> str:
        n_blocks = len(self.blocks)
        block_size = len(self.blocks[0]) if self.blocks else 0
        n_out_bias = len(self.output_biases)
        total = n_blocks * block_size + n_out_bias
        return (
            f"Individual(blocks={n_blocks}x{block_size}, "
            f"output_biases={n_out_bias}, total_genes={total}, fitness={self.fitness})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Individual):
            return False
        return self.fitness == other.fitness

    def __lt__(self, other: Individual) -> bool:
        if not isinstance(other, Individual):
            return NotImplemented
        if self.fitness is None or other.fitness is None:
            raise ValueError("Fitness is not defined for comparison")
        return self.fitness < other.fitness

    def copy(self) -> Individual:
        return Individual(
            blocks=[b.copy() for b in self.blocks],
            output_biases=self.output_biases.copy(),
            fitness=self.fitness,
        )

    def calculate_fitness(self, func: Callable[[Individual], float]):
        if not self.blocks and not self.output_biases:
            raise ValueError("Genes are not defined")
        self.fitness = func(self)
