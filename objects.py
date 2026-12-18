from __future__ import annotations

from dataclasses import dataclass
from functools import total_ordering
from typing import Callable, Sequence


@dataclass
class NeuronBlock:
    """Single neuron block storing its incoming weights and bias:
    [prev_layer_size input_weights | 1 bias]
    """

    input_weights: list[float]
    bias: float

    @property
    def genes(self) -> list[float]:
        """Returns flattened neuron genes: [*input_weights, bias]."""
        return [*self.input_weights, self.bias]

    def __len__(self) -> int:
        return len(self.input_weights) + 1

    def copy(self) -> NeuronBlock:
        return NeuronBlock(
            input_weights=self.input_weights.copy(),
            bias=self.bias,
        )

    @classmethod
    def from_genes(cls, genes: Sequence[float], n_inputs: int) -> NeuronBlock:
        expected = n_inputs + 1
        if len(genes) != expected:
            raise ValueError(f"NeuronBlock requires {expected} genes, got {len(genes)}")
        input_weights = [float(w) for w in genes[:n_inputs]]
        bias = float(genes[n_inputs])
        return cls(input_weights=input_weights, bias=bias)


class Population:
    individuals: list[Individual]
    generation: int
    backprop_epochs: int

    def __init__(
        self,
        individuals: list[Individual] | None = None,
        generation: int = 0,
        backprop_epochs: int = 0,
    ):
        self.individuals = individuals if individuals is not None else []
        self.generation = generation
        self.backprop_epochs = backprop_epochs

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
            backprop_epochs=self.backprop_epochs,
        )

    def __repr__(self) -> str:
        best_fit = getattr(self.best_individual, "fitness", None)
        return f"Population(size={len(self.individuals)}, generation={self.generation}, best_fitness={best_fit})"


@total_ordering
class Individual:
    """Individual chromosome grouped by layers of neuron blocks:
    - `layers`: list of trainable layers (all hidden layers followed by the output layer),
      where each layer is a list of NeuronBlocks [prev_layer_size input_weights | bias].
    """

    layers: list[list[NeuronBlock]]
    fitness: float | None

    def __init__(
        self,
        layers: list[list[NeuronBlock]] | None = None,
        genes: Sequence[float] | None = None,
        layer_sizes: Sequence[int] | None = None,
        fitness: float | None = None,
    ):
        self.fitness = fitness

        if layers is not None:
            self.layers = layers
        elif genes is not None and layer_sizes is not None:
            parsed = self.from_genes(
                genes,
                layer_sizes=layer_sizes,
                fitness=fitness,
            )
            self.layers = parsed.layers
        else:
            self.layers = []

    @property
    def layer_sizes(self) -> list[int]:
        """Infers full network architecture [n_inputs, *hidden_layers, n_outputs] from layers."""
        if not self.layers or not self.layers[0]:
            return []
        return [len(self.layers[0][0].input_weights), *(len(layer) for layer in self.layers)]

    @property
    def hidden_layers(self) -> list[list[NeuronBlock]]:
        """All hidden layers (empty list if the network has no hidden layers)."""
        return self.layers[:-1]

    @property
    def output_layer(self) -> list[NeuronBlock]:
        """The final (output) layer of neurons."""
        return self.layers[-1] if self.layers else []

    @property
    def genes(self) -> list[float] | None:
        """Returns the full flat chromosome concatenated layer by layer, neuron by neuron."""
        if not self.layers:
            return None
        flat: list[float] = []
        for layer in self.layers:
            for block in layer:
                flat.extend(block.genes)
        return flat

    @classmethod
    def from_genes(
        cls,
        genes: Sequence[float],
        layer_sizes: Sequence[int],
        fitness: float | None = None,
    ) -> Individual:
        """Builds an Individual from a flat gene vector and layer_sizes [n_inputs, *hidden_layers, n_outputs]."""
        sizes = list(layer_sizes)
        if len(sizes) < 2:
            raise ValueError("layer_sizes must contain at least input and output sizes")
        if any(size <= 0 for size in sizes):
            raise ValueError("All layer sizes must be positive integers")

        total_genes = sum(curr * (prev + 1) for prev, curr in zip(sizes[:-1], sizes[1:]))
        if len(genes) != total_genes:
            raise ValueError(
                f"Invalid number of genes: expected {total_genes} for architecture {sizes}, got {len(genes)}"
            )

        layers: list[list[NeuronBlock]] = []
        offset = 0
        for prev_size, curr_size in zip(sizes[:-1], sizes[1:]):
            block_size = prev_size + 1
            layer: list[NeuronBlock] = []
            for _ in range(curr_size):
                layer.append(NeuronBlock.from_genes(genes[offset : offset + block_size], n_inputs=prev_size))
                offset += block_size
            layers.append(layer)

        return cls(layers=layers, fitness=fitness)

    def __repr__(self) -> str:
        arch = "->".join(str(s) for s in self.layer_sizes) if self.layer_sizes else "empty"
        total = sum(len(block) for layer in self.layers for block in layer)
        return f"Individual(architecture={arch}, total_genes={total}, fitness={self.fitness})"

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
            layers=[[block.copy() for block in layer] for layer in self.layers],
            fitness=self.fitness,
        )

    def calculate_fitness(self, func: Callable[[Individual], float]):
        if not self.layers:
            raise ValueError("Genes are not defined")
        self.fitness = func(self)
