from __future__ import annotations

from functools import partial

from fitness import calculate_nn_fitness
from ga.crossover import crossover_nn
from ga.initialization import initialization_nn
from ga.mutation import mutate_nn
from ga.selection import elitism_function, selection_nn

selection_nn = partial(selection_nn, percentage=0.1)
elitism_function = partial(elitism_function, percentage=0.05)

mutate_nn = partial(mutate_nn, mutation_rate=0.2, gene_mutation_rate=0.15, sigma=0.15)
crossover_nn = partial(crossover_nn, crossover_rate=0.7, alpha=0.1)

__all__ = [
    "partial",
    "calculate_nn_fitness",
    "selection_nn",
    "initialization_nn",
    "crossover_nn",
    "mutate_nn",
    "elitism_function",
]
