from __future__ import annotations

from functools import partial

from fitness import calculate_nn_fitness
from ga.crossover import crossover_nn, crossover_nn_subnetwork
from ga.initialization import initialization_nn, initialization_nn_backprop
from ga.gradient_mutation import mutate_nn_full_gradient, mutate_nn_gradient
from ga.selection import elitism_function, selection_nn

selection_nn = partial(selection_nn, percentage=0.1)
elitism_function = partial(elitism_function, percentage=0.05)

initialization_nn_backprop = partial(
    initialization_nn_backprop,
    epochs=1,
    lr=0.01,
    batch_size=64,
    optimizer="adam",
)

mutate_nn_gradient = partial(
    mutate_nn_gradient,
    mutation_rate=0.2,
    max_connections=128,
    lr=0.05,
    max_search_nodes=200,
)
mutate_nn_full_gradient = partial(
    mutate_nn_full_gradient,
    mutation_rate=0.2,
    lr=0.5,
)
crossover_nn = partial(crossover_nn, crossover_rate=0.7, alpha=0.1)
crossover_nn_subnetwork = partial(
    crossover_nn_subnetwork,
    max_connections=128,
    crossover_rate=0.7,
    alpha=0.1,
    max_search_nodes=200,
)

__all__ = [
    "partial",
    "calculate_nn_fitness",
    "selection_nn",
    "initialization_nn",
    "initialization_nn_backprop",
    "crossover_nn",
    "crossover_nn_subnetwork",
    "mutate_nn_gradient",
    "mutate_nn_full_gradient",
    "elitism_function",
]
