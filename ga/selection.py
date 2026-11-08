from __future__ import annotations

import random
from objects import Individual, Population


def selection_nn(population: Population, percentage: float = 0.1) -> Individual:
    """Tournament selection with tournament size defined as a percentage of the population."""
    fraction = percentage if percentage <= 1.0 else percentage / 100.0
    k = max(1, int(len(population) * fraction))
    candidates = random.sample(population.individuals, k=k)
    return max(candidates)


def elitism_function(population: Population, percentage: float = 0.05) -> list[Individual]:
    """Elitism selecting the top percentage of best individuals from the population."""
    fraction = percentage if percentage <= 1.0 else percentage / 100.0
    count = max(1, int(len(population) * fraction)) if fraction > 0 else 0
    return [
        ind.copy()
        for ind in sorted(population, key=lambda ind: ind.fitness, reverse=True)[:count]
    ]
