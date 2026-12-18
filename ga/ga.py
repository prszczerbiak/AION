from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from objects import Individual, Population
from loader.objects import DataSet


@dataclass
class OperationalBudget:
    """Tracks computational/operational budget consumed by a GA run."""

    init_backprop_epochs: int = 0
    mutation_backprop_steps: int = 0
    fitness_evaluations: int = 0
    crossover_calls: int = 0
    mutation_calls: int = 0
    generations: int = 0

    def reset(self) -> None:
        self.init_backprop_epochs = 0
        self.mutation_backprop_steps = 0
        self.fitness_evaluations = 0
        self.crossover_calls = 0
        self.mutation_calls = 0
        self.generations = 0

    @property
    def total_forward_passes(self) -> int:
        """Full-dataset forward passes across initialization, gradient mutation, and fitness evaluation."""
        return self.init_backprop_epochs + self.mutation_backprop_steps + self.fitness_evaluations

    @property
    def total_backward_passes(self) -> int:
        """Full-dataset backward passes performed during initialization and gradient mutation."""
        return self.init_backprop_epochs + self.mutation_backprop_steps

    @property
    def equivalent_forward_passes(self) -> int:
        """Approximate forward-pass-equivalent cost (1 backprop pass ≈ 3 forward passes)."""
        return self.fitness_evaluations + 3 * self.total_backward_passes

    def summary(self) -> str:
        return (
            f"generations={self.generations}, "
            f"init_backprop_epochs={self.init_backprop_epochs}, "
            f"mutation_backprop_steps={self.mutation_backprop_steps}, "
            f"fitness_evals={self.fitness_evaluations}, "
            f"crossovers={self.crossover_calls}, "
            f"mutations={self.mutation_calls}, "
            f"equiv_forward_passes={self.equivalent_forward_passes}"
        )


class GeneticAlgorithm:
    dataset: DataSet
    population_size: int
    population: Population
    budget: OperationalBudget
    fitness_function: Callable[[Individual], float]
    initialization_function: Callable[[int, DataSet], Population]
    crossover_function: Callable[[Individual, Individual], list[Individual]]
    mutation_function: Callable[[Individual], Individual] | None
    selection_function: Callable[[Population], Individual]
    elitism_function: Callable[[Population], list[Individual]] | None

    def __init__(
        self,
        dataset: DataSet,
        fitness_function: Callable[[Individual], float],
        initialization_function: Callable[[int, DataSet], Population],
        crossover_function: Callable[[Individual, Individual], list[Individual]],
        mutation_function: Callable[[Individual], Individual] | None = None,
        selection_function: Callable[[Population], Individual] | None = None,
        elitism_function: Callable[[Population], list[Individual]] | None = None,
        population_size: int = 100,
    ):
        if selection_function is None:
            raise ValueError("selection_function is required")
        self.dataset = dataset
        self.fitness_function = fitness_function
        self.initialization_function = initialization_function
        self.crossover_function = crossover_function
        self.mutation_function = mutation_function
        self.selection_function = selection_function
        self.elitism_function = elitism_function
        self.population_size = population_size
        self.population = Population()
        self.budget = OperationalBudget()

    def initialize_population(self):
        self.budget.reset()
        self.population = self.initialization_function(self.population_size, self.dataset)
        self.budget.init_backprop_epochs = getattr(self.population, "backprop_epochs", 0)
        self.calculate_fitness()

    def calculate_fitness(self):
        for individual in self.population:
            if individual.fitness is None:
                individual.calculate_fitness(self.fitness_function)
                self.budget.fitness_evaluations += 1

    def select(self) -> Individual:
        return self.selection_function(self.population)

    def _select_parent_pair(self) -> tuple[Individual, Individual]:
        parent1 = self.select()
        parent2 = self.select()
        if len(self.population) > 1:
            for _ in range(5):
                if parent2 is not parent1:
                    break
                parent2 = self.select()
        return parent1, parent2

    def crossover(self, parent1: Individual, parent2: Individual) -> list[Individual]:
        self.budget.crossover_calls += 1
        return self.crossover_function(parent1, parent2)

    def mutate(self, individual: Individual) -> Individual:
        if self.mutation_function is None:
            return individual
        self.budget.mutation_calls += 1
        return self.mutation_function(individual)

    def step(self) -> Population:
        """Wykonuje jedno pokolenie algorytmu: selekcja par -> krzyżowanie -> (opcjonalna mutacja) -> ocena."""
        new_individuals: list[Individual] = []
        target_size = self.population_size

        saved_individuals = self.elitism_function(self.population) if self.elitism_function else []
        new_individuals.extend(saved_individuals)

        while len(new_individuals) < target_size:
            parent1, parent2 = self._select_parent_pair()
            children = self.crossover(parent1, parent2)
            if self.mutation_function is not None:
                children = [self.mutate(child) for child in children]
            new_individuals.extend(children)

        self.population = Population(
            individuals=new_individuals[:target_size],
            generation=self.population.generation + 1,
            backprop_epochs=self.population.backprop_epochs,
        )
        self.calculate_fitness()
        self.budget.generations += 1
        return self.population

    def run(
        self,
        generations: int,
        logger=None,
        max_fitness_evaluations: int | None = None,
    ) -> Individual | None:
        """Uruchamia pełną pętlę ewolucyjną przez zadaną liczbę pokoleń.

        logger: opcjonalny RunLogger zapisujący best/avg/worst każdego pokolenia.
        max_fitness_evaluations: opcjonalny limit liczby ocen fitness (budżetu operacyjnego).
        """
        if not self.population.individuals:
            self.initialize_population()

        if logger is not None:
            logger.log(0, [ind.fitness for ind in self.population])

        for _ in range(generations):
            if (
                max_fitness_evaluations is not None
                and self.budget.fitness_evaluations >= max_fitness_evaluations
            ):
                break
            self.step()
            if logger is not None:
                logger.log(
                    self.population.generation,
                    [ind.fitness for ind in self.population],
                )

        return self.population.best_individual
