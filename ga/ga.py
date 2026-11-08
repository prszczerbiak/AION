from __future__ import annotations

from typing import Callable

from objects import Individual, Population
from loader.objects import DataSet


class GeneticAlgorithm:
    dataset: DataSet
    population_size: int
    population: Population
    fitness_function: Callable[[Individual], float]
    initialization_function: Callable[[int, DataSet], Population]
    crossover_function: Callable[[Individual, Individual], list[Individual]]
    mutation_function: Callable[[Individual], Individual]
    selection_function: Callable[[Population], Individual]
    elitism_function: Callable[[Population], list[Individual]] | None

    def __init__(
        self,
        dataset: DataSet,
        fitness_function: Callable[[Individual], float],
        initialization_function: Callable[[int, DataSet], Population],
        crossover_function: Callable[[Individual, Individual], list[Individual]],
        mutation_function: Callable[[Individual], Individual],
        selection_function: Callable[[Population], Individual],
        elitism_function: Callable[[Population], list[Individual]] | None = None,
        population_size: int = 100,
    ):
        self.dataset = dataset
        self.fitness_function = fitness_function
        self.initialization_function = initialization_function
        self.crossover_function = crossover_function
        self.mutation_function = mutation_function
        self.selection_function = selection_function
        self.elitism_function = elitism_function
        self.population_size = population_size
        self.population = Population()

    def initialize_population(self):
        self.population = self.initialization_function(self.population_size, self.dataset)
        self.calculate_fitness()

    def calculate_fitness(self):
        for individual in self.population:
            if individual.fitness is None:
                individual.calculate_fitness(self.fitness_function)

    def select(self) -> Individual:
        return self.selection_function(self.population)

    def crossover(self, parent1: Individual, parent2: Individual) -> list[Individual]:
        return self.crossover_function(parent1, parent2)

    def mutate(self, individual: Individual) -> Individual:
        return self.mutation_function(individual)

    def step(self) -> Population:
        """Wykonuje jedno pokolenie algorytmu: selekcja par -> krzyżowanie -> mutacja -> ocena."""
        new_individuals: list[Individual] = []
        target_size = self.population_size

        saved_individuals = self.elitism_function(self.population) if self.elitism_function else []
        new_individuals.extend(saved_individuals)

        while len(new_individuals) < target_size:
            parent1 = self.select()
            parent2 = self.select()
            children = self.crossover(parent1, parent2)
            mutated_children = [self.mutate(child) for child in children]
            new_individuals.extend(mutated_children)

        self.population = Population(
            individuals=new_individuals[:target_size],
            generation=self.population.generation + 1,
        )
        self.calculate_fitness()
        return self.population

    def run(self, generations: int, logger=None) -> Individual | None:
        """Uruchamia pełną pętlę ewolucyjną przez zadaną liczbę pokoleń.

        logger: opcjonalny RunLogger zapisujący best/avg/worst każdego pokolenia.
        """
        if not self.population.individuals:
            self.initialize_population()

        if logger is not None:
            logger.log(0, [ind.fitness for ind in self.population])

        for _ in range(generations):
            self.step()
            if logger is not None:
                logger.log(
                    self.population.generation,
                    [ind.fitness for ind in self.population],
                )

        return self.population.best_individual
