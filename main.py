import time
from functools import partial

from fitness import evaluate_accuracy
from ga.config import (
    calculate_nn_fitness,
    crossover_nn_subnetwork,
    elitism_function,
    initialization_nn_backprop,
    mutate_nn_full_gradient,
    selection_nn,
)
from ga.ga import GeneticAlgorithm
from loader.loader import DataLoader

# Dowolna liczba warstw ukrytych, np.: (16,), (32, 16), (64, 32, 16) lub () (bez warstw ukrytych)
HIDDEN_LAYERS = (16,)


def main():
    loader = DataLoader(hidden_layers=HIDDEN_LAYERS)
    data = loader.load()

    arch = " -> ".join(str(s) for s in data.layer_sizes)
    print(
        f"Network: {arch} | "
        f"Genes per layer: {data.genes_per_layer} | Total genes: {data.total_genes}"
    )

    ga = GeneticAlgorithm(
        dataset=data,
        fitness_function=partial(calculate_nn_fitness, dataset=data),
        initialization_function=initialization_nn_backprop,
        crossover_function=crossover_nn_subnetwork,
        mutation_function=None,
        selection_function=selection_nn,
        elitism_function=elitism_function,
        population_size=100,
    )
    ga.mutation_function = partial(mutate_nn_full_gradient, dataset=data, budget=ga.budget)

    start = time.time()
    ga.initialize_population()
    init_best = ga.population.best_individual
    if init_best is not None:
        init_avg = sum(ind.fitness for ind in ga.population if ind.fitness is not None) / len(ga.population)
        print(
            f"Gen 0 (backprop): best={init_best.fitness:.4f} | "
            f"avg={init_avg:.4f} | "
            f"test={evaluate_accuracy(init_best, data.X_test, data.y_test):.4f}"
        )

    best = ga.run(500)

    print(f"Time:           {time.time() - start:.1f} s")
    print(f"Budget:         {ga.budget.summary()}")
    print(f"Best individual: {best}")
    if best is not None:
        print(f"Train accuracy: {evaluate_accuracy(best, data.X_train, data.y_train):.4f}")
        print(f"Test accuracy:  {evaluate_accuracy(best, data.X_test, data.y_test):.4f}")


if __name__ == "__main__":
    main()
