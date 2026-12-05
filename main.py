import time
from functools import partial

from fitness import evaluate_accuracy
from ga.config import (
    calculate_nn_fitness,
    crossover_nn,
    elitism_function,
    initialization_nn,
    mutate_nn_gradient,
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
        initialization_function=initialization_nn,
        crossover_function=crossover_nn,
        mutation_function=partial(mutate_nn_gradient, dataset=data),
        selection_function=selection_nn,
        elitism_function=elitism_function,
        population_size=100,
    )

    start = time.time()
    best = ga.run(50)

    print(f"Time:           {time.time() - start:.1f} s")
    print(f"Best individual: {best}")
    if best is not None:
        print(f"Train accuracy: {evaluate_accuracy(best, data.X_train, data.y_train):.4f}")
        print(f"Test accuracy:  {evaluate_accuracy(best, data.X_test, data.y_test):.4f}")


if __name__ == "__main__":
    main()
