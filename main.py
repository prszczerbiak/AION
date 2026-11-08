import time
from functools import partial
from fitness import evaluate_accuracy
from loader.loader import DataLoader
from ga.ga import GeneticAlgorithm
from ga.config import (
    calculate_nn_fitness,
    initialization_nn,
    crossover_nn,
    selection_nn,
    mutate_nn,
    elitism_function,
)


def main():
    loader = DataLoader(n_hidden=16)
    data = loader.load()

    print(
        f"Network: {data.n_inputs} -> {data.n_hidden} -> {data.n_outputs} | "
        f"Genes per block: {data.genes_per_block} | Total genes: {data.total_genes}"
    )

    ga = GeneticAlgorithm(
        dataset=data,
        fitness_function=partial(calculate_nn_fitness, dataset=data),
        initialization_function=initialization_nn,
        crossover_function=crossover_nn,
        mutation_function=mutate_nn,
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
