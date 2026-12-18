from __future__ import annotations

import math
import random
import warnings
from typing import TYPE_CHECKING

import numpy as np

from fitness import unpack_individual_weights
from ga.subnetwork import build_subnetwork_masks
from loader.objects import DataSet
from objects import Individual, NeuronBlock

if TYPE_CHECKING:
    from ga.ga import OperationalBudget


def mutate_nn_gradient(
    individual: Individual,
    dataset: DataSet,
    max_connections: int,
    lr: float = 0.01,
    max_search_nodes: int | None = None,
    mutation_rate: float = 1.0,
) -> Individual:
    """One cross-entropy gradient step on edges of a random seed's subnetwork.

    Selects uniformly among all hidden neurons as the subnetwork seed. Uses
    dataset.X_train/y_train from DataLoader.load(); test data never participate.
    Forward and backward passes run on the full network; only masked subnetwork
    weights are updated while all biases and unmasked weights stay unchanged.
    Returns a deep copy, following mutate_nn's contract.
    mutation_rate is the per-individual probability; skipped mutations avoid
    subnetwork search and backpropagation and retain the original fitness.

    Requires PyTorch only when called. Exact branch and bound may be expensive;
    an optional search-node limit emits a warning if optimality is unproven.
    """
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    if not math.isfinite(mutation_rate) or not 0 <= mutation_rate <= 1:
        raise ValueError("mutation_rate must be finite and between 0 and 1")
    if mutation_rate < 1 and random.random() >= mutation_rate:
        return individual.copy()
    seeds = [
        (layer_index, neuron_index)
        for layer_index, layer in enumerate(individual.hidden_layers)
        for neuron_index in range(len(layer))
    ]
    if not seeds:
        raise ValueError("Gradient mutation requires at least one hidden neuron")
    X = np.asarray(dataset.X_train, dtype=np.float64)
    y = np.asarray(dataset.y_train)
    sizes = individual.layer_sizes
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != sizes[0] or not np.isfinite(X).all():
        raise ValueError("X_train must be a nonempty finite matrix matching the network inputs")
    if (
        y.shape != (len(X),) or not np.issubdtype(y.dtype, np.integer)
        or np.any(y < 0) or np.any(y >= sizes[-1])
    ):
        raise ValueError("y_train must contain one integer class index per sample")
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Gradient mutation requires PyTorch: pip install torch") from exc

    seed_layer, seed_index = random.choice(seeds)
    subnetwork = build_subnetwork_masks(
        individual, (seed_layer, seed_index), max_connections, max_search_nodes,
    )
    if not subnetwork.optimal:
        warnings.warn(
            "Subnetwork search reached max_search_nodes; using a feasible mask without an optimality guarantee",
            RuntimeWarning,
            stacklevel=2,
        )

    weights = unpack_individual_weights(individual)
    tensors = [torch.tensor(W, dtype=torch.float64, requires_grad=True) for W, _ in weights]
    activations = torch.tensor(X, dtype=torch.float64)
    for layer, (W, (_, b)) in enumerate(zip(tensors, weights)):
        activations = activations @ W + torch.tensor(b, dtype=torch.float64)
        if layer < len(tensors) - 1:
            activations = torch.relu(activations)
    # CrossEntropyLoss expects logits, not softmax probabilities.
    loss = torch.nn.CrossEntropyLoss()(activations, torch.tensor(y, dtype=torch.long))
    if not torch.isfinite(loss).item():
        raise ValueError("Non-finite network loss")
    loss.backward()

    mutated = individual.copy()
    changed = False
    for layer, mask in enumerate(subnetwork.masks):
        gradient = tensors[layer].grad.detach().numpy()
        for source, target in zip(*np.nonzero(mask)):
            old_weight = individual.layers[layer][target].input_weights[source]
            new_weight = old_weight - lr * float(gradient[source, target])
            if not math.isfinite(new_weight):
                raise ValueError("Non-finite gradient update")
            mutated.layers[layer][target].input_weights[source] = new_weight
            changed = changed or new_weight != old_weight
    if changed:
        mutated.fitness = None
    return mutated


def mutate_nn_full_gradient(
    individual: Individual,
    dataset: DataSet,
    lr: float = 0.05,
    mutation_rate: float = 1.0,
    budget: OperationalBudget | None = None,
) -> Individual:
    """One full-network cross-entropy gradient step across all weights and biases.

    Uses `dataset.X_train` and `dataset.y_train` only; test data never participate.
    Supports arbitrary architectures, including networks with no hidden layers.
    Returns a deep copy; skipped mutations (according to `mutation_rate`) avoid
    backpropagation and preserve the original fitness.
    """
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    if (
        isinstance(mutation_rate, bool)
        or not isinstance(mutation_rate, (int, float))
        or not math.isfinite(mutation_rate)
        or not 0 <= mutation_rate <= 1
    ):
        raise ValueError("mutation_rate must be finite and between 0 and 1")
    if not individual.layers:
        raise ValueError("Individual layers are not defined")
    if mutation_rate < 1 and random.random() >= mutation_rate:
        return individual.copy()

    X = np.asarray(dataset.X_train, dtype=np.float64)
    y = np.asarray(dataset.y_train)
    sizes = individual.layer_sizes
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != sizes[0] or not np.isfinite(X).all():
        raise ValueError("X_train must be a nonempty finite matrix matching the network inputs")
    if (
        y.shape != (len(X),)
        or not np.issubdtype(y.dtype, np.integer)
        or np.any(y < 0)
        or np.any(y >= sizes[-1])
    ):
        raise ValueError("y_train must contain one integer class index per sample")
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Gradient mutation requires PyTorch: pip install torch") from exc

    weights = unpack_individual_weights(individual)
    w_tensors = [torch.tensor(W, dtype=torch.float64, requires_grad=True) for W, _ in weights]
    b_tensors = [torch.tensor(b, dtype=torch.float64, requires_grad=True) for _, b in weights]

    activations = torch.tensor(X, dtype=torch.float64)
    for layer_idx, (W_t, b_t) in enumerate(zip(w_tensors, b_tensors)):
        activations = activations @ W_t + b_t
        if layer_idx < len(w_tensors) - 1:
            activations = torch.relu(activations)

    loss = torch.nn.CrossEntropyLoss()(activations, torch.tensor(y, dtype=torch.long))
    if not torch.isfinite(loss).item():
        raise ValueError("Non-finite network loss")
    loss.backward()

    if budget is not None:
        budget.mutation_backprop_steps += 1

    new_layers: list[list[NeuronBlock]] = []
    changed = False
    for (W_old, b_old), W_t, b_t in zip(weights, w_tensors, b_tensors):
        W_new = W_old - lr * W_t.grad.detach().numpy()
        b_new = b_old - lr * b_t.grad.detach().numpy()
        if not np.isfinite(W_new).all() or not np.isfinite(b_new).all():
            raise ValueError("Non-finite gradient update")
        if not changed and (np.any(W_new != W_old) or np.any(b_new != b_old)):
            changed = True
        W_new_T = W_new.T
        new_layers.append(
            [
                NeuronBlock(
                    input_weights=W_new_T[j].tolist(),
                    bias=float(b_new[j]),
                )
                for j in range(W_new_T.shape[0])
            ]
        )

    return Individual(layers=new_layers, fitness=None if changed else individual.fitness)
