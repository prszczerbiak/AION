from __future__ import annotations

import math
import random
import warnings

import numpy as np

from fitness import unpack_individual_weights
from ga.subnetwork import build_subnetwork_masks
from loader.objects import DataSet
from objects import Individual


def mutate_nn_gradient(
    individual: Individual,
    dataset: DataSet,
    max_connections: int,
    lr: float = 0.01,
    max_search_nodes: int | None = None,
    mutation_rate: float = 1.0,
) -> Individual:
    """One masked cross-entropy gradient step on edges incident to a random seed.

    Selects uniformly among all hidden neurons. Uses dataset.X_train/y_train
    from DataLoader.load(); test data never participate. Only masked incoming
    and outgoing seed weights are updated; all biases and other weights stay
    unchanged. Returns a deep copy, following mutate_nn's contract.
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
    for layer, (W, (_, b), mask) in enumerate(zip(tensors, weights, subnetwork.masks)):
        masked_weights = W * torch.tensor(mask, dtype=torch.float64)
        activations = activations @ masked_weights + torch.tensor(b, dtype=torch.float64)
        if layer < len(tensors) - 1:
            activations = torch.relu(activations)
    # CrossEntropyLoss expects logits, not softmax probabilities.
    loss = torch.nn.CrossEntropyLoss()(activations, torch.tensor(y, dtype=torch.long))
    if not torch.isfinite(loss).item():
        raise ValueError("Non-finite subnetwork loss")
    loss.backward()

    mutated = individual.copy()
    changed = False
    for layer in (seed_layer, seed_layer + 1):
        update_mask = np.zeros_like(subnetwork.masks[layer])
        if layer == seed_layer:
            update_mask[:, seed_index] = subnetwork.masks[layer][:, seed_index]
        else:
            update_mask[seed_index, :] = subnetwork.masks[layer][seed_index, :]
        gradient = tensors[layer].grad.detach().numpy()
        for source, target in zip(*np.nonzero(update_mask)):
            old_weight = individual.layers[layer][target].input_weights[source]
            new_weight = old_weight - lr * float(gradient[source, target])
            if not math.isfinite(new_weight):
                raise ValueError("Non-finite gradient update")
            mutated.layers[layer][target].input_weights[source] = new_weight
            changed = changed or new_weight != old_weight
    if changed:
        mutated.fitness = None
    return mutated
