from __future__ import annotations

import random
from typing import Sequence

import numpy as np

from objects import Individual, NeuronBlock


def _pair_most_similar_neurons(
    features1: list[list[float]],
    features2: list[list[float]],
) -> list[int]:
    """Pairs neurons from parent1 and parent2 greedily by minimum Euclidean distance.

    Returns permutation `perm` such that parent1[i] is matched with parent2[perm[i]].
    """
    n = len(features1)
    a = np.asarray(features1, dtype=np.float64)
    b = np.asarray(features2, dtype=np.float64)
    sq_dists = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)

    flat_order = np.argsort(sq_dists.ravel())
    used1 = [False] * n
    used2 = [False] * n
    perm = [-1] * n
    matched = 0

    for flat_idx in flat_order:
        i, j = divmod(int(flat_idx), n)
        if not used1[i] and not used2[j]:
            used1[i] = True
            used2[j] = True
            perm[i] = j
            matched += 1
            if matched == n:
                break

    return perm


def _reorder_layer_inputs(
    layer: list[NeuronBlock],
    perm: Sequence[int],
) -> list[NeuronBlock]:
    """Reorders each neuron's incoming weights according to the previous layer's permutation."""
    return [
        NeuronBlock(
            input_weights=[block.input_weights[j] for j in perm],
            bias=block.bias,
        )
        for block in layer
    ]


def _blend_values(v1: float, v2: float, alpha: float = 0.1) -> tuple[float, float]:
    """BLX-alpha / arithmetic blend of two gene values producing two offspring values."""
    beta = random.uniform(-alpha, 1.0 + alpha)
    c1 = beta * v1 + (1.0 - beta) * v2
    c2 = (1.0 - beta) * v1 + beta * v2
    return c1, c2


def _crossover_block_pair(
    b1: NeuronBlock,
    b2: NeuronBlock,
    alpha: float = 0.1,
) -> tuple[NeuronBlock, NeuronBlock]:
    """Crosses over a matched pair of neuron blocks using BLX-alpha blending."""
    in1: list[float] = []
    in2: list[float] = []
    for w1, w2 in zip(b1.input_weights, b2.input_weights):
        c1, c2 = _blend_values(w1, w2, alpha=alpha)
        in1.append(c1)
        in2.append(c2)

    bias1, bias2 = _blend_values(b1.bias, b2.bias, alpha=alpha)
    return (
        NeuronBlock(input_weights=in1, bias=bias1),
        NeuronBlock(input_weights=in2, bias=bias2),
    )


def crossover_nn(
    parent1: Individual,
    parent2: Individual,
    crossover_rate: float = 0.7,
    alpha: float = 0.1,
) -> list[Individual]:
    """Layer-by-layer similarity-matched neuron-block crossover for arbitrary network depth:
    1. For each hidden layer l (from input toward output):
       - Reorders parent2's incoming weights in layer l using permutation from layer l - 1.
       - Matches neurons in layer l greedily by minimum Euclidean distance (for the last hidden
         layer, outgoing weights to the fixed output classes are also included in the distance).
       - Blends matched neuron pairs with BLX-alpha and propagates the permutation to layer l + 1.
    2. For the output layer (fixed class semantics, no neuron permutation):
       - Reorders parent2's incoming weights using the last hidden layer's permutation.
       - Blends corresponding output neurons 1-to-1 with BLX-alpha.
    """
    if not parent1.layers or not parent2.layers:
        raise ValueError("Parent layers are not defined")
    if parent1.layer_sizes != parent2.layer_sizes:
        raise ValueError(
            f"Parents have incompatible architectures: {parent1.layer_sizes} vs {parent2.layer_sizes}"
        )

    if random.random() > crossover_rate:
        return [parent1.copy(), parent2.copy()]

    num_layers = len(parent1.layers)
    child1_layers: list[list[NeuronBlock]] = []
    child2_layers: list[list[NeuronBlock]] = []
    prev_perm: list[int] | None = None

    # Hidden layers: align parent2 to parent1 and propagate permutations forward
    for layer_idx in range(num_layers - 1):
        p1_layer = parent1.layers[layer_idx]
        p2_layer = parent2.layers[layer_idx]
        if prev_perm is not None:
            p2_layer = _reorder_layer_inputs(p2_layer, prev_perm)

        if layer_idx == num_layers - 2:
            # Last hidden layer: include outgoing weights to the fixed output layer
            p1_out = parent1.layers[-1]
            p2_out = parent2.layers[-1]
            features1 = [
                [*b.input_weights, b.bias, *(out_b.input_weights[i] for out_b in p1_out)]
                for i, b in enumerate(p1_layer)
            ]
            features2 = [
                [*b.input_weights, b.bias, *(out_b.input_weights[j] for out_b in p2_out)]
                for j, b in enumerate(p2_layer)
            ]
        else:
            features1 = [b.genes for b in p1_layer]
            features2 = [b.genes for b in p2_layer]

        perm = _pair_most_similar_neurons(features1, features2)

        c1_layer: list[NeuronBlock] = []
        c2_layer: list[NeuronBlock] = []
        for i, j in enumerate(perm):
            cb1, cb2 = _crossover_block_pair(p1_layer[i], p2_layer[j], alpha=alpha)
            c1_layer.append(cb1)
            c2_layer.append(cb2)

        child1_layers.append(c1_layer)
        child2_layers.append(c2_layer)
        prev_perm = perm

    # Output layer: fixed class indices (never permuted), align inputs from last hidden layer
    p1_out_layer = parent1.layers[-1]
    p2_out_layer = parent2.layers[-1]
    if prev_perm is not None:
        p2_out_layer = _reorder_layer_inputs(p2_out_layer, prev_perm)

    c1_out: list[NeuronBlock] = []
    c2_out: list[NeuronBlock] = []
    for b1, b2 in zip(p1_out_layer, p2_out_layer):
        cb1, cb2 = _crossover_block_pair(b1, b2, alpha=alpha)
        c1_out.append(cb1)
        c2_out.append(cb2)

    child1_layers.append(c1_out)
    child2_layers.append(c2_out)

    return [
        Individual(layers=child1_layers),
        Individual(layers=child2_layers),
    ]
