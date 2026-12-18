from __future__ import annotations

from collections import deque
import math
import random
from typing import Sequence

import numpy as np

from ga.subnetwork import build_subnetwork_masks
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


def _align_parent_to_reference(
    reference: Individual,
    parent: Individual,
) -> Individual:
    """Aligns `parent` layer-by-layer to `reference` without averaging weights.

    Permutes hidden neurons greedily by minimum Euclidean distance and propagates
    each permutation to the next layer's incoming weights. Output neurons keep
    their fixed class order; only their incoming weights are reordered.
    """
    num_layers = len(reference.layers)
    aligned_layers: list[list[NeuronBlock]] = []
    prev_perm: list[int] | None = None

    for layer_idx in range(num_layers - 1):
        ref_layer = reference.layers[layer_idx]
        p_layer = parent.layers[layer_idx]
        if prev_perm is not None:
            p_layer = _reorder_layer_inputs(p_layer, prev_perm)

        if layer_idx == num_layers - 2:
            ref_out = reference.layers[-1]
            p_out = parent.layers[-1]
            features1 = [
                [*b.input_weights, b.bias, *(out_b.input_weights[i] for out_b in ref_out)]
                for i, b in enumerate(ref_layer)
            ]
            features2 = [
                [*b.input_weights, b.bias, *(out_b.input_weights[j] for out_b in p_out)]
                for j, b in enumerate(p_layer)
            ]
        else:
            features1 = [b.genes for b in ref_layer]
            features2 = [b.genes for b in p_layer]

        perm = _pair_most_similar_neurons(features1, features2)
        aligned_layers.append([p_layer[j].copy() for j in perm])
        prev_perm = perm

    p_out_layer = parent.layers[-1]
    if prev_perm is not None:
        aligned_out = _reorder_layer_inputs(p_out_layer, prev_perm)
    else:
        aligned_out = [block.copy() for block in p_out_layer]
    aligned_layers.append(aligned_out)

    return Individual(layers=aligned_layers)


def _extract_hidden_neurons_from_masks(
    masks: Sequence[np.ndarray],
) -> set[tuple[int, int]]:
    """Extracts hidden neuron coordinates (layer_idx, neuron_idx) touched by any True edge."""
    num_hidden_layers = len(masks) - 1
    touched: set[tuple[int, int]] = set()
    for mask_idx, mask in enumerate(masks):
        if mask_idx > 0:
            for src_idx in np.flatnonzero(mask.any(axis=1)):
                touched.add((mask_idx - 1, int(src_idx)))
        if mask_idx < num_hidden_layers:
            for dst_idx in np.flatnonzero(mask.any(axis=0)):
                touched.add((mask_idx, int(dst_idx)))
    return touched


def crossover_nn_subnetwork_cycle(
    parent1: Individual,
    parent2: Individual,
    max_connections: int,
    crossover_rate: float = 0.7,
    max_search_nodes: int | None = None,
    max_cycle_ratio: float = 0.6,
) -> list[Individual]:
    """Generalized Cycle Crossover (CX) on closed subnetworks.

    1. Aligns parent2 functionally to parent1 without averaging weights.
    2. Expands a cycle of interdependent hidden neurons via BFS from a random
       hidden seed using `build_subnetwork_masks` on both parents (excluding
       input and output layers), bounded by `max_cycle_ratio`.
    3. Swaps the closed set of hidden neuron blocks between deep copies of the
       parents; for neurons in the last hidden layer, also swaps their outgoing
       weights across all output neurons.
    """
    if not parent1.layers or not parent2.layers:
        raise ValueError("Parent layers are not defined")
    if parent1.layer_sizes != parent2.layer_sizes:
        raise ValueError(
            f"Parents have incompatible architectures: {parent1.layer_sizes} vs {parent2.layer_sizes}"
        )
    if (
        isinstance(crossover_rate, bool)
        or not isinstance(crossover_rate, (int, float))
        or not math.isfinite(crossover_rate)
        or not 0.0 <= crossover_rate <= 1.0
    ):
        raise ValueError("crossover_rate must be finite and in [0, 1]")
    if (
        isinstance(max_cycle_ratio, bool)
        or not isinstance(max_cycle_ratio, (int, float))
        or not math.isfinite(max_cycle_ratio)
        or not 0.0 < max_cycle_ratio <= 1.0
    ):
        raise ValueError("max_cycle_ratio must be finite and in (0, 1]")
    if isinstance(max_connections, bool) or not isinstance(max_connections, int) or max_connections <= 0:
        raise ValueError("max_connections must be a positive integer")
    if max_search_nodes is not None and (
        isinstance(max_search_nodes, bool)
        or not isinstance(max_search_nodes, int)
        or max_search_nodes <= 0
    ):
        raise ValueError("max_search_nodes must be a positive integer or None")

    hidden_neurons = [
        (layer_idx, neuron_idx)
        for layer_idx, layer in enumerate(parent1.hidden_layers)
        for neuron_idx in range(len(layer))
    ]
    if not hidden_neurons or crossover_rate == 0.0 or random.random() > crossover_rate:
        return [parent1.copy(), parent2.copy()]

    aligned_p2 = _align_parent_to_reference(parent1, parent2)

    seed = random.choice(hidden_neurons)
    cycle_neurons: set[tuple[int, int]] = {seed}
    frontier: deque[tuple[int, int]] = deque([seed])
    max_cycle_size = max(1, int(len(hidden_neurons) * max_cycle_ratio))

    while frontier and len(cycle_neurons) < max_cycle_size:
        current = frontier.popleft()
        sub1 = build_subnetwork_masks(
            parent1,
            current,
            max_connections,
            max_search_nodes=max_search_nodes,
        )
        sub2 = build_subnetwork_masks(
            aligned_p2,
            current,
            max_connections,
            max_search_nodes=max_search_nodes,
        )
        discovered = sorted(
            _extract_hidden_neurons_from_masks(sub1.masks)
            | _extract_hidden_neurons_from_masks(sub2.masks)
        )
        random.shuffle(discovered)
        for neuron in discovered:
            if len(cycle_neurons) >= max_cycle_size:
                break
            if neuron not in cycle_neurons:
                cycle_neurons.add(neuron)
                frontier.append(neuron)

    child1 = parent1.copy()
    child2 = aligned_p2.copy()
    last_hidden_idx = len(child1.layers) - 2

    for layer_idx, neuron_idx in cycle_neurons:
        block1 = child1.layers[layer_idx][neuron_idx].copy()
        block2 = child2.layers[layer_idx][neuron_idx].copy()
        child1.layers[layer_idx][neuron_idx] = block2
        child2.layers[layer_idx][neuron_idx] = block1

        if layer_idx == last_hidden_idx:
            for out_idx in range(len(child1.layers[-1])):
                w1 = child1.layers[-1][out_idx].input_weights[neuron_idx]
                w2 = child2.layers[-1][out_idx].input_weights[neuron_idx]
                child1.layers[-1][out_idx].input_weights[neuron_idx] = w2
                child2.layers[-1][out_idx].input_weights[neuron_idx] = w1

    child1.fitness = None
    child2.fitness = None
    return [child1, child2]


def _pair_most_similar_neurons_optimal(
    features1: list[list[float]],
    features2: list[list[float]],
) -> list[int]:
    """Pairs neurons from parent1 and parent2 optimally by minimum total squared
    Euclidean distance using the Hungarian algorithm (`linear_sum_assignment`).

    Falls back to greedy pairing if SciPy is unavailable.
    """
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:
        return _pair_most_similar_neurons(features1, features2)

    a = np.asarray(features1, dtype=np.float64)
    b = np.asarray(features2, dtype=np.float64)
    sq_dists = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
    _, col_ind = linear_sum_assignment(sq_dists)
    return col_ind.tolist()


def _align_parent_optimal(
    reference: Individual,
    parent: Individual,
) -> Individual:
    """Aligns `parent` layer-by-layer to `reference` using optimal linear assignment
    without averaging weights.

    Permutes hidden neurons to minimize total squared Euclidean distance per layer
    (including outgoing weights to the fixed output layer for the last hidden layer)
    and propagates each permutation to the next layer's incoming weights.
    """
    num_layers = len(reference.layers)
    aligned_layers: list[list[NeuronBlock]] = []
    prev_perm: list[int] | None = None

    for layer_idx in range(num_layers - 1):
        ref_layer = reference.layers[layer_idx]
        p_layer = parent.layers[layer_idx]
        if prev_perm is not None:
            p_layer = _reorder_layer_inputs(p_layer, prev_perm)

        if layer_idx == num_layers - 2:
            ref_out = reference.layers[-1]
            p_out = parent.layers[-1]
            features1 = [
                [*b.input_weights, b.bias, *(out_b.input_weights[i] for out_b in ref_out)]
                for i, b in enumerate(ref_layer)
            ]
            features2 = [
                [*b.input_weights, b.bias, *(out_b.input_weights[j] for out_b in p_out)]
                for j, b in enumerate(p_layer)
            ]
        else:
            features1 = [b.genes for b in ref_layer]
            features2 = [b.genes for b in p_layer]

        perm = _pair_most_similar_neurons_optimal(features1, features2)
        aligned_layers.append([p_layer[j].copy() for j in perm])
        prev_perm = perm

    p_out_layer = parent.layers[-1]
    if prev_perm is not None:
        aligned_out = _reorder_layer_inputs(p_out_layer, prev_perm)
    else:
        aligned_out = [block.copy() for block in p_out_layer]
    aligned_layers.append(aligned_out)

    return Individual(layers=aligned_layers)


def crossover_nn_subnetwork(
    parent1: Individual,
    parent2: Individual,
    max_connections: int = 128,
    crossover_rate: float = 0.8,
    alpha: float = 0.3,
    max_search_nodes: int | None = 50,
) -> list[Individual]:
    """Coherent subnetwork-masked BLX-alpha crossover built on `build_subnetwork_masks`.

    Designed for pure-crossover evolution (without mutation) of pre-trained networks:
    1. Aligns `parent2` functionally to `parent1` layer-by-layer using optimal linear
       assignment (Hungarian algorithm), preserving weight values without averaging.
    2. Selects a random hidden seed neuron and extracts a high-magnitude connected
       input-to-output subnetwork mask from both `parent1` and `aligned_p2` via
       `build_subnetwork_masks` (2 searches total per crossover).
    3. Recombines ONLY the edges in the union subnetwork mask (`sub1 | sub2`) and
       the biases of neurons receiving active subnetwork edges, using a single
       coherent BLX-alpha coefficient per layer (`beta ~ U(-alpha, 1 + alpha)`).
       All weights outside the subnetwork stay intact in each child, preserving the
       host network's backbone while smoothly exploring the subnetwork subspace.

    For networks without hidden layers (`hidden_layers=()`), performs coherent
    layer-level BLX-alpha on the output layer.
    """
    if not parent1.layers or not parent2.layers:
        raise ValueError("Parent layers are not defined")
    if parent1.layer_sizes != parent2.layer_sizes:
        raise ValueError(
            f"Parents have incompatible architectures: {parent1.layer_sizes} vs {parent2.layer_sizes}"
        )
    if (
        isinstance(crossover_rate, bool)
        or not isinstance(crossover_rate, (int, float))
        or not math.isfinite(crossover_rate)
        or not 0.0 <= crossover_rate <= 1.0
    ):
        raise ValueError("crossover_rate must be finite and in [0, 1]")
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or alpha < 0.0
    ):
        raise ValueError("alpha must be finite and non-negative")
    if isinstance(max_connections, bool) or not isinstance(max_connections, int) or max_connections <= 0:
        raise ValueError("max_connections must be a positive integer")
    if max_search_nodes is not None and (
        isinstance(max_search_nodes, bool)
        or not isinstance(max_search_nodes, int)
        or max_search_nodes <= 0
    ):
        raise ValueError("max_search_nodes must be a positive integer or None")

    if crossover_rate == 0.0 or random.random() > crossover_rate:
        return [parent1.copy(), parent2.copy()]

    hidden_neurons = [
        (layer_idx, neuron_idx)
        for layer_idx, layer in enumerate(parent1.hidden_layers)
        for neuron_idx in range(len(layer))
    ]
    if not hidden_neurons:
        # Linear network without hidden layers: coherent BLX-alpha on the output layer.
        beta = random.uniform(-alpha, 1.0 + alpha)
        c1_out: list[NeuronBlock] = []
        c2_out: list[NeuronBlock] = []
        for b1, b2 in zip(parent1.layers[0], parent2.layers[0]):
            w1_new = [beta * w1 + (1.0 - beta) * w2 for w1, w2 in zip(b1.input_weights, b2.input_weights)]
            w2_new = [(1.0 - beta) * w1 + beta * w2 for w1, w2 in zip(b1.input_weights, b2.input_weights)]
            c1_out.append(NeuronBlock(input_weights=w1_new, bias=beta * b1.bias + (1.0 - beta) * b2.bias))
            c2_out.append(NeuronBlock(input_weights=w2_new, bias=(1.0 - beta) * b1.bias + beta * b2.bias))
        return [Individual(layers=[c1_out]), Individual(layers=[c2_out])]

    aligned_p2 = _align_parent_optimal(parent1, parent2)
    seed = random.choice(hidden_neurons)

    sub1 = build_subnetwork_masks(
        parent1,
        seed,
        max_connections,
        max_search_nodes=max_search_nodes,
    )
    sub2 = build_subnetwork_masks(
        aligned_p2,
        seed,
        max_connections,
        max_search_nodes=max_search_nodes,
    )

    child1 = parent1.copy()
    child2 = aligned_p2.copy()

    for layer_idx, (m1, m2) in enumerate(zip(sub1.masks, sub2.masks)):
        union_mask = m1 | m2
        if not union_mask.any():
            continue

        beta = random.uniform(-alpha, 1.0 + alpha)
        one_minus_beta = 1.0 - beta

        srcs, dsts = np.nonzero(union_mask)
        p1_layer = parent1.layers[layer_idx]
        p2_layer = aligned_p2.layers[layer_idx]
        c1_layer = child1.layers[layer_idx]
        c2_layer = child2.layers[layer_idx]

        for src, dst in zip(srcs, dsts):
            s_i = int(src)
            d_i = int(dst)
            w1 = p1_layer[d_i].input_weights[s_i]
            w2 = p2_layer[d_i].input_weights[s_i]
            c1_layer[d_i].input_weights[s_i] = beta * w1 + one_minus_beta * w2
            c2_layer[d_i].input_weights[s_i] = one_minus_beta * w1 + beta * w2

        for dst in np.flatnonzero(union_mask.any(axis=0)):
            d_i = int(dst)
            b1 = p1_layer[d_i].bias
            b2 = p2_layer[d_i].bias
            c1_layer[d_i].bias = beta * b1 + one_minus_beta * b2
            c2_layer[d_i].bias = one_minus_beta * b1 + beta * b2

    child1.fitness = None
    child2.fitness = None
    return [child1, child2]
