from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from fitness import unpack_individual_weights
from objects import Individual


@dataclass
class SubnetworkMask:
    """Search result; masks use the project's (n_inputs, n_outputs) orientation."""

    masks: list[np.ndarray]
    score: float
    optimal: bool
    explored_nodes: int


@dataclass(frozen=True)
class _Edge:
    layer: int
    source: int
    target: int
    u: int
    v: int
    strength: float


def _connected_and_has_path(
    edges: list[_Edge],
    required: set[int],
    sizes: list[int],
    offsets: list[int],
) -> bool:
    """Checks undirected connectivity AND a directed input-to-output path."""
    adjacency: dict[int, list[int]] = {}
    for edge in edges:
        adjacency.setdefault(edge.u, []).append(edge.v)
        adjacency.setdefault(edge.v, []).append(edge.u)

    seen = {next(iter(required))}
    pending = list(seen)
    while pending:
        for neighbor in adjacency.get(pending.pop(), []):
            if neighbor not in seen:
                seen.add(neighbor)
                pending.append(neighbor)
    if not (required | adjacency.keys()) <= seen:
        return False

    reachable = set(range(sizes[0]))
    # Edges are sorted by strength, so propagate separately through each layer.
    for layer in range(len(sizes) - 1):
        reachable = {edge.v for edge in edges if edge.layer == layer and edge.u in reachable}
        if not reachable:
            return False
    return bool(reachable & set(range(offsets[-1], offsets[-1] + sizes[-1])))


def _can_complete(
    selected: tuple[int, ...],
    index: int,
    edges: list[_Edge],
    edge_u: list[int],
    edge_v: list[int],
    required: set[int],
    budget: int,
    sizes: list[int],
    total_nodes: int,
    suffix_safe_index: int,
) -> bool:
    """Prunes disconnected terminals and insufficient budgets to join components."""
    parent = list(range(total_nodes))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    terminals = set(required)
    for idx in selected:
        u = edge_u[idx]
        v = edge_v[idx]
        parent[find(u)] = find(v)
        terminals.add(u)
        terminals.add(v)
    if len({find(node) for node in terminals}) - 1 > budget:
        return False

    if index <= suffix_safe_index:
        return True

    for idx in range(index, len(edges)):
        parent[find(edge_u[idx])] = find(edge_v[idx])
    if len({find(node) for node in terminals}) != 1:
        return False

    reachable = set(range(sizes[0]))
    for layer in range(len(sizes) - 1):
        next_reachable: set[int] = set()
        for idx in selected:
            edge = edges[idx]
            if edge.layer == layer and edge.u in reachable:
                next_reachable.add(edge.v)
        for idx in range(index, len(edges)):
            edge = edges[idx]
            if edge.layer == layer and edge.u in reachable:
                next_reachable.add(edge.v)
        if not next_reachable:
            return False
        reachable = next_reachable
    return True


def build_subnetwork_masks(
    individual: Individual,
    seed_neuron: tuple[int, int],
    max_connections: int,
    max_search_nodes: int | None = None,
) -> SubnetworkMask:
    """Maximizes layer-normalized |w| under a connected edge budget.

    seed_neuron indexes individual.layers (hidden layers only), then its neuron.
    All outputs and at least one directed input-to-output path must be included.
    Each layer is normalized by max(|W|); an all-zero layer has zero scores.
    Zero-valued weights remain selectable graph edges and consume budget.
    The iterative include/exclude search is exact by default. A node limit returns
    a feasible incumbent with optimal=False unless optimality was established.
    """
    sizes = individual.layer_sizes
    if len(sizes) < 3 or any(size <= 0 for size in sizes):
        raise ValueError("A nonempty hidden layer is required")
    seed_layer, seed_index = seed_neuron
    if not (0 <= seed_layer < len(sizes) - 2 and 0 <= seed_index < sizes[seed_layer + 1]):
        raise ValueError("seed_neuron must identify a hidden neuron")
    if isinstance(max_connections, bool) or not isinstance(max_connections, int) or max_connections <= 0:
        raise ValueError("max_connections must be a positive integer")
    if max_search_nodes is not None and (
        isinstance(max_search_nodes, bool) or not isinstance(max_search_nodes, int) or max_search_nodes <= 0
    ):
        raise ValueError("max_search_nodes must be a positive integer or None")
    # Every feasible graph needs an input, all outputs and one neuron per hidden layer.
    minimum = len(sizes) - 2 + sizes[-1]
    if max_connections < minimum:
        raise ValueError(f"max_connections must be at least {minimum} for this architecture")

    weights = unpack_individual_weights(individual)
    offsets = [0]
    for size in sizes[:-1]:
        offsets.append(offsets[-1] + size)
    edges: list[_Edge] = []
    strengths = []
    for layer, (W, b) in enumerate(weights):
        if W.shape != (sizes[layer], sizes[layer + 1]):
            raise ValueError("Inconsistent neuron input dimensions")
        if not np.isfinite(W).all() or not np.isfinite(b).all():
            raise ValueError("Weights and biases must be finite")
        absolute = np.abs(W)
        scale = float(absolute.max())
        normalized = absolute / scale if scale else absolute
        strengths.append(normalized)
        for source in range(W.shape[0]):
            for target in range(W.shape[1]):
                edges.append(_Edge(
                    layer, source, target, offsets[layer] + source,
                    offsets[layer + 1] + target, float(normalized[source, target]),
                ))
    edges.sort(key=lambda edge: edge.strength, reverse=True)
    budget = min(max_connections, len(edges))
    required = {offsets[seed_layer + 1] + seed_index}
    required.update(range(offsets[-1], offsets[-1] + sizes[-1]))

    # Start with a feasible chain through the seed, then attach every output.
    chain = {seed_layer + 1: seed_index}
    for layer in range(seed_layer, -1, -1):
        chain[layer] = int(np.argmax(strengths[layer][:, chain[layer + 1]]))
    for layer in range(seed_layer + 1, len(weights) - 1):
        chain[layer + 1] = int(np.argmax(strengths[layer][chain[layer], :]))
    positions = {(layer, chain[layer], chain[layer + 1]) for layer in range(len(weights) - 1)}
    positions.update((len(weights) - 1, chain[len(weights) - 1], j) for j in range(sizes[-1]))
    best = [i for i, edge in enumerate(edges) if (edge.layer, edge.source, edge.target) in positions]
    vertices = {node for i in best for node in (edges[i].u, edges[i].v)}
    chosen = set(best)
    while len(best) < budget:
        for i, edge in enumerate(edges):
            if i not in chosen and (edge.u in vertices or edge.v in vertices):
                best.append(i)
                chosen.add(i)
                vertices.update((edge.u, edge.v))
                break
    best_score = math.fsum(edges[i].strength for i in best)

    # Precompute suffix safety threshold: for index <= suffix_safe_index,
    # edges[index:] alone connects all nodes and contains an input-to-output path.
    total_nodes = sum(sizes)
    edge_u = [edge.u for edge in edges]
    edge_v = [edge.v for edge in edges]
    edge_strength = [edge.strength for edge in edges]
    prefix_strength = [0.0]
    for s in edge_strength:
        prefix_strength.append(prefix_strength[-1] + s)

    uf_parent = list(range(total_nodes))

    def uf_find(node: int) -> int:
        while uf_parent[node] != node:
            uf_parent[node] = uf_parent[uf_parent[node]]
            node = uf_parent[node]
        return node

    components = total_nodes
    suffix_connected_idx = -1
    for i in range(len(edges) - 1, -1, -1):
        ru = uf_find(edge_u[i])
        rv = uf_find(edge_v[i])
        if ru != rv:
            uf_parent[ru] = rv
            components -= 1
            if components == 1:
                suffix_connected_idx = i
                break

    by_layer: list[list[int]] = [[] for _ in range(len(sizes) - 1)]
    for i, edge in enumerate(edges):
        by_layer[edge.layer].append(i)
    best_reach = [-1] * total_nodes
    for u in range(sizes[0]):
        best_reach[u] = len(edges)
    for layer_indices in by_layer:
        for i in layer_indices:
            ru = best_reach[edge_u[i]]
            if ru >= 0:
                cand = i if i < ru else ru
                v = edge_v[i]
                if cand > best_reach[v]:
                    best_reach[v] = cand
    suffix_path_idx = max(best_reach[offsets[-1] : offsets[-1] + sizes[-1]])
    suffix_safe_index = min(suffix_connected_idx, suffix_path_idx)

    # Ignore connectivity for the optimistic bound: take the strongest remaining
    # edges up to the remaining budget. This is a relaxation of every completion.
    stack: list[tuple[int, tuple[int, ...], float]] = [(0, (), 0.0)]
    explored = 0
    num_edges = len(edges)
    while stack and (max_search_nodes is None or explored < max_search_nodes):
        index, selected, score = stack.pop()
        explored += 1
        slots = budget - len(selected)
        end = index + slots
        if end > num_edges:
            end = num_edges
        upper_approx = score + (prefix_strength[end] - prefix_strength[index])
        # Numerical tolerance only; scores are in [0, budget].
        if upper_approx <= best_score - 1e-9:
            continue
        if upper_approx <= best_score + 1e-9:
            upper = math.fsum([score, *edge_strength[index:end]])
            if upper <= best_score + 1e-12:
                continue
        if slots == 0 or index == num_edges:
            selected_edges = [edges[i] for i in selected]
            if _connected_and_has_path(selected_edges, required, sizes, offsets):
                best, best_score = list(selected), score
            continue
        if not _can_complete(
            selected,
            index,
            edges,
            edge_u,
            edge_v,
            required,
            slots,
            sizes,
            total_nodes,
            suffix_safe_index,
        ):
            continue
        # LIFO: explore inclusion first; the exclusion branch remains on the stack.
        stack.append((index + 1, selected, score))
        stack.append((index + 1, (*selected, index), score + edge_strength[index]))

    masks = [np.zeros_like(W, dtype=bool) for W, _ in weights]
    for i in best:
        edge = edges[i]
        masks[edge.layer][edge.source, edge.target] = True
    return SubnetworkMask(masks, best_score, not stack, explored)
