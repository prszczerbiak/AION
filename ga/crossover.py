from __future__ import annotations

import math
import random
from objects import Individual, NeuronBlock


def _block_distance(block1: NeuronBlock, block2: NeuronBlock) -> float:
    """Euclidean distance between two hidden neuron blocks."""
    return math.dist(block1.genes, block2.genes)


def _pair_most_similar_blocks(
    blocks1: list[NeuronBlock],
    blocks2: list[NeuronBlock],
) -> list[tuple[NeuronBlock, NeuronBlock]]:
    """Pairs blocks from parent1 and parent2 greedily by minimum Euclidean distance."""
    n = len(blocks1)
    all_pairs = [
        (_block_distance(blocks1[i], blocks2[j]), i, j)
        for i in range(n)
        for j in range(n)
    ]
    all_pairs.sort(key=lambda item: item[0])

    used1: set[int] = set()
    used2: set[int] = set()
    matched: list[tuple[NeuronBlock, NeuronBlock]] = []

    for _, i, j in all_pairs:
        if i not in used1 and j not in used2:
            used1.add(i)
            used2.add(j)
            matched.append((blocks1[i], blocks2[j]))
            if len(matched) == n:
                break

    return matched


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
    """Crosses over a matched pair of similar neuron blocks using BLX-alpha blending."""
    in1, in2 = [], []
    for w1, w2 in zip(b1.input_weights, b2.input_weights):
        c1, c2 = _blend_values(w1, w2, alpha=alpha)
        in1.append(c1)
        in2.append(c2)

    bias1, bias2 = _blend_values(b1.bias, b2.bias, alpha=alpha)

    out1, out2 = [], []
    for w1, w2 in zip(b1.output_weights, b2.output_weights):
        c1, c2 = _blend_values(w1, w2, alpha=alpha)
        out1.append(c1)
        out2.append(c2)

    child_block1 = NeuronBlock(input_weights=in1, bias=bias1, output_weights=out1)
    child_block2 = NeuronBlock(input_weights=in2, bias=bias2, output_weights=out2)
    return child_block1, child_block2


def crossover_nn(
    parent1: Individual,
    parent2: Individual,
    crossover_rate: float = 0.7,
    alpha: float = 0.1,
) -> list[Individual]:
    """Similarity-matched neuron-block crossover:
    1. Finds the most similar neuron blocks between parent1 and parent2 and pairs them up.
    2. Performs BLX-alpha blend crossover within each matched pair of blocks and on output biases.
    """
    if not parent1.blocks or not parent2.blocks:
        raise ValueError("Parent blocks are not defined")

    if random.random() > crossover_rate:
        return [parent1.copy(), parent2.copy()]

    paired_blocks = _pair_most_similar_blocks(parent1.blocks, parent2.blocks)

    child1_blocks: list[NeuronBlock] = []
    child2_blocks: list[NeuronBlock] = []

    for b1, b2 in paired_blocks:
        cb1, cb2 = _crossover_block_pair(b1, b2, alpha=alpha)
        child1_blocks.append(cb1)
        child2_blocks.append(cb2)

    child1_biases: list[float] = []
    child2_biases: list[float] = []
    for ob1, ob2 in zip(parent1.output_biases, parent2.output_biases):
        c1, c2 = _blend_values(ob1, ob2, alpha=alpha)
        child1_biases.append(c1)
        child2_biases.append(c2)

    return [
        Individual(blocks=child1_blocks, output_biases=child1_biases),
        Individual(blocks=child2_blocks, output_biases=child2_biases),
    ]
