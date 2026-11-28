from __future__ import annotations

import math
import random

from objects import Individual, NeuronBlock


def _cauchy_noise(scale: float) -> float:
    """Generates a heavy-tailed Cauchy random step (clipped to avoid extreme explosions)."""
    u = random.uniform(-0.49 * math.pi, 0.49 * math.pi)
    step = scale * math.tan(u)
    return max(-3.0 * scale, min(3.0 * scale, step))


def _mutate_block(block: NeuronBlock, gene_mutation_rate: float, sigma: float) -> NeuronBlock:
    """Mutates a neuron block using one of three structural modes:
    - 70% Synaptic Gaussian creep: fine-tunes individual weights and bias with N(0, sigma).
    - 20% Neuron sensitivity scaling: scales the entire neuron's receptive field & bias together,
      preserving its feature direction while adjusting activation strength.
    - 10% Heavy-tailed Cauchy impulse: applies Cauchy jumps to escape local minima.
    """
    mutated = block.copy()
    mode = random.random()

    if mode < 0.70:
        # 1. Fine-grained Gaussian perturbation of individual synapses
        mutated.input_weights = [
            w + random.gauss(0.0, sigma) if random.random() < gene_mutation_rate else w
            for w in mutated.input_weights
        ]
        if random.random() < gene_mutation_rate:
            mutated.bias += random.gauss(0.0, sigma)
    elif mode < 0.90:
        # 2. Structural neuron scaling (amplifies or dampens the neuron without changing its direction)
        scale = max(0.5, min(1.5, random.gauss(1.0, sigma)))
        mutated.input_weights = [w * scale for w in mutated.input_weights]
        mutated.bias = mutated.bias * scale + random.gauss(0.0, sigma * 0.5)
    else:
        # 3. Heavy-tailed Cauchy jump on selected weights to escape local optima
        mutated.input_weights = [
            w + _cauchy_noise(sigma) if random.random() < gene_mutation_rate else w
            for w in mutated.input_weights
        ]
        if random.random() < gene_mutation_rate:
            mutated.bias += _cauchy_noise(sigma)

    return mutated


def mutate_nn(
    individual: Individual,
    mutation_rate: float = 0.2,
    gene_mutation_rate: float = 0.15,
    sigma: float = 0.15,
) -> Individual:
    """Structural multi-regime mutation tailored for layer-block-encoded neural networks."""
    if not individual.layers:
        raise ValueError("Individual layers are not defined")

    mutated = individual.copy()
    changed = False

    for layer in mutated.layers:
        for i, block in enumerate(layer):
            if random.random() < mutation_rate:
                layer[i] = _mutate_block(block, gene_mutation_rate=gene_mutation_rate, sigma=sigma)
                changed = True

    if changed:
        mutated.fitness = None

    return mutated
