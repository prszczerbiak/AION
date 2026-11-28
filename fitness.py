from __future__ import annotations

import numpy as np

from loader.objects import DataSet
from objects import Individual


def unpack_individual_weights(
    individual: Individual,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Unpacks an Individual's layers into a list of (W_l, b_l) matrices:
    - W_l: shape (prev_layer_size, curr_layer_size)
    - b_l: shape (curr_layer_size,)
    """
    if not individual.layers:
        raise ValueError("Individual has no layers to unpack")

    weights: list[tuple[np.ndarray, np.ndarray]] = []
    for layer in individual.layers:
        if not layer:
            raise ValueError("Individual contains an empty layer")
        W = np.array([neuron.input_weights for neuron in layer], dtype=np.float64).T
        b = np.array([neuron.bias for neuron in layer], dtype=np.float64)
        weights.append((W, b))
    return weights


def forward_pass(individual: Individual, X: np.ndarray) -> np.ndarray:
    """Computes forward propagation (ReLU on all hidden layers -> Softmax on output layer)."""
    layers = unpack_individual_weights(individual)

    activations = X
    for W, b in layers[:-1]:
        activations = np.maximum(0.0, activations @ W + b)

    # Output layer logits + numerically stable Softmax
    W_out, b_out = layers[-1]
    logits = activations @ W_out + b_out
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
    return probs


def predict(individual: Individual, X: np.ndarray) -> np.ndarray:
    """Predicts class labels (0..n_outputs-1) for input samples X."""
    probs = forward_pass(individual, X)
    return np.argmax(probs, axis=1)


def evaluate_accuracy(individual: Individual, X: np.ndarray, y: np.ndarray) -> float:
    """Calculates classification accuracy on given data (X, y)."""
    predictions = predict(individual, X)
    return float(np.mean(predictions == y))


def calculate_nn_fitness(individual: Individual, dataset: DataSet) -> float:
    """Fitness function for evolutionary neural network training.
    Evaluates classification accuracy on the training set (higher is better, in [0.0, 1.0]).
    """
    return evaluate_accuracy(individual, dataset.X_train, dataset.y_train)
