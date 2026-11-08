from __future__ import annotations

import numpy as np

from loader.objects import DataSet
from objects import Individual


def unpack_individual_weights(
    individual: Individual,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpacks an Individual's neuron blocks and output biases into network matrices:
    - W1: shape (n_inputs, n_hidden)
    - b1: shape (n_hidden,)
    - W2: shape (n_hidden, n_outputs)
    - b2: shape (n_outputs,)
    """
    if not individual.blocks:
        raise ValueError("Individual has no neuron blocks to unpack")

    W1 = np.array([block.input_weights for block in individual.blocks], dtype=np.float64).T
    b1 = np.array([block.bias for block in individual.blocks], dtype=np.float64)
    W2 = np.array([block.output_weights for block in individual.blocks], dtype=np.float64)
    b2 = np.array(individual.output_biases, dtype=np.float64)
    return W1, b1, W2, b2


def forward_pass(individual: Individual, X: np.ndarray) -> np.ndarray:
    """Computes forward propagation (ReLU hidden layer -> Softmax output layer)."""
    W1, b1, W2, b2 = unpack_individual_weights(individual)

    # Hidden layer with ReLU activation
    hidden = np.maximum(0.0, X @ W1 + b1)

    # Output layer logits + numerically stable Softmax
    logits = hidden @ W2 + b2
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
