from __future__ import annotations

import math
import random
from typing import Sequence

import numpy as np

from loader.objects import DataSet, normalize_hidden_layers
from objects import Individual, NeuronBlock, Population


def create_random_individual(
    layer_sizes: Sequence[int],
    low: float = -1.0,
    high: float = 1.0,
) -> Individual:
    """Builds a single individual grouped into layers of neuron blocks:
    for each consecutive pair (prev_size, curr_size) in layer_sizes, creates curr_size
    NeuronBlocks, each with [prev_size input_weights | 1 bias].
    """
    sizes = list(layer_sizes)
    if len(sizes) < 2:
        raise ValueError("layer_sizes must contain at least input and output sizes")
    if any(size <= 0 for size in sizes):
        raise ValueError("All layer sizes must be positive integers")

    layers: list[list[NeuronBlock]] = []
    for prev_size, curr_size in zip(sizes[:-1], sizes[1:]):
        layer = [
            NeuronBlock(
                input_weights=[random.uniform(low, high) for _ in range(prev_size)],
                bias=random.uniform(low, high),
            )
            for _ in range(curr_size)
        ]
        layers.append(layer)

    return Individual(layers=layers)


def initialization_nn(
    size: int,
    dataset: DataSet,
    n_inputs: int | None = None,
    hidden_layers: Sequence[int] | int | None = None,
    n_outputs: int | None = None,
    low: float = -1.0,
    high: float = 1.0,
) -> Population:
    """Initializes a population of individuals for a network of shape
    n_inputs -> *hidden_layers -> n_outputs.
    """
    inputs = n_inputs if n_inputs is not None else dataset.n_inputs
    hidden = (
        normalize_hidden_layers(hidden_layers)
        if hidden_layers is not None
        else dataset.hidden_layers
    )
    outputs = n_outputs if n_outputs is not None else dataset.n_outputs

    layer_sizes = [inputs, *hidden, outputs]
    individuals = [
        create_random_individual(layer_sizes=layer_sizes, low=low, high=high)
        for _ in range(size)
    ]
    return Population(individuals=individuals)


def create_backprop_individual(
    layer_sizes: Sequence[int],
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 3,
    lr: float = 0.01,
    batch_size: int = 64,
    optimizer: str = "adam",
    seed: int | None = None,
) -> Individual:
    """Creates a single randomly initialized MLP and trains it for `epochs`
    epochs of mini-batch backpropagation (ReLU hidden layers, CrossEntropyLoss).

    Uses only the provided training matrices `(X_train, y_train)`.
    """
    sizes = list(layer_sizes)
    if len(sizes) < 2:
        raise ValueError("layer_sizes must contain at least input and output sizes")
    if any(isinstance(s, bool) or not isinstance(s, int) or s <= 0 for s in sizes):
        raise ValueError("All layer sizes must be positive integers")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 0:
        raise ValueError("epochs must be a non-negative integer")
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    opt_name = optimizer.strip().lower() if isinstance(optimizer, str) else ""
    if opt_name not in {"adam", "sgd"}:
        raise ValueError("optimizer must be 'adam' or 'sgd'")

    X = np.asarray(X_train, dtype=np.float32)
    y = np.asarray(y_train, dtype=np.int64)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != sizes[0] or not np.isfinite(X).all():
        raise ValueError("X_train must be a nonempty finite matrix matching the network inputs")
    if y.shape != (len(X),) or np.any(y < 0) or np.any(y >= sizes[-1]):
        raise ValueError("y_train must contain one valid integer class index per sample")

    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "Backpropagation initialization requires PyTorch: pip install torch"
        ) from exc

    effective_seed = seed if seed is not None else random.randrange(0, 2**31)
    rng = np.random.default_rng(effective_seed)
    gen = torch.Generator().manual_seed(int(effective_seed))

    linear_layers: list[torch.nn.Linear] = []
    for in_features, out_features in zip(sizes[:-1], sizes[1:]):
        linear = torch.nn.Linear(in_features, out_features)
        torch.nn.init.kaiming_uniform_(linear.weight, a=math.sqrt(5), generator=gen)
        bound = 1.0 / math.sqrt(in_features)
        torch.nn.init.uniform_(linear.bias, -bound, bound, generator=gen)
        linear_layers.append(linear)

    model = torch.nn.Sequential()
    for idx, linear in enumerate(linear_layers):
        model.add_module(f"linear_{idx}", linear)
        if idx < len(linear_layers) - 1:
            model.add_module(f"relu_{idx}", torch.nn.ReLU())

    if epochs > 0:
        if opt_name == "adam":
            opt = torch.optim.Adam(model.parameters(), lr=float(lr))
        else:
            opt = torch.optim.SGD(model.parameters(), lr=float(lr))
        criterion = torch.nn.CrossEntropyLoss()
        n_samples = len(X)

        for _ in range(epochs):
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                batch_idx = perm[start : start + batch_size]
                xb = torch.from_numpy(X[batch_idx])
                yb = torch.from_numpy(y[batch_idx])
                opt.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                if not torch.isfinite(loss).item():
                    raise ValueError("Non-finite loss during backpropagation initialization")
                loss.backward()
                opt.step()

    layers: list[list[NeuronBlock]] = []
    for linear in linear_layers:
        W = linear.weight.detach().numpy().astype(np.float64)  # shape (out_features, in_features)
        b = linear.bias.detach().numpy().astype(np.float64)    # shape (out_features,)
        layers.append(
            [
                NeuronBlock(input_weights=W[j].tolist(), bias=float(b[j]))
                for j in range(W.shape[0])
            ]
        )

    return Individual(layers=layers)


def initialization_nn_backprop(
    size: int,
    dataset: DataSet,
    epochs: int = 3,
    lr: float = 0.01,
    batch_size: int = 64,
    optimizer: str = "adam",
    n_inputs: int | None = None,
    hidden_layers: Sequence[int] | int | None = None,
    n_outputs: int | None = None,
    seed: int | None = None,
) -> Population:
    """Initializes a diverse population by training each randomly initialized
    individual with a few epochs of backpropagation on `(dataset.X_train, dataset.y_train)`.

    Records total backpropagation epochs (`size * epochs`) in `Population.backprop_epochs`
    for transparent operational budget accounting.
    """
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError("size must be a non-negative integer")

    inputs = n_inputs if n_inputs is not None else dataset.n_inputs
    hidden = (
        normalize_hidden_layers(hidden_layers)
        if hidden_layers is not None
        else dataset.hidden_layers
    )
    outputs = n_outputs if n_outputs is not None else dataset.n_outputs
    layer_sizes = [inputs, *hidden, outputs]

    base_seed = seed if seed is not None else random.randrange(0, 2**31)
    seed_rng = np.random.default_rng(base_seed)
    individual_seeds = seed_rng.integers(0, 2**31 - 1, size=size).tolist()

    individuals = [
        create_backprop_individual(
            layer_sizes=layer_sizes,
            X_train=dataset.X_train,
            y_train=dataset.y_train,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            optimizer=optimizer,
            seed=int(ind_seed),
        )
        for ind_seed in individual_seeds
    ]
    return Population(individuals=individuals, backprop_epochs=size * epochs)
