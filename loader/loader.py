from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from loader.objects import DataSet, normalize_hidden_layers


class DataLoader:
    """Loads the digits dataset and configures network architecture
    (n_inputs -> *hidden_layers -> n_outputs).
    """

    def __init__(
        self,
        hidden_layers: Sequence[int] | int | None = None,
        n_inputs: int | None = None,
        n_outputs: int | None = None,
        test_size: float = 0.2,
        random_state: int = 42,
        scale: float = 16.0,
        *,
        n_hidden: int | None = None,
    ):
        if hidden_layers is not None and n_hidden is not None:
            raise ValueError("Specify either hidden_layers or n_hidden, not both")
        if n_hidden is not None:
            self.hidden_layers = normalize_hidden_layers(n_hidden)
        elif hidden_layers is None:
            self.hidden_layers = (16,)
        else:
            self.hidden_layers = normalize_hidden_layers(hidden_layers)

        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.test_size = test_size
        self.random_state = random_state
        self.scale = scale

    def load(self) -> DataSet:
        X, y = load_digits(return_X_y=True)
        X = X / self.scale  # pixels 0-16 -> 0-1

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        n_inputs = self.n_inputs if self.n_inputs is not None else int(X_train.shape[1])
        n_outputs = self.n_outputs if self.n_outputs is not None else int(len(np.unique(y)))

        return DataSet(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            n_inputs=n_inputs,
            hidden_layers=self.hidden_layers,
            n_outputs=n_outputs,
        )
