import time

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

# Dowolna liczba warstw ukrytych, np.: (16,), (32, 16), (64, 32, 16) lub ()
HIDDEN_LAYERS = (16,)

X, y = load_digits(return_X_y=True)
X = X / 16.0  # pixels 0-16 -> 0-1
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Network n_inputs -> *HIDDEN_LAYERS -> n_outputs (ReLU hidden layers, softmax output, Adam)
model = MLPClassifier(
    hidden_layer_sizes=HIDDEN_LAYERS,
    activation="relu",
    solver="adam",
    learning_rate_init=0.01,
    batch_size=64,
    max_iter=300,
    random_state=42,
)

start = time.time()
model.fit(X_train, y_train)

arch = " -> ".join(str(s) for s in [X_train.shape[1], *HIDDEN_LAYERS, len(model.classes_)])
print(f"Network:        {arch}")
print(f"Time:           {time.time() - start:.1f} s")
print(f"Train accuracy: {model.score(X_train, y_train):.4f}")
print(f"Test accuracy:  {model.score(X_test, y_test):.4f}")
print(f"Parameters:     {sum(w.size for w in model.coefs_ + model.intercepts_)}")
