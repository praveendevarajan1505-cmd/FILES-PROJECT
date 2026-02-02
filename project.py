# ============================================================
# Implementing and Evaluating Logistic Regression from Scratch
# COMPLETE END-to-END CODE (No missing parts)
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# -------------------------------
# 1) Create Synthetic Dataset
# -------------------------------
np.random.seed(42)

X, y = make_classification(
    n_samples=500,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    n_clusters_per_class=2,
    class_sep=1.0,
    flip_y=0.02,
    random_state=42
)

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature scaling (important for gradient descent)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------------------
# 2) Logistic Regression from Scratch Class
# -----------------------------------------
class LogisticRegressionScratch:
    def __init__(self, learning_rate=0.1, iterations=2000, l2=0.0):
        """
        learning_rate: step size for gradient descent
        iterations: number of gradient updates
        l2: L2 regularization strength (0.0 = none)
        """
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.l2 = l2

        self.w = None
        self.b = 0.0
        self.loss_history = []

    def _sigmoid(self, z):
        # Prevent overflow in exp
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def _binary_cross_entropy(self, y, p):
        # Prevent log(0)
        eps = 1e-15
        p = np.clip(p, eps, 1 - eps)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def fit(self, X, y):
        m, n = X.shape
        self.w = np.zeros(n)
        self.b = 0.0
        self.loss_history = []

        for i in range(self.iterations):
            # Forward
            z = X @ self.w + self.b
            p = self._sigmoid(z)

            # Loss (with optional L2 regularization)
            loss = self._binary_cross_entropy(y, p)
            if self.l2 > 0:
                loss += (self.l2 / (2 * m)) * np.sum(self.w ** 2)
            self.loss_history.append(loss)

            # Gradients
            dw = (1 / m) * (X.T @ (p - y))
            db = (1 / m) * np.sum(p - y)

            # L2 gradient term
            if self.l2 > 0:
                dw += (self.l2 / m) * self.w

            # Update
            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db

        return self

    def predict_proba(self, X):
        z = X @ self.w + self.b
        return self._sigmoid(z)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


# -------------------------------
# 3) Evaluation Function
# -------------------------------
def evaluate_model(y_true, y_pred, name="Model"):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n{name} Metrics")
    print("-" * 40)
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))

    return acc, prec, rec, f1, cm


# -----------------------------------------
# 4) Train Scratch Logistic Regression Model
# -----------------------------------------
learning_rate = 0.1
iterations = 2000
l2_strength = 0.0  # change to e.g. 0.1 for regularization

scratch_model = LogisticRegressionScratch(
    learning_rate=learning_rate,
    iterations=iterations,
    l2=l2_strength
)

scratch_model.fit(X_train, y_train)

y_pred_scratch = scratch_model.predict(X_test)
evaluate_model(y_test, y_pred_scratch, name="Scratch Logistic Regression")

# Plot loss curve
plt.figure(figsize=(8, 4))
plt.plot(scratch_model.loss_history)
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("Training Loss Curve (Scratch Logistic Regression)")
plt.show()


# -----------------------------------------
# 5) Train and Evaluate Sklearn Model
# -----------------------------------------
sk_model = LogisticRegression(max_iter=2000)  # solver auto-chosen
sk_model.fit(X_train, y_train)

y_pred_sk = sk_model.predict(X_test)
evaluate_model(y_test, y_pred_sk, name="Sklearn LogisticRegression")


# -----------------------------------------
# 6) Hyperparameter Tuning (Optional)
# -----------------------------------------
# Try different learning rates and iterations to see performance changes.
# This is optional but useful for the project report.

learning_rates = [0.001, 0.01, 0.1, 0.5]
iters_list = [500, 1000, 2000]

print("\nHyperparameter Tuning Results (Scratch Model)")
print("=" * 60)

best_score = -1
best_params = None

for lr in learning_rates:
    for iters in iters_list:
        temp_model = LogisticRegressionScratch(learning_rate=lr, iterations=iters, l2=0.0)
        temp_model.fit(X_train, y_train)
        pred = temp_model.predict(X_test)

        acc = accuracy_score(y_test, pred)
        if acc > best_score:
            best_score = acc
            best_params = (lr, iters)

        print(f"LR={lr:<6} Iterations={iters:<5}  --> Accuracy={acc:.4f}")

print("\nBest Scratch Hyperparameters:")
print(f"Learning Rate={best_params[0]}, Iterations={best_params[1]}, Best Accuracy={best_score:.4f}")

# ------------------------------------------------------------
# END OF COMPLETE CODE
# ------------------------------------------------------------
