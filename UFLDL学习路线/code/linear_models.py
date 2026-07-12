"""仅使用 NumPy 实现 UFLDL 中的基础监督模型。"""

from __future__ import annotations

import numpy as np


def add_bias_column(x: np.ndarray) -> np.ndarray:
    """在特征矩阵最左侧增加常数 1，统一表示偏置。"""
    return np.column_stack((np.ones(len(x)), x))


def sigmoid(z: np.ndarray) -> np.ndarray:
    """数值稳定的 sigmoid。"""
    out = np.empty_like(z, dtype=float)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def softmax(logits: np.ndarray) -> np.ndarray:
    """沿最后一维计算数值稳定的 softmax。"""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)


class LinearRegressionGD:
    def __init__(self, learning_rate: float = 0.05, epochs: int = 1000, l2: float = 0.0):
        self.learning_rate, self.epochs, self.l2 = learning_rate, epochs, l2
        self.weights: np.ndarray | None = None
        self.losses: list[float] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LinearRegressionGD":
        xb = add_bias_column(np.asarray(x, dtype=float))
        y = np.asarray(y, dtype=float)
        self.weights = np.zeros(xb.shape[1])
        n = len(xb)
        for _ in range(self.epochs):
            error = xb @ self.weights - y
            penalty = self.l2 * np.sum(self.weights[1:] ** 2) / 2
            self.losses.append(float(np.mean(error**2) / 2 + penalty))
            gradient = xb.T @ error / n
            gradient[1:] += self.l2 * self.weights[1:]
            self.weights -= self.learning_rate * gradient
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("请先调用 fit")
        return add_bias_column(np.asarray(x, dtype=float)) @ self.weights


class LogisticRegressionGD:
    def __init__(self, learning_rate: float = 0.1, epochs: int = 1000, l2: float = 0.0):
        self.learning_rate, self.epochs, self.l2 = learning_rate, epochs, l2
        self.weights: np.ndarray | None = None
        self.losses: list[float] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LogisticRegressionGD":
        xb = add_bias_column(np.asarray(x, dtype=float))
        y = np.asarray(y, dtype=float)
        self.weights = np.zeros(xb.shape[1])
        n = len(xb)
        for _ in range(self.epochs):
            probabilities = sigmoid(xb @ self.weights)
            eps = 1e-12
            data_loss = -np.mean(y * np.log(probabilities + eps) + (1-y) * np.log(1-probabilities + eps))
            self.losses.append(float(data_loss + self.l2 * np.sum(self.weights[1:] ** 2) / 2))
            gradient = xb.T @ (probabilities - y) / n
            gradient[1:] += self.l2 * self.weights[1:]
            self.weights -= self.learning_rate * gradient
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("请先调用 fit")
        return sigmoid(add_bias_column(np.asarray(x, dtype=float)) @ self.weights)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.predict_proba(x) >= 0.5).astype(int)


class SoftmaxRegressionGD:
    def __init__(self, learning_rate: float = 0.1, epochs: int = 1000, l2: float = 0.0):
        self.learning_rate, self.epochs, self.l2 = learning_rate, epochs, l2
        self.weights: np.ndarray | None = None
        self.losses: list[float] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> "SoftmaxRegressionGD":
        xb = add_bias_column(np.asarray(x, dtype=float))
        y = np.asarray(y, dtype=int)
        classes = int(y.max()) + 1
        self.weights = np.zeros((xb.shape[1], classes))
        one_hot = np.eye(classes)[y]
        for _ in range(self.epochs):
            probabilities = softmax(xb @ self.weights)
            data_loss = -np.mean(np.log(probabilities[np.arange(len(y)), y] + 1e-12))
            self.losses.append(float(data_loss + self.l2 * np.sum(self.weights[1:] ** 2) / 2))
            gradient = xb.T @ (probabilities - one_hot) / len(xb)
            gradient[1:] += self.l2 * self.weights[1:]
            self.weights -= self.learning_rate * gradient
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("请先调用 fit")
        return softmax(add_bias_column(np.asarray(x, dtype=float)) @ self.weights)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=1)

