"""两层神经网络：前向传播、反向传播和有限差分梯度检查。"""

from __future__ import annotations

import numpy as np

from linear_models import softmax


class TwoLayerNet:
    def __init__(self, input_size: int, hidden_size: int, output_size: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0, np.sqrt(2/input_size), (input_size, hidden_size)),
            "b1": np.zeros(hidden_size),
            "W2": rng.normal(0, np.sqrt(2/hidden_size), (hidden_size, output_size)),
            "b2": np.zeros(output_size),
        }

    def loss_and_gradients(self, x: np.ndarray, y: np.ndarray, l2: float = 0.0):
        w1, b1, w2, b2 = (self.params[k] for k in ("W1", "b1", "W2", "b2"))
        z1 = x @ w1 + b1
        a1 = np.maximum(z1, 0.0)
        probabilities = softmax(a1 @ w2 + b2)
        loss = -np.mean(np.log(probabilities[np.arange(len(y)), y] + 1e-12))
        loss += l2 * (np.sum(w1**2) + np.sum(w2**2)) / 2

        dz2 = probabilities.copy()
        dz2[np.arange(len(y)), y] -= 1
        dz2 /= len(y)
        gradients = {
            "W2": a1.T @ dz2 + l2*w2,
            "b2": dz2.sum(axis=0),
        }
        da1 = dz2 @ w2.T
        dz1 = da1 * (z1 > 0)
        gradients["W1"] = x.T @ dz1 + l2*w1
        gradients["b1"] = dz1.sum(axis=0)
        return float(loss), gradients

    def train(self, x: np.ndarray, y: np.ndarray, learning_rate=0.1, epochs=500, l2=0.0):
        losses = []
        for _ in range(epochs):
            loss, gradients = self.loss_and_gradients(x, y, l2)
            losses.append(loss)
            for name in self.params:
                self.params[name] -= learning_rate * gradients[name]
        return losses

    def predict(self, x: np.ndarray) -> np.ndarray:
        hidden = np.maximum(x @ self.params["W1"] + self.params["b1"], 0.0)
        return np.argmax(hidden @ self.params["W2"] + self.params["b2"], axis=1)


def gradient_check(net: TwoLayerNet, x: np.ndarray, y: np.ndarray, epsilon=1e-5) -> float:
    """逐元素检查小网络，返回解析梯度和数值梯度的最大相对误差。"""
    _, analytical = net.loss_and_gradients(x, y)
    maximum_error = 0.0
    for name, parameter in net.params.items():
        numerical = np.zeros_like(parameter)
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + epsilon
            plus, _ = net.loss_and_gradients(x, y)
            parameter[index] = original - epsilon
            minus, _ = net.loss_and_gradients(x, y)
            parameter[index] = original
            numerical[index] = (plus - minus) / (2*epsilon)
        denominator = np.maximum(1e-8, np.abs(numerical) + np.abs(analytical[name]))
        maximum_error = max(maximum_error, float(np.max(np.abs(numerical-analytical[name])/denominator)))
    return maximum_error

