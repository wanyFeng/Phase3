"""单隐藏层稀疏自编码器，展示重构损失与 KL 稀疏约束。"""

from __future__ import annotations

import numpy as np

from linear_models import sigmoid


class SparseAutoencoder:
    def __init__(self, input_size: int, hidden_size: int, seed=0):
        rng = np.random.default_rng(seed)
        scale = np.sqrt(6/(input_size+hidden_size))
        self.W1 = rng.uniform(-scale, scale, (input_size, hidden_size))
        self.b1 = np.zeros(hidden_size)
        self.W2 = rng.uniform(-scale, scale, (hidden_size, input_size))
        self.b2 = np.zeros(input_size)

    def loss_and_gradients(self, x, l2=1e-4, beta=1.0, rho=0.05):
        hidden = sigmoid(x @ self.W1 + self.b1)
        output = sigmoid(hidden @ self.W2 + self.b2)
        mean_activation = np.clip(hidden.mean(axis=0), 1e-8, 1-1e-8)
        kl = rho*np.log(rho/mean_activation) + (1-rho)*np.log((1-rho)/(1-mean_activation))
        loss = np.mean(np.sum((output-x)**2, axis=1))/2
        loss += l2*(np.sum(self.W1**2)+np.sum(self.W2**2))/2 + beta*np.sum(kl)

        d_output = (output-x)*output*(1-output)/len(x)
        sparsity_gradient = beta*(-rho/mean_activation + (1-rho)/(1-mean_activation))/len(x)
        d_hidden = (d_output @ self.W2.T + sparsity_gradient)*hidden*(1-hidden)
        gradients = (
            x.T @ d_hidden + l2*self.W1,
            d_hidden.sum(axis=0),
            hidden.T @ d_output + l2*self.W2,
            d_output.sum(axis=0),
        )
        return float(loss), gradients

    def fit(self, x, learning_rate=0.1, epochs=500, **loss_options):
        losses = []
        for _ in range(epochs):
            loss, gradients = self.loss_and_gradients(x, **loss_options)
            losses.append(loss)
            for parameter, gradient in zip((self.W1,self.b1,self.W2,self.b2), gradients):
                parameter -= learning_rate*gradient
        return losses

    def reconstruct(self, x):
        return sigmoid(sigmoid(x @ self.W1 + self.b1) @ self.W2 + self.b2)

