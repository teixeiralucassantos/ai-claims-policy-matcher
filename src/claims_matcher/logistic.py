"""Regressao logistica binaria via gradiente descendente, do zero.

Usada pelo FraudScorer para combinar features numericas (razao do valor do
sinistro sobre o limite de cobertura, tempo de vigencia decorrido,
velocidade de sinistros, similaridade textual) num unico score de risco
calibrado em [0, 1], em vez de uma soma arbitraria de pesos manuais.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


def _sigmoid(z: float) -> float:
    # Evita overflow em exp() para z muito negativo.
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    expz = math.exp(z)
    return expz / (1.0 + expz)


@dataclass
class LogisticRegression:
    """Classificador binario com regularizacao L2 e padronizacao interna
    das features (media 0, desvio-padrao 1) para que o gradiente desca em
    escala comparavel em todas as dimensoes.
    """

    learning_rate: float = 0.5
    n_iterations: int = 2000
    l2: float = 0.01

    weights: list[float] = field(default_factory=list, init=False)
    bias: float = field(default=0.0, init=False)
    _mean: list[float] = field(default_factory=list, init=False)
    _std: list[float] = field(default_factory=list, init=False)
    fitted_: bool = field(default=False, init=False)

    def _standardize_fit(self, X: list[list[float]]) -> list[list[float]]:
        n_features = len(X[0])
        n = len(X)
        self._mean = [sum(row[j] for row in X) / n for j in range(n_features)]
        self._std = []
        for j in range(n_features):
            variance = sum((row[j] - self._mean[j]) ** 2 for row in X) / n
            self._std.append(math.sqrt(variance) if variance > 1e-12 else 1.0)
        return [
            [(row[j] - self._mean[j]) / self._std[j] for j in range(n_features)]
            for row in X
        ]

    def _standardize(self, X: list[list[float]]) -> list[list[float]]:
        return [
            [(row[j] - self._mean[j]) / self._std[j] for j in range(len(row))]
            for row in X
        ]

    def fit(self, X: list[list[float]], y: list[int]) -> "LogisticRegression":
        if not X or len(X) != len(y):
            raise ValueError("X e y precisam ter o mesmo tamanho e ser nao-vazios")
        n_samples = len(X)
        n_features = len(X[0])

        X_scaled = self._standardize_fit(X)
        self.weights = [0.0] * n_features
        self.bias = 0.0

        for _ in range(self.n_iterations):
            grad_w = [0.0] * n_features
            grad_b = 0.0
            for row, label in zip(X_scaled, y):
                z = self.bias + sum(w * x for w, x in zip(self.weights, row))
                pred = _sigmoid(z)
                error = pred - label
                for j in range(n_features):
                    grad_w[j] += error * row[j]
                grad_b += error

            for j in range(n_features):
                grad_w[j] = grad_w[j] / n_samples + self.l2 * self.weights[j]
                self.weights[j] -= self.learning_rate * grad_w[j]
            self.bias -= self.learning_rate * (grad_b / n_samples)

        self.fitted_ = True
        return self

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        if not self.fitted_:
            raise RuntimeError("chame fit() antes de predict_proba()")
        X_scaled = self._standardize(X)
        return [
            _sigmoid(self.bias + sum(w * x for w, x in zip(self.weights, row)))
            for row in X_scaled
        ]

    def predict(self, X: list[list[float]], threshold: float = 0.5) -> list[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]
