"""Regression tests for PPO adaptive learning-rate bounds."""

import pytest
import torch

from rsl_rl.algorithms.ppo import PPO


def _adaptive_ppo(learning_rate: float, max_learning_rate: float) -> PPO:
    algorithm = PPO.__new__(PPO)
    algorithm.learning_rate = learning_rate
    algorithm.min_learning_rate = 1.0e-5
    algorithm.max_learning_rate = max_learning_rate
    algorithm.desired_kl = 0.01
    algorithm.optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))], lr=learning_rate)
    return algorithm


def test_adaptive_learning_rate_respects_configured_ceiling():
    algorithm = _adaptive_ppo(learning_rate=1.0e-4, max_learning_rate=1.0e-3)

    for _ in range(20):
        algorithm._adapt_learning_rate(torch.tensor(1.0e-4))

    assert algorithm.learning_rate == pytest.approx(1.0e-3)


def test_adaptive_learning_rate_decreases_on_large_kl():
    algorithm = _adaptive_ppo(learning_rate=1.0e-3, max_learning_rate=1.0e-3)

    algorithm._adapt_learning_rate(torch.tensor(0.03))

    assert algorithm.learning_rate == pytest.approx(1.0e-3 / 1.5)


def test_adaptive_learning_rate_ignores_zero_kl():
    algorithm = _adaptive_ppo(learning_rate=1.0e-4, max_learning_rate=1.0e-3)

    algorithm._adapt_learning_rate(torch.tensor(0.0))

    assert algorithm.learning_rate == pytest.approx(1.0e-4)
