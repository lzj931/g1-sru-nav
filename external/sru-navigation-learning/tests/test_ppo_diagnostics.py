"""Regression tests for PPO rollout diagnostics."""

from types import SimpleNamespace

import pytest
import torch

from rsl_rl.algorithms.ppo import PPO


def test_rollout_statistics_report_population_moments():
    algorithm = PPO.__new__(PPO)
    algorithm.storage = SimpleNamespace(
        returns=torch.tensor([[[1.0]], [[3.0]]]),
        values=torch.tensor([[[2.0]], [[4.0]]]),
        advantages=torch.tensor([[[-1.0]], [[1.0]]]),
    )

    statistics = algorithm._rollout_statistics()

    assert statistics == pytest.approx(
        {
            "rollout_return_mean": 2.0,
            "rollout_return_std": 1.0,
            "rollout_value_mean": 3.0,
            "rollout_value_std": 1.0,
            "rollout_advantage_mean": 0.0,
            "rollout_advantage_std": 1.0,
        }
    )
