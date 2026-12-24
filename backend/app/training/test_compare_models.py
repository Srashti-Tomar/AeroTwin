"""Focused tests for the independent model comparison helpers."""

import math

import pytest
import torch

from app.training.compare_models import analytical_temperature, calculate_metrics


def test_analytical_temperature_matches_heat_equation_solution() -> None:
    inputs = torch.tensor(
        [[0.25, 0.5, 0.75, 0.2]],
        dtype=torch.float64,
    )
    x, y, z, t = inputs[0]
    expected = (
        math.exp(-3 * 0.1 * math.pi**2 * t.item())
        * math.sin(math.pi * x.item())
        * math.sin(math.pi * y.item())
        * math.sin(math.pi * z.item())
    )

    result = analytical_temperature(inputs)

    assert result.shape == (1, 1)
    assert result.item() == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_calculate_metrics_returns_mse_mae_and_rmse() -> None:
    predictions = torch.tensor([[1.0], [3.0]])
    targets = torch.tensor([[2.0], [1.0]])

    metrics = calculate_metrics(predictions, targets)

    assert metrics["mse"] == pytest.approx(2.5)
    assert metrics["mae"] == pytest.approx(1.5)
    assert metrics["rmse"] == pytest.approx(math.sqrt(2.5))

