"""Tests for the 3D heat-equation physics utilities."""

import math

import pytest
import torch
from torch import nn

from app.models import (
    heat_equation_derivatives,
    heat_equation_physics_loss,
    heat_equation_residual,
)


ALPHA = 0.1


class AnalyticalHeatModel(nn.Module):
    """Exact solution of the normalized 3D heat equation."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x, y, z, t = inputs.split(1, dim=1)

        decay = torch.exp(-3 * ALPHA * math.pi**2 * t)

        return (
            decay
            * torch.sin(math.pi * x)
            * torch.sin(math.pi * y)
            * torch.sin(math.pi * z)
        )


def test_analytical_derivatives_match_exact_solution() -> None:
    model = AnalyticalHeatModel()
    inputs = torch.rand(16, 4, dtype=torch.float64)

    derivatives = heat_equation_derivatives(model, inputs)

    x, y, z, t = inputs.split(1, dim=1)
    temperature = (
        torch.exp(-3 * ALPHA * math.pi**2 * t)
        * torch.sin(math.pi * x)
        * torch.sin(math.pi * y)
        * torch.sin(math.pi * z)
    )

    expected = {
        "T_t": -3 * ALPHA * math.pi**2 * temperature,
        "T_xx": -(math.pi**2) * temperature,
        "T_yy": -(math.pi**2) * temperature,
        "T_zz": -(math.pi**2) * temperature,
    }

    for name, expected_value in expected.items():
        assert torch.allclose(
            derivatives[name],
            expected_value,
            atol=1e-10,
            rtol=1e-10,
        )


def test_analytical_solution_has_near_zero_heat_residual() -> None:
    model = AnalyticalHeatModel()
    inputs = torch.rand(16, 4, dtype=torch.float64)

    residual = heat_equation_residual(model, inputs)

    assert residual.shape == (16, 1)
    assert torch.max(torch.abs(residual)).item() < 1e-10


def test_physics_loss_is_near_zero_for_analytical_solution() -> None:
    model = AnalyticalHeatModel()
    inputs = torch.rand(16, 4, dtype=torch.float64)

    loss = heat_equation_physics_loss(model, inputs)

    assert loss.item() < 1e-20


def test_residual_is_finite_for_temperature_mlp() -> None:
    from app.models import TemperatureMLP

    model = TemperatureMLP()
    inputs = torch.rand(8, 4)

    residual = heat_equation_residual(model, inputs)

    assert residual.shape == (8, 1)
    assert torch.isfinite(residual).all()


def test_physics_loss_supports_model_parameter_gradients() -> None:
    from app.models import TemperatureMLP

    model = TemperatureMLP()
    inputs = torch.rand(8, 4)

    loss = heat_equation_physics_loss(model, inputs)
    loss.backward()

    assert model.network[0].weight.grad is not None
    assert torch.isfinite(model.network[0].weight.grad).all()


def test_invalid_input_shape_raises_value_error() -> None:
    model = AnalyticalHeatModel()
    inputs = torch.rand(8, 3)

    with pytest.raises(ValueError, match="exactly 4 columns"):
        heat_equation_residual(model, inputs)


def test_integer_inputs_raise_type_error() -> None:
    model = AnalyticalHeatModel()
    inputs = torch.ones(8, 4, dtype=torch.int64)

    with pytest.raises(TypeError, match="floating-point"):
        heat_equation_residual(model, inputs)