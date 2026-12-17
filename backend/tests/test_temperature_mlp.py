"""Focused tests for the TemperatureMLP architecture and input validation."""

import pytest
import torch

from app.models import TemperatureMLP


def test_model_can_be_instantiated() -> None:
    model = TemperatureMLP()

    assert isinstance(model, torch.nn.Module)


def test_batch_forward_returns_one_temperature_per_sample() -> None:
    model = TemperatureMLP()
    inputs = torch.rand(8, 4)

    outputs = model(inputs)

    assert outputs.shape == (8, 1)


def test_single_sample_forward_returns_one_temperature() -> None:
    model = TemperatureMLP()
    inputs = torch.rand(1, 4)

    outputs = model(inputs)

    assert outputs.shape == (1, 1)


def test_output_values_are_finite() -> None:
    model = TemperatureMLP()
    outputs = model(torch.rand(8, 4))

    assert torch.isfinite(outputs).all()


@pytest.mark.parametrize("inputs", [torch.rand(8, 3), torch.rand(4)])
def test_invalid_input_shapes_raise_value_error(inputs: torch.Tensor) -> None:
    model = TemperatureMLP()

    with pytest.raises(ValueError, match="2D tensor with exactly 4 columns"):
        model(inputs)


def test_forward_pass_runs_on_cpu() -> None:
    model = TemperatureMLP().cpu()
    inputs = torch.rand(2, 4, device="cpu")

    outputs = model(inputs)

    assert outputs.device.type == "cpu"
    assert outputs.shape == (2, 1)
