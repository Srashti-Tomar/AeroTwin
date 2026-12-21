"""Physics utilities for the 3D transient heat equation."""

import torch


def heat_equation_derivatives(
    model: torch.nn.Module,
    inputs: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Calculate T_t and second spatial derivatives.

    Input columns must be ordered as x, y, z, t.
    """
    if inputs.ndim != 2 or inputs.shape[1] != 4:
        raise ValueError(
            "Expected a 2D input tensor with exactly 4 columns "
            "ordered as x, y, z, t."
        )

    if not inputs.is_floating_point():
        raise TypeError("Physics inputs must use a floating-point dtype.")

    coordinates = inputs.detach().clone().requires_grad_(True)
    temperature = model(coordinates)

    if temperature.shape != (coordinates.shape[0], 1):
        raise ValueError("Model must return one temperature per input row.")

    first_derivatives = torch.autograd.grad(
        outputs=temperature,
        inputs=coordinates,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True,
    )[0]

    derivatives = {"T_t": first_derivatives[:, 3:4]}

    for axis, name in enumerate(("T_xx", "T_yy", "T_zz")):
        first_derivative = first_derivatives[:, axis : axis + 1]

        second_derivative = torch.autograd.grad(
            outputs=first_derivative,
            inputs=coordinates,
            grad_outputs=torch.ones_like(first_derivative),
            create_graph=True,
        )[0][:, axis : axis + 1]

        derivatives[name] = second_derivative

    return derivatives


def heat_equation_residual(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    alpha: float = 0.1,
) -> torch.Tensor:
    """Calculate the residual of T_t = alpha * (T_xx + T_yy + T_zz)."""
    derivatives = heat_equation_derivatives(model, inputs)

    laplacian = (
        derivatives["T_xx"]
        + derivatives["T_yy"]
        + derivatives["T_zz"]
    )

    return derivatives["T_t"] - alpha * laplacian


def heat_equation_physics_loss(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    alpha: float = 0.1,
) -> torch.Tensor:
    """Return mean squared heat-equation residual."""
    residual = heat_equation_residual(model, inputs, alpha)
    return torch.mean(residual.square())