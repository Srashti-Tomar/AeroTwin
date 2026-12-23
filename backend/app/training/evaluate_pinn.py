
"""Evaluate a saved AeroTwin PINN on data and physics constraints."""

import json
from pathlib import Path

import torch

from app.models import (
    TemperatureMLP,
    heat_equation_physics_loss,
)

APP_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = APP_DIR / "data"
ARTIFACT_DIR = APP_DIR.parent / "artifacts" / "pinn"
CHECKPOINT_PATH = ARTIFACT_DIR / "best_pinn_model.pt"

SEED = 2026
POINT_COUNT = 2000


def load_tensor(path):
    import pandas as pd

    return torch.from_numpy(
        pd.read_csv(path).to_numpy(dtype="float32")
    )


def mse(predictions, targets):
    return torch.mean((predictions - targets) ** 2).item()


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model = TemperatureMLP()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    alpha = checkpoint["alpha"]

    # 1. Test-set prediction accuracy.
    test = load_tensor(DATA_DIR / "splits" / "test.csv")
    test_x, test_y = test[:, :4], test[:, 4:5]

    with torch.no_grad():
        predictions = model(test_x)
        errors = predictions - test_y

        test_mse = torch.mean(errors.square()).item()
        test_mae = torch.mean(errors.abs()).item()
        test_rmse = test_mse ** 0.5

    # 2. Fresh interior points for PDE residual.
    interior = torch.rand(POINT_COUNT, 4)

    pde_mse = heat_equation_physics_loss(
        model, interior, alpha
    ).item()

    # 3. Initial condition at t=0.
    xyz = torch.rand(POINT_COUNT, 3)
    initial_points = torch.cat(
        [xyz, torch.zeros(POINT_COUNT, 1)], dim=1
    )

    initial_targets = (
        torch.sin(torch.pi * xyz[:, 0:1])
        * torch.sin(torch.pi * xyz[:, 1:2])
        * torch.sin(torch.pi * xyz[:, 2:3])
    )

    with torch.no_grad():
        initial_predictions = model(initial_points)

    initial_mse = mse(initial_predictions, initial_targets)

    # 4. Boundary condition on all six faces.
    boundary_points = []

    for axis in range(3):
        for face in (0.0, 1.0):
            points = torch.rand(POINT_COUNT // 6, 4)
            points[:, axis] = face
            boundary_points.append(points)

    boundary = torch.cat(boundary_points, dim=0)

    with torch.no_grad():
        boundary_predictions = model(boundary)

    boundary_mse = mse(
        boundary_predictions,
        torch.zeros_like(boundary_predictions),
    )

    results = {
        "model": "TemperatureMLP PINN",
        "checkpoint_epoch": checkpoint["epoch"],
        "dataset": "synthetic analytical heat-equation benchmark",
        "evaluation_points": POINT_COUNT,
        "alpha": alpha,
        "test_metrics": {
            "mse": test_mse,
            "mae": test_mae,
            "rmse": test_rmse,
        },
        "physics_metrics": {
            "pde_residual_mse": pde_mse,
            "initial_condition_mse": initial_mse,
            "boundary_condition_mse": boundary_mse,
        },
    }

    output_path = ARTIFACT_DIR / "physics_evaluation.json"
    output_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\nPINN evaluation complete")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Test MSE: {test_mse:.8f}")
    print(f"Test MAE: {test_mae:.8f}")
    print(f"Test RMSE: {test_rmse:.8f}")
    print(f"PDE residual MSE: {pde_mse:.8f}")
    print(f"Initial condition MSE: {initial_mse:.8f}")
    print(f"Boundary condition MSE: {boundary_mse:.8f}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
