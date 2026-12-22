"""Export a 3D temperature volume using the trained TemperatureMLP."""

import json
from pathlib import Path

import numpy as np
import torch

from app.models import TemperatureMLP


GRID_SIZE = 21
TIME_VALUE = 0.2


def main():
    project_root = Path(__file__).resolve().parents[3]

    checkpoint_path = (
        project_root / "backend/artifacts/baseline/best_model.pt"
    )
    output_path = (
        project_root
        / "frontend/public/data/model-temperature-volume.json"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model = TemperatureMLP()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    x = np.linspace(0.0, 1.0, GRID_SIZE, dtype=np.float32)
    y = np.linspace(0.0, 1.0, GRID_SIZE, dtype=np.float32)
    z = np.linspace(0.0, 1.0, GRID_SIZE, dtype=np.float32)

    z_grid, y_grid, x_grid = np.meshgrid(
        z, y, x, indexing="ij"
    )

    inputs = np.column_stack(
        [
            x_grid.ravel(),
            y_grid.ravel(),
            z_grid.ravel(),
            np.full(x_grid.size, TIME_VALUE, dtype=np.float32),
        ]
    )

    predictions = []

    with torch.inference_mode():
        for start in range(0, len(inputs), 4096):
            batch = torch.from_numpy(inputs[start : start + 4096])
            output = model(batch)
            predictions.extend(output.squeeze(-1).tolist())

    temperature = np.asarray(
        predictions, dtype=np.float32
    ).reshape(GRID_SIZE, GRID_SIZE, GRID_SIZE)

    result = {
        "metadata": {
            "source": "trained TemperatureMLP baseline prediction",
            "model": "TemperatureMLP",
            "benchmark": "synthetic analytical heat-equation dataset",
            "best_epoch": int(checkpoint["epoch"]),
            "validation_mse": float(checkpoint["validation_loss"]),
            "time": TIME_VALUE,
            "units": "dimensionless",
            "grid_size": GRID_SIZE,
            "coordinate_domain": "normalized [0, 1] cube",
            "array_order": "temperature[z_index][y_index][x_index]",
        },
        "x": x.tolist(),
        "y": y.tolist(),
        "z": z.tolist(),
        "temperature": temperature.tolist(),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result),
        encoding="utf-8",
    )

    print("3D model temperature volume exported successfully.")
    print(f"Output: {output_path}")
    print(f"Grid: {GRID_SIZE} x {GRID_SIZE} x {GRID_SIZE}")
    print(f"Time: {TIME_VALUE}")
    print(f"Minimum temperature: {temperature.min():.6f}")
    print(f"Maximum temperature: {temperature.max():.6f}")
    print(f"Predicted values: {temperature.size}")


if __name__ == "__main__":

    main()
