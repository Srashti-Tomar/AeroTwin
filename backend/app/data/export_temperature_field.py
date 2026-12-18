
"""Export a 2D analytical temperature slice for frontend visualization."""

import json
from pathlib import Path

import numpy as np


def main():
    alpha = 0.1
    z = 0.5
    t = 0.2
    grid_size = 21

    x_values = np.linspace(0.0, 1.0, grid_size)
    y_values = np.linspace(0.0, 1.0, grid_size)

    temperature = []

    for y in y_values:
        row = []
        for x in x_values:
            value = (
                np.exp(-3 * alpha * np.pi**2 * t)
                * np.sin(np.pi * x)
                * np.sin(np.pi * y)
                * np.sin(np.pi * z)
            )
            row.append(float(value))
        temperature.append(row)

    data = {
        "metadata": {
            "source": "synthetic analytical heat-equation reference",
            "alpha": alpha,
            "z": z,
            "t": t,
            "units": "dimensionless",
            "grid_size": grid_size,
        },
        "x": x_values.tolist(),
        "y": y_values.tolist(),
        "temperature": temperature,
    }

    project_root = Path(__file__).resolve().parents[3]
    output_path = (
        project_root
        / "frontend"
        / "public"
        / "data"
        / "sample-temperature-field.json"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    print(f"Temperature field exported: {output_path}")
    print(f"Grid: {grid_size} x {grid_size}")
    print(f"Minimum temperature: {np.min(temperature):.6f}")
    print(f"Maximum temperature: {np.max(temperature):.6f}")


if __name__ == "__main__":
    main()
