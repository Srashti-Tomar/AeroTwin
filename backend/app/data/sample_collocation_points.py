
"""Generate reproducible interior, initial, and boundary samples."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
INTERIOR_COUNT = 1000
INITIAL_COUNT = 500
BOUNDARY_COUNT = 1000


def generate_samples(
    seed=SEED,
    interior_count=INTERIOR_COUNT,
    initial_count=INITIAL_COUNT,
    boundary_count=BOUNDARY_COUNT,
):
    if min(interior_count, initial_count, boundary_count) <= 0:
        raise ValueError("All sample counts must be positive.")

    rng = np.random.default_rng(seed)

    interior = rng.uniform(0.0, 1.0, (interior_count, 4))

    initial = rng.uniform(0.0, 1.0, (initial_count, 4))
    initial[:, 3] = 0.0

    boundary = rng.uniform(0.0, 1.0, (boundary_count, 4))

    # Distribute boundary samples across all six cube faces.
    faces = np.arange(boundary_count) % 6
    rng.shuffle(faces)

    for i, face in enumerate(faces):
        axis = face // 2
        boundary[i, axis] = float(face % 2)

    columns = ["x", "y", "z", "t"]

    return {
        "interior": pd.DataFrame(interior, columns=columns),
        "initial": pd.DataFrame(initial, columns=columns),
        "boundary": pd.DataFrame(boundary, columns=columns),
    }


def main():
    samples = generate_samples()
    output_dir = Path(__file__).resolve().parent / "collocation_samples"
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, dataframe in samples.items():
        dataframe.to_csv(output_dir / f"{name}.csv", index=False)

    metadata = {
        "seed": SEED,
        "domain": "[0, 1]^3 x [0, 1]",
        "interior_count": INTERIOR_COUNT,
        "initial_count": INITIAL_COUNT,
        "boundary_count": BOUNDARY_COUNT,
        "boundary_faces": [
            "x=0", "x=1", "y=0", "y=1", "z=0", "z=1"
        ],
        "columns": ["x", "y", "z", "t"],
    }

    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("Collocation samples generated successfully.")
    for name, dataframe in samples.items():
        print(f"{name}: {len(dataframe)} points")
    print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    main()
