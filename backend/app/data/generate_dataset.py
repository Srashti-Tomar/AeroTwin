"""Generate the synthetic analytical 3D heat-equation benchmark dataset."""

import csv
from pathlib import Path

import numpy as np


SAMPLE_COUNT = 20_000
RANDOM_SEED = 42
ALPHA = 0.1
COLUMNS = ("x", "y", "z", "t", "T")

DATA_DIRECTORY = Path(__file__).resolve().parent
DATASET_PATH = DATA_DIRECTORY / "dataset.csv"
SPLITS_DIRECTORY = DATA_DIRECTORY / "splits"


def main() -> None:
    """Generate the dataset and reproducible train/validation/test splits."""
    rng = np.random.default_rng(RANDOM_SEED)

    # Each input coordinate and normalized time is sampled uniformly in [0, 1].
    coordinates = rng.uniform(0.0, 1.0, size=(SAMPLE_COUNT, 4))
    x, y, z, time = coordinates.T
    temperature = (
        np.exp(-3.0 * ALPHA * np.pi**2 * time)
        * np.sin(np.pi * x)
        * np.sin(np.pi * y)
        * np.sin(np.pi * z)
    )
    samples = np.column_stack((coordinates, temperature))

    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    SPLITS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    write_csv(DATASET_PATH, samples)

    # Use a separately seeded generator so the split is reproducible on its own.
    split_order = np.random.default_rng(RANDOM_SEED).permutation(SAMPLE_COUNT)
    split_counts = {
        "train.csv": 14_000,
        "validation.csv": 3_000,
        "test.csv": 3_000,
    }
    start = 0
    for filename, count in split_counts.items():
        selected_rows = samples[split_order[start : start + count]]
        write_csv(SPLITS_DIRECTORY / filename, selected_rows)
        start += count

    print(f"Generated {SAMPLE_COUNT} synthetic analytical samples at {DATASET_PATH}")
    print("Split counts: train=14000, validation=3000, test=3000")


def write_csv(path: Path, samples: np.ndarray) -> None:
    """Write numeric samples using the exact five-column schema."""
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(COLUMNS)
        writer.writerows((f"{value:.17g}" for value in row) for row in samples)


if __name__ == "__main__":
    main()
