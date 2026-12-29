
"""Generate reproducible mock thermal sensor observations."""

from pathlib import Path

import numpy as np
import pandas as pd


ALPHA = 0.1
DATA_DIRECTORY = Path(__file__).resolve().parent
OUTPUT_PATH = DATA_DIRECTORY / "mock_sensor_readings.csv"

COLUMNS = (
    "sensor_id",
    "x",
    "y",
    "z",
    "t",
    "true_temperature",
    "measured_temperature",
)


def generate_mock_sensor_data(
    sensor_count: int = 8,
    readings_per_sensor: int = 20,
    noise_std: float = 0.01,
    missing_rate: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate noisy readings from fixed sensor positions over time."""

    if not isinstance(sensor_count, int) or isinstance(sensor_count, bool) or sensor_count <= 0:
        raise ValueError("sensor_count must be a positive integer.")

    if not isinstance(readings_per_sensor, int) or isinstance(readings_per_sensor, bool) or readings_per_sensor <= 0:
        raise ValueError("readings_per_sensor must be a positive integer.")

    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and non-negative.")

    if not np.isfinite(missing_rate) or not 0 <= missing_rate <= 1:
        raise ValueError("missing_rate must be between 0 and 1.")

    rng = np.random.default_rng(seed)

    # Each sensor keeps the same spatial position for all its readings.
    positions = rng.uniform(0.0, 1.0, size=(sensor_count, 3))
    times = np.linspace(0.0, 1.0, readings_per_sensor)

    sensor_coordinates = np.repeat(positions, readings_per_sensor, axis=0)
    time_values = np.tile(times, sensor_count)

    x, y, z = sensor_coordinates.T

    true_temperature = (
        np.exp(-3.0 * ALPHA * np.pi**2 * time_values)
        * np.sin(np.pi * x)
        * np.sin(np.pi * y)
        * np.sin(np.pi * z)
    )

    measured_temperature = (
        true_temperature + rng.normal(0.0, noise_std, len(true_temperature))
    )

    missing_mask = rng.random(len(measured_temperature)) < missing_rate
    measured_temperature[missing_mask] = np.nan

    sensor_ids = np.repeat(
        [f"S{number:03d}" for number in range(1, sensor_count + 1)],
        readings_per_sensor,
    )

    return pd.DataFrame(
        {
            "sensor_id": sensor_ids,
            "x": x,
            "y": y,
            "z": z,
            "t": time_values,
            "true_temperature": true_temperature,
            "measured_temperature": measured_temperature,
        },
        columns=COLUMNS,
    )


def main() -> None:
    """Generate and save a separate mock sensor CSV."""
    readings = generate_mock_sensor_data()

    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    readings.to_csv(OUTPUT_PATH, index=False, na_rep="")

    print(f"Generated {len(readings)} mock sensor readings.")
    print(f"Sensor count: {readings['sensor_id'].nunique()}")
    print(f"Missing readings: {readings['measured_temperature'].isna().sum()}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
