"""Validate simulated thermal sensor readings independently of the benchmark dataset."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from app.data.mock_sensor_data import ALPHA, COLUMNS


DATA_DIRECTORY = Path(__file__).resolve().parent
INPUT_PATH = DATA_DIRECTORY / "mock_sensor_readings.csv"


def validate_mock_sensor_data(
    readings: pd.DataFrame,
) -> dict[str, tuple[bool, str]]:
    """Return named validation checks and their results."""

    checks: dict[str, tuple[bool, str]] = {}

    columns_valid = tuple(readings.columns) == COLUMNS
    checks["Expected columns and order"] = (
        columns_valid,
        f"Found {list(readings.columns)}",
    )

    if not columns_valid:
        return checks

    checks["Dataset is not empty"] = (
        not readings.empty,
        f"Found {len(readings)} readings",
    )

    sensor_ids = readings["sensor_id"].astype("string")
    ids_valid = bool(
        sensor_ids.notna().all()
        and sensor_ids.str.strip().ne("").all()
    )
    checks["Sensor IDs are present"] = (
        ids_valid,
        "All readings have a sensor ID"
        if ids_valid
        else "One or more sensor IDs are missing or empty",
    )

    numeric_columns = ["x", "y", "z", "t", "true_temperature"]
    numeric = readings[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    numeric_values = numeric.to_numpy(dtype=float)

    numeric_valid = bool(
        np.isfinite(numeric_values).all()
    )
    checks["Coordinates, time and true temperatures are finite"] = (
        numeric_valid,
        "All required numeric values are finite"
        if numeric_valid
        else "Missing, non-numeric or non-finite required values found",
    )

    coordinates = numeric[["x", "y", "z", "t"]].to_numpy(dtype=float)
    coordinates_valid = bool(
        np.isfinite(coordinates).all()
        and ((coordinates >= 0.0) & (coordinates <= 1.0)).all()
    )
    checks["Coordinates and time are within [0, 1]"] = (
        coordinates_valid,
        "All coordinates and times are in range"
        if coordinates_valid
        else "One or more coordinates or times are outside [0, 1]",
    )

    true_temperature = numeric["true_temperature"].to_numpy(dtype=float)
    temperature_valid = bool(
        np.isfinite(true_temperature).all()
        and ((true_temperature >= 0.0) & (true_temperature <= 1.0)).all()
    )
    checks["True temperatures are within [0, 1]"] = (
        temperature_valid,
        "All true temperatures are finite and in range"
        if temperature_valid
        else "Invalid true temperature values found",
    )

    measured_raw = readings["measured_temperature"]
    measured = pd.to_numeric(measured_raw, errors="coerce")
    invalid_text = measured_raw.notna() & measured.isna()
    measured_values = measured.to_numpy(dtype=float)
    measured_valid = bool(
        not invalid_text.any()
        and not np.isinf(measured_values).any()
    )
    missing_count = int(measured.isna().sum())

    checks["Measured readings allow missing values but reject invalid values"] = (
        measured_valid,
        f"{missing_count} missing readings; remaining values are valid"
        if measured_valid
        else "Non-numeric or infinite measured temperature found",
    )

    duplicate_count = int(
        readings.duplicated(subset=["sensor_id", "t"]).sum()
    )
    checks["No duplicate sensor-time readings"] = (
        duplicate_count == 0,
        f"Found {duplicate_count} duplicate sensor-time pairs",
    )

    position_counts = (
        readings.groupby("sensor_id")[["x", "y", "z"]]
        .nunique(dropna=False)
        .max(axis=1)
    )
    moving_sensors = int((position_counts > 1).sum())
    checks["Sensor positions remain fixed"] = (
        moving_sensors == 0,
        f"Found {moving_sensors} sensors with changing positions",
    )

    equation_valid = False
    mismatch_count = 0

    if numeric_valid:
        x = numeric["x"].to_numpy(dtype=float)
        y = numeric["y"].to_numpy(dtype=float)
        z = numeric["z"].to_numpy(dtype=float)
        time = numeric["t"].to_numpy(dtype=float)

        expected = (
            np.exp(-3.0 * ALPHA * np.pi**2 * time)
            * np.sin(np.pi * x)
            * np.sin(np.pi * y)
            * np.sin(np.pi * z)
        )

        matches = np.isclose(
            true_temperature,
            expected,
            rtol=1e-9,
            atol=1e-12,
        )
        mismatch_count = int(np.count_nonzero(~matches))
        equation_valid = mismatch_count == 0

    checks["True temperature matches analytical heat equation"] = (
        equation_valid,
        f"{mismatch_count} mismatched readings"
        if numeric_valid
        else "Equation check skipped because required numeric values are invalid",
    )

    return checks


def main() -> int:
    """Validate the mock sensor CSV and print a readable report."""

    try:
        readings = pd.read_csv(INPUT_PATH)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
        print(f"Could not read mock sensor data: {error}")
        return 1

    checks = validate_mock_sensor_data(readings)

    print("\nMOCK SENSOR DATA VALIDATION REPORT")
    print("=" * 45)

    for name, (passed, detail) in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {detail}")

    passed_count = sum(passed for passed, _ in checks.values())
    total_count = len(checks)

    print("=" * 45)
    print(f"Passed: {passed_count}/{total_count}")

    if passed_count == total_count:
        print("Overall result: VALID")
        return 0

    print("Overall result: INVALID")
    return 1


if __name__ == "__main__":
    sys.exit(main())
