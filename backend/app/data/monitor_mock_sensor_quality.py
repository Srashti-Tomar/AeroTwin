"""Monitor the quality of simulated thermal sensor readings."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIRECTORY = Path(__file__).resolve().parent
INPUT_PATH = DATA_DIRECTORY / "mock_sensor_readings.csv"
OUTPUT_PATH = DATA_DIRECTORY / "mock_sensor_quality_report.json"

REQUIRED_COLUMNS = ("sensor_id", "measured_temperature")
DEFAULT_MISSING_THRESHOLD = 0.10


def build_sensor_quality_report(
    readings: pd.DataFrame,
    missing_threshold: float = DEFAULT_MISSING_THRESHOLD,
) -> dict:
    """Build a JSON-serializable quality report for every sensor."""

    if (
        isinstance(missing_threshold, bool)
        or not np.isfinite(missing_threshold)
        or not 0.0 <= missing_threshold <= 1.0
    ):
        raise ValueError("missing_threshold must be between 0 and 1.")

    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in readings.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if readings.empty:
        raise ValueError("Cannot monitor an empty sensor dataset.")

    sensor_ids = readings["sensor_id"].astype("string")
    if sensor_ids.isna().any() or sensor_ids.str.strip().eq("").any():
        raise ValueError("Sensor IDs must not be missing or empty.")

    raw_measurements = readings["measured_temperature"]
    measurements = pd.to_numeric(raw_measurements, errors="coerce")

    invalid_values = raw_measurements.notna() & measurements.isna()
    if invalid_values.any():
        raise ValueError("Measured temperatures contain non-numeric values.")

    measurement_values = measurements.to_numpy(dtype=float)
    if np.isinf(measurement_values).any():
        raise ValueError("Measured temperatures contain infinite values.")

    working = pd.DataFrame(
        {
            "sensor_id": sensor_ids.astype(str),
            "measured_temperature": measurements,
        }
    )

    sensor_reports = []

    for sensor_id, group in working.groupby("sensor_id", sort=True):
        values = group["measured_temperature"].dropna()
        total = int(len(group))
        valid = int(len(values))
        missing = total - valid
        missing_rate = missing / total

        if valid == 0:
            status = "NO_VALID_READINGS"
            minimum = None
            maximum = None
            average = None
        else:
            minimum = float(values.min())
            maximum = float(values.max())
            average = float(values.mean())

            status = (
                "WARNING"
                if missing_rate > missing_threshold
                else "GOOD"
            )

        sensor_reports.append(
            {
                "sensor_id": sensor_id,
                "total_readings": total,
                "valid_readings": valid,
                "missing_readings": missing,
                "missing_percentage": round(missing_rate * 100.0, 2),
                "min_temperature": minimum,
                "max_temperature": maximum,
                "mean_temperature": average,
                "status": status,
            }
        )

    total_readings = int(len(working))
    valid_readings = int(measurements.notna().sum())
    missing_readings = total_readings - valid_readings

    status_counts = {
        report["status"]: sum(
            item["status"] == report["status"] for item in sensor_reports
        )
        for report in sensor_reports
    }

    summary = {
        "total_sensors": len(sensor_reports),
        "total_readings": total_readings,
        "valid_readings": valid_readings,
        "missing_readings": missing_readings,
        "missing_percentage": round(
            missing_readings / total_readings * 100.0, 2
        ),
        "good_sensors": status_counts.get("GOOD", 0),
        "warning_sensors": status_counts.get("WARNING", 0),
        "sensors_without_valid_readings": status_counts.get(
            "NO_VALID_READINGS", 0
        ),
    }

    return {
        "summary": summary,
        "missing_warning_threshold_percentage": missing_threshold * 100.0,
        "sensors": sensor_reports,
    }


def main() -> int:
    """Generate and save the mock sensor quality report."""

    try:
        readings = pd.read_csv(INPUT_PATH)
        report = build_sensor_quality_report(readings)

        DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
        with OUTPUT_PATH.open("w", encoding="utf-8") as report_file:
            json.dump(report, report_file, indent=2, allow_nan=False)

    except (OSError, ValueError, pd.errors.ParserError) as error:
        print(f"Could not generate sensor quality report: {error}")
        return 1

    summary = report["summary"]

    print("\nMOCK THERMAL SENSOR QUALITY REPORT")
    print("=" * 45)
    print(f"Total sensors: {summary['total_sensors']}")
    print(f"Total readings: {summary['total_readings']}")
    print(f"Valid readings: {summary['valid_readings']}")
    print(f"Missing readings: {summary['missing_readings']}")
    print(f"Missing percentage: {summary['missing_percentage']}%")
    print(f"Good sensors: {summary['good_sensors']}")
    print(f"Warning sensors: {summary['warning_sensors']}")
    print(
        "Sensors without valid readings: "
        f"{summary['sensors_without_valid_readings']}"
    )
    print("=" * 45)

    for sensor in report["sensors"]:
        print(
            f"{sensor['sensor_id']}: {sensor['status']} | "
            f"Missing: {sensor['missing_percentage']}% | "
            f"Valid: {sensor['valid_readings']}/{sensor['total_readings']}"
        )

    print(f"\nJSON report saved to: {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
