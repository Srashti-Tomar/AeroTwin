import numpy as np
import pandas as pd
import pytest

from app.data.mock_sensor_data import generate_mock_sensor_data
from app.data.monitor_mock_sensor_quality import build_sensor_quality_report


def test_generated_dataset_has_correct_summary():
    readings = generate_mock_sensor_data()
    report = build_sensor_quality_report(readings)

    summary = report["summary"]

    assert summary["total_sensors"] == 8
    assert summary["total_readings"] == 160
    assert summary["valid_readings"] + summary["missing_readings"] == 160


def test_each_sensor_has_correct_reading_count():
    readings = generate_mock_sensor_data()
    report = build_sensor_quality_report(readings)

    assert len(report["sensors"]) == 8
    assert all(sensor["total_readings"] == 20 for sensor in report["sensors"])


def test_missing_percentage_is_calculated_correctly():
    readings = pd.DataFrame({
        "sensor_id": ["S001"] * 10,
        "measured_temperature": [1.0] * 8 + [np.nan] * 2,
    })

    report = build_sensor_quality_report(readings)
    sensor = report["sensors"][0]

    assert sensor["missing_readings"] == 2
    assert sensor["missing_percentage"] == 20.0


def test_sensor_with_missing_rate_above_threshold_gets_warning():
    readings = pd.DataFrame({
        "sensor_id": ["S001"] * 10,
        "measured_temperature": [1.0] * 8 + [np.nan] * 2,
    })

    report = build_sensor_quality_report(readings)

    assert report["sensors"][0]["status"] == "WARNING"


def test_sensor_at_exact_threshold_is_good():
    readings = pd.DataFrame({
        "sensor_id": ["S001"] * 10,
        "measured_temperature": [1.0] * 9 + [np.nan],
    })

    report = build_sensor_quality_report(readings)

    assert report["sensors"][0]["status"] == "GOOD"


def test_sensor_with_all_missing_readings_has_no_valid_status():
    readings = pd.DataFrame({
        "sensor_id": ["S001", "S001"],
        "measured_temperature": [np.nan, np.nan],
    })

    report = build_sensor_quality_report(readings)
    sensor = report["sensors"][0]

    assert sensor["status"] == "NO_VALID_READINGS"
    assert sensor["valid_readings"] == 0
    assert sensor["min_temperature"] is None
    assert sensor["max_temperature"] is None
    assert sensor["mean_temperature"] is None


def test_temperature_statistics_are_calculated_correctly():
    readings = pd.DataFrame({
        "sensor_id": ["S001", "S001", "S001"],
        "measured_temperature": [10.0, 20.0, 30.0],
    })

    report = build_sensor_quality_report(readings)
    sensor = report["sensors"][0]

    assert sensor["min_temperature"] == 10.0
    assert sensor["max_temperature"] == 30.0
    assert sensor["mean_temperature"] == 20.0


def test_multiple_sensors_are_sorted_by_id():
    readings = pd.DataFrame({
        "sensor_id": ["S003", "S001", "S002"],
        "measured_temperature": [3.0, 1.0, 2.0],
    })

    report = build_sensor_quality_report(readings)

    assert [sensor["sensor_id"] for sensor in report["sensors"]] == [
        "S001", "S002", "S003"
    ]


def test_invalid_text_temperature_is_rejected():
    readings = pd.DataFrame({
        "sensor_id": ["S001"],
        "measured_temperature": ["invalid"],
    })

    with pytest.raises(ValueError, match="non-numeric"):
        build_sensor_quality_report(readings)


def test_infinite_temperature_is_rejected():
    readings = pd.DataFrame({
        "sensor_id": ["S001"],
        "measured_temperature": [np.inf],
    })

    with pytest.raises(ValueError, match="infinite"):
        build_sensor_quality_report(readings)


def test_missing_sensor_id_is_rejected():
    readings = pd.DataFrame({
        "sensor_id": [None],
        "measured_temperature": [10.0],
    })

    with pytest.raises(ValueError, match="Sensor IDs"):
        build_sensor_quality_report(readings)


def test_empty_dataset_is_rejected():
    readings = pd.DataFrame({
        "sensor_id": pd.Series(dtype="object"),
        "measured_temperature": pd.Series(dtype="float64"),
    })

    with pytest.raises(ValueError, match="empty"):
        build_sensor_quality_report(readings)


def test_missing_required_column_is_rejected():
    readings = pd.DataFrame({
        "sensor_id": ["S001"],
    })

    with pytest.raises(ValueError, match="Missing required columns"):
        build_sensor_quality_report(readings)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_missing_threshold_is_rejected(threshold):
    readings = pd.DataFrame({
        "sensor_id": ["S001"],
        "measured_temperature": [10.0],
    })

    with pytest.raises(ValueError, match="missing_threshold"):
        build_sensor_quality_report(readings, threshold)


def test_summary_status_counts_are_consistent():
    readings = pd.DataFrame({
        "sensor_id": ["S001"] * 10 + ["S002"] * 10 + ["S003"] * 2,
        "measured_temperature": (
            [1.0] * 10
            + [1.0] * 8 + [np.nan] * 2
            + [np.nan] * 2
        ),
    })

    report = build_sensor_quality_report(readings)
    summary = report["summary"]

    assert summary["good_sensors"] == 1
    assert summary["warning_sensors"] == 1
    assert summary["sensors_without_valid_readings"] == 1


def test_report_contains_json_serializable_values():
    readings = generate_mock_sensor_data()
    report = build_sensor_quality_report(readings)

    import json

    serialized = json.dumps(report, allow_nan=False)

    assert isinstance(serialized, str)
