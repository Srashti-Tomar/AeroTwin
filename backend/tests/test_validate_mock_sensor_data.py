import numpy as np
import pandas as pd
import pytest

from app.data.mock_sensor_data import generate_mock_sensor_data
from app.data.validate_mock_sensor_data import validate_mock_sensor_data


def test_valid_mock_sensor_data_passes_all_checks():
    readings = generate_mock_sensor_data()

    checks = validate_mock_sensor_data(readings)

    assert len(checks) == 10
    assert all(passed for passed, _ in checks.values())


def test_missing_measured_values_are_allowed():
    readings = generate_mock_sensor_data(missing_rate=1.0)

    checks = validate_mock_sensor_data(readings)

    assert checks[
        "Measured readings allow missing values but reject invalid values"
    ][0]


def test_wrong_column_order_is_rejected():
    readings = generate_mock_sensor_data()
    readings = readings[list(reversed(readings.columns))]

    checks = validate_mock_sensor_data(readings)

    assert not checks["Expected columns and order"][0]
    assert len(checks) == 1


def test_empty_dataset_is_rejected():
    readings = generate_mock_sensor_data().iloc[0:0]

    checks = validate_mock_sensor_data(readings)

    assert not checks["Dataset is not empty"][0]


def test_missing_sensor_id_is_rejected():
    readings = generate_mock_sensor_data()
    readings.loc[0, "sensor_id"] = None

    checks = validate_mock_sensor_data(readings)

    assert not checks["Sensor IDs are present"][0]


def test_out_of_range_coordinate_is_rejected():
    readings = generate_mock_sensor_data()
    readings.loc[0, "x"] = 1.5

    checks = validate_mock_sensor_data(readings)

    assert not checks["Coordinates and time are within [0, 1]"][0]


def test_infinite_coordinate_is_rejected():
    readings = generate_mock_sensor_data()
    readings.loc[0, "x"] = np.inf

    checks = validate_mock_sensor_data(readings)

    assert not checks[
        "Coordinates, time and true temperatures are finite"
    ][0]


def test_incorrect_true_temperature_is_rejected():
    readings = generate_mock_sensor_data()
    readings.loc[0, "true_temperature"] += 0.1

    checks = validate_mock_sensor_data(readings)

    assert not checks[
        "True temperature matches analytical heat equation"
    ][0]


def test_non_numeric_measured_temperature_is_rejected():
    readings = generate_mock_sensor_data()
    readings["measured_temperature"] = (
        readings["measured_temperature"].astype(object)
    )
    readings.loc[0, "measured_temperature"] = "invalid"

    checks = validate_mock_sensor_data(readings)

    assert not checks[
        "Measured readings allow missing values but reject invalid values"
    ][0]

def test_infinite_measured_temperature_is_rejected():
    readings = generate_mock_sensor_data()
    readings.loc[0, "measured_temperature"] = np.inf

    checks = validate_mock_sensor_data(readings)

    assert not checks[
        "Measured readings allow missing values but reject invalid values"
    ][0]


def test_duplicate_sensor_time_pair_is_rejected():
    readings = generate_mock_sensor_data()
    readings.loc[1, "t"] = readings.loc[0, "t"]

    checks = validate_mock_sensor_data(readings)

    assert not checks["No duplicate sensor-time readings"][0]


def test_changing_sensor_position_is_rejected():
    readings = generate_mock_sensor_data()
    readings.loc[1, "x"] += 0.1

    checks = validate_mock_sensor_data(readings)

    assert not checks["Sensor positions remain fixed"][0]
