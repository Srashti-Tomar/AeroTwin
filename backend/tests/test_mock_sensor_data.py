
import numpy as np
import pandas as pd
import pytest

from app.data.mock_sensor_data import generate_mock_sensor_data


def test_generates_expected_number_of_sensor_readings():
    readings = generate_mock_sensor_data(
        sensor_count=5,
        readings_per_sensor=10,
    )

    assert len(readings) == 50
    assert readings["sensor_id"].nunique() == 5


def test_sensor_positions_remain_fixed_over_time():
    readings = generate_mock_sensor_data(
        sensor_count=4,
        readings_per_sensor=8,
    )

    for _, sensor_data in readings.groupby("sensor_id"):
        assert sensor_data[["x", "y", "z"]].drop_duplicates().shape[0] == 1


def test_generation_is_reproducible():
    first = generate_mock_sensor_data(seed=42)
    second = generate_mock_sensor_data(seed=42)

    pd.testing.assert_frame_equal(first, second)


def test_zero_noise_matches_analytical_temperature():
    readings = generate_mock_sensor_data(
        noise_std=0.0,
        missing_rate=0.0,
    )

    np.testing.assert_allclose(
        readings["measured_temperature"],
        readings["true_temperature"],
    )


def test_missing_readings_follow_configured_missing_rate():
    readings = generate_mock_sensor_data(
        sensor_count=10,
        readings_per_sensor=100,
        missing_rate=1.0,
    )

    assert readings["measured_temperature"].isna().all()


def test_sensor_coordinates_and_times_are_in_domain():
    readings = generate_mock_sensor_data()

    coordinates = readings[["x", "y", "z", "t"]].to_numpy()

    assert np.isfinite(coordinates).all()
    assert (coordinates >= 0.0).all()
    assert (coordinates <= 1.0).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sensor_count": 0},
        {"readings_per_sensor": 0},
        {"noise_std": -0.1},
        {"noise_std": float("nan")},
        {"missing_rate": -0.1},
        {"missing_rate": 1.1},
    ],
)
def test_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        generate_mock_sensor_data(**kwargs)

