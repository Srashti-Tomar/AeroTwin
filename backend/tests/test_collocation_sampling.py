
import numpy as np

from app.data.sample_collocation_points import generate_samples


def test_sample_counts():
    samples = generate_samples()
    assert len(samples["interior"]) == 1000
    assert len(samples["initial"]) == 500
    assert len(samples["boundary"]) == 1000


def test_sampling_is_reproducible():
    first = generate_samples(seed=42)
    second = generate_samples(seed=42)

    for name in first:
        assert first[name].equals(second[name])


def test_all_coordinates_are_in_domain():
    samples = generate_samples()

    for dataframe in samples.values():
        values = dataframe[["x", "y", "z", "t"]].to_numpy()
        assert np.isfinite(values).all()
        assert (values >= 0.0).all()
        assert (values <= 1.0).all()


def test_initial_points_have_zero_time():
    samples = generate_samples()
    assert (samples["initial"]["t"] == 0.0).all()


def test_boundary_points_lie_on_cube_faces():
    samples = generate_samples()
    coordinates = samples["boundary"][["x", "y", "z"]].to_numpy()

    on_boundary = (
        (coordinates == 0.0) | (coordinates == 1.0)
    ).any(axis=1)

    assert on_boundary.all()


def test_all_six_boundary_faces_are_sampled():
    samples = generate_samples()
    coordinates = samples["boundary"][["x", "y", "z"]].to_numpy()

    for axis in range(3):
        assert (coordinates[:, axis] == 0.0).any()
        assert (coordinates[:, axis] == 1.0).any()
