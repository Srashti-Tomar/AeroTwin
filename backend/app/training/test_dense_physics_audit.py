"""Focused tests for deterministic dense physics audit helpers."""

import math
import unittest

import torch

from app.training.dense_physics_audit import (
    initial_condition_targets,
    make_boundary_points,
    make_initial_points,
    make_structured_grid,
    mean_squared_error,
)


class DensePhysicsAuditTests(unittest.TestCase):
    def test_pde_grid_is_strictly_interior_cartesian_product(self) -> None:
        grid = make_structured_grid((2, 3, 2, 2))

        self.assertEqual(tuple(grid.shape), (24, 4))
        torch.testing.assert_close(
            torch.unique(grid[:, 0]), torch.tensor([1 / 3, 2 / 3])
        )
        torch.testing.assert_close(
            torch.unique(grid[:, 1]), torch.tensor([0.25, 0.5, 0.75])
        )
        self.assertFalse(torch.any(grid == 0.0).item())
        self.assertFalse(torch.any(grid == 1.0).item())


    def test_initial_points_and_targets_match_formula(self) -> None:
        points = make_initial_points(spatial_resolution=3)
        targets = initial_condition_targets(points)

        self.assertEqual(tuple(points.shape), (27, 4))
        self.assertEqual(torch.count_nonzero(points[:, 3]).item(), 0)
        center_index = 1 * 9 + 1 * 3 + 1
        self.assertAlmostEqual(
            targets[center_index, 0].item(), 1.0, delta=1e-7
        )
        self.assertAlmostEqual(targets[0, 0].item(), 0.0, delta=1e-7)


    def test_boundary_points_cover_each_of_six_faces(self) -> None:
        points = make_boundary_points(spatial_resolution=3, time_resolution=2)

        self.assertEqual(tuple(points.shape), (52, 4))
        for axis in range(3):
            self.assertTrue(torch.any(points[:, axis] == 0.0).item())
            self.assertTrue(torch.any(points[:, axis] == 1.0).item())
        self.assertEqual(points[:, 3].min().item(), 0.0)
        self.assertEqual(points[:, 3].max().item(), 1.0)

    def test_boundary_points_have_no_duplicates(self) -> None:
        points = make_boundary_points(spatial_resolution=4, time_resolution=3)

        self.assertEqual(
            torch.unique(points, dim=0).shape[0],
            points.shape[0],
        )


    def test_mean_squared_error_calculation(self) -> None:
        predictions = torch.tensor([[1.0], [3.0]])
        targets = torch.tensor([[2.0], [1.0]])

        self.assertAlmostEqual(
            mean_squared_error(predictions, targets), 2.5, delta=1e-7
        )


if __name__ == "__main__":
    unittest.main()

