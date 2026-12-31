"""Moving, turning and scaling a cloud with a matrix."""

from __future__ import annotations

import numpy as np
import pytest

from pointclouds import PointCloud
from pointclouds.ops.affine import AffineTransform


@pytest.fixture
def cloud() -> PointCloud:
    """Points at projected coordinates, where a careless product loses digits."""
    rng = np.random.default_rng(3)
    x, y, z = rng.uniform(0, 50, (3, 100))
    return PointCloud(155_000 + x, 463_000 + y, z, intensity=np.arange(100), crs="EPSG:28992")


def test_a_matrix_and_its_inverse_give_the_cloud_back(cloud):
    """A turn about z, a stretch and a shift, undone to a tenth of a micrometre."""
    angle = np.radians(30)
    matrix = np.array(
        [
            [2 * np.cos(angle), -np.sin(angle), 0, 1000],
            [2 * np.sin(angle), np.cos(angle), 0, -500],
            [0, 0, 0.5, 3],
            [0, 0, 0, 1],
        ]
    )

    there = cloud.apply(AffineTransform(matrix))
    back = there.apply(AffineTransform(np.linalg.inv(matrix)))

    np.testing.assert_allclose(back.to_array(), cloud.to_array(), atol=1e-7, rtol=0)
    assert np.abs(there.to_array() - cloud.to_array()).min(axis=0).min() > 0
    assert back.intensity.tolist() == cloud.intensity.tolist()
    assert back.crs == cloud.crs


def test_each_axis_gets_its_own_shift_and_scale(cloud):
    """The oracle is the arithmetic on each coordinate."""
    moved = cloud.apply(AffineTransform([[1, 0, 0, 5], [0, 2, 0, 0], [0, 0, 3, -1], [0, 0, 0, 1]]))

    np.testing.assert_allclose(moved.x, cloud.x + 5)
    np.testing.assert_allclose(moved.y, cloud.y * 2)
    np.testing.assert_allclose(moved.z, cloud.z * 3 - 1)


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        (np.eye(3), "4 by 4"),
        (np.full((4, 4), np.nan), "4 by 4 and finite"),
        ([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]], "last row"),
    ],
    ids=["3 by 3", "not finite", "perspective"],
)
def test_what_is_no_affine_matrix_is_refused(matrix, message):
    """Reported when the transform is built."""
    with pytest.raises(ValueError, match=message):
        AffineTransform(matrix)
