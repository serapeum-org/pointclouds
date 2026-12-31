"""Height above ground, and distance to another cloud."""

from __future__ import annotations

import numpy as np
import pytest

from pointclouds import PointCloud, Surface
from pointclouds.classify.distance import CloudDistance
from pointclouds.classify.height import HeightAboveGround, HeightAboveTerrain
from pointclouds.errors import MissingDimensionError


@pytest.fixture
def raised() -> tuple[PointCloud, np.ndarray]:
    """400 ground points on a tilted plane, and 100 points raised above it by known amounts."""
    rng = np.random.default_rng(9)
    x, y = rng.uniform(0, 100, (2, 500))
    above = np.where(np.arange(500) < 400, 0.0, rng.uniform(1, 30, 500))
    cloud = PointCloud(
        x, y, 40 + 0.1 * x - 0.05 * y + above, classification=np.where(above > 0, 5, 2), crs="EPSG:28992"
    )
    return cloud, above


class TestHeightAboveGround:
    """The height of a point is what was added to the plane under it."""

    def test_triangles_give_the_heights_on_a_tilted_plane(self, raised):
        """Exact within the hull of the ground points; the few outside it use the nearest ground point."""
        cloud, above = raised

        height = cloud.apply(HeightAboveGround()).attributes["height_above_ground"]

        inside = (np.abs(cloud.x - 50) < 45) & (np.abs(cloud.y - 50) < 45)
        assert inside[400:].sum() > 50
        np.testing.assert_allclose(height[inside], above[inside], atol=1e-9)
        np.testing.assert_allclose(height, above, atol=1.0)

    @pytest.mark.parametrize(("method", "tolerance"), [("nn", 1.5), ("rbf", 1e-6)])
    def test_the_other_surfaces(self, raised, method, tolerance):
        """The nearest point is off by the slope over the distance to it; a smooth surface follows the plane."""
        cloud, above = raised

        height = cloud.apply(HeightAboveGround(method)).attributes["height_above_ground"]

        np.testing.assert_allclose(height, above, atol=tolerance)

    def test_ground_is_needed(self, raised):
        """Not classified, and classified without any ground, are told apart."""
        cloud, _ = raised
        bare = PointCloud(cloud.x, cloud.y, cloud.z)

        with pytest.raises(MissingDimensionError, match="classification"):
            bare.apply(HeightAboveGround())
        with pytest.raises(ValueError, match="no point is classified as ground"):
            cloud.filter(classification=5).apply(HeightAboveGround())

    @pytest.mark.parametrize("method", ["mean", "p50"])
    def test_only_an_interpolator_makes_a_surface(self, method):
        """A mean has no value between the points."""
        with pytest.raises(ValueError, match="method must be an interpolator"):
            HeightAboveGround(method)


class TestHeightAboveTerrain:
    """The same from a terrain model."""

    def test_it_is_the_difference_with_the_cell_under_the_point(self, raised):
        """A fine grid of the plane is off by at most the slope over half a cell."""
        cloud, above = raised
        terrain = cloud.filter(classification=2).to_grid(cell_size=1.0, aggregate="tin", bounds=(10, 10, 90, 90))

        height = cloud.apply(HeightAboveTerrain(terrain)).attributes["height_above_ground"]

        on_it = (cloud.x >= 10) & (cloud.x <= 90) & (cloud.y >= 10) & (cloud.y <= 90)
        np.testing.assert_allclose(height[on_it], above[on_it], atol=0.08)
        assert np.isnan(height[~on_it]).all()

    def test_two_systems_do_not_mix(self, raised):
        """The cells would not be under the points."""
        cloud, _ = raised
        terrain = Surface(np.zeros((1, 1)), (0.0, 100.0, 0.0, 100.0, 0.0, -100.0), cloud.to_crs("EPSG:32631").crs)

        with pytest.raises(ValueError, match="the terrain is in"):
            cloud.apply(HeightAboveTerrain(terrain))


class TestCloudDistance:
    """The distance to the nearest point of another cloud."""

    def test_a_shifted_cloud_is_the_shift_away(self):
        """The points are 10 apart, so the nearest one is the point itself before it moved."""
        gx, gy = (axis.ravel() for axis in np.meshgrid(np.arange(0, 100, 10.0), np.arange(0, 100, 10.0)))
        before = PointCloud(gx, gy, np.zeros(100), crs="EPSG:28992")
        after = PointCloud(gx + 1, gy - 2, np.full(100, 2.0), crs="EPSG:28992")

        distance = after.apply(CloudDistance(before.records)).attributes["cloud_distance"]

        np.testing.assert_allclose(distance, 3.0)

    def test_the_reference_must_have_points_in_the_same_system(self, raised):
        """Reported when it is built, and when it meets the cloud."""
        cloud, _ = raised
        other = cloud.to_crs("EPSG:32631")

        with pytest.raises(ValueError, match="no points to measure from"):
            CloudDistance(cloud.filter(classification=99).records)
        with pytest.raises(ValueError, match="the reference is in"):
            cloud.apply(CloudDistance(other.records))
