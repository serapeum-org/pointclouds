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

    @pytest.mark.parametrize("method", ["tin", "nn", "rbf"])
    def test_two_ground_points_at_one_place(self, raised, method):
        """Routine where strips overlap. The lower one counts, and it does not stop the surface from being smooth."""
        cloud, above = raised
        higher = cloud.select(np.arange(0, 400, 7))
        higher = PointCloud(higher.x, higher.y, higher.z + 0.5, classification=higher.classification, crs=cloud.crs)
        both = PointCloud.merge([higher, cloud])

        height = both.apply(HeightAboveGround(method)).attributes["height_above_ground"]

        alone = cloud.apply(HeightAboveGround(method)).attributes["height_above_ground"]
        np.testing.assert_allclose(height[len(higher) :], alone, atol=1e-6)
        np.testing.assert_allclose(height[: len(higher)], 0.5, atol=1e-6)

    def test_a_surface_that_cannot_be_had_is_not_replaced_by_another(self):
        """Ground points on one line fix no smooth surface; the nearest point must not pass for one."""
        line = PointCloud(np.arange(5.0), np.zeros(5), np.arange(5.0), classification=np.full(5, 2))

        with pytest.raises(ValueError, match="no 'rbf' surface.*use 'tin' or 'nn'"):
            line.apply(HeightAboveGround("rbf"))
        assert line.apply(HeightAboveGround("tin")).attributes["height_above_ground"].tolist() == [0.0] * 5

    def test_ground_is_needed(self, raised):
        """Not classified, and classified without any ground, are told apart."""
        cloud, _ = raised
        bare = PointCloud(cloud.x, cloud.y, cloud.z)

        with pytest.raises(MissingDimensionError, match="classification"):
            bare.apply(HeightAboveGround())
        trees, height = cloud.filter(classification=5), HeightAboveGround()
        with pytest.raises(ValueError, match="no point is classified as ground"):
            trees.apply(height)

    @pytest.mark.parametrize("method", ["mean", "p50"])
    def test_only_an_interpolator_makes_a_surface(self, method):
        """A mean has no value between the points."""
        with pytest.raises(ValueError, match="method must be an interpolator"):
            HeightAboveGround(method)


@pytest.fixture(scope="module")
def ditch() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A slope with a ditch 3 wide and 1.5 deep, 10 points per square unit, a tenth of them 3.0 above it."""
    rng = np.random.default_rng(23)
    x, y = rng.uniform(0, 40, (2, 16_000))
    above = np.where(rng.random(16_000) < 0.1, 3.0, 0.0)
    return x, y, 0.1 * x - 1.5 * (np.abs(y - 20) < 1.5) + above, above


class TestAtProjectedCoordinates:
    """Where a cloud lies must not change what is measured in it."""

    @pytest.mark.parametrize("corner", [(0, 0), (155_000, 463_000), (500_000, 5_600_000)], ids=["local", "RD", "UTM"])
    def test_the_heights_are_the_same_everywhere(self, ditch, corner):
        """Triangulated as they are, most points of a dense cloud in UTM cannot be told apart and are lost."""
        x, y, z, above = ditch
        cloud = PointCloud(x + corner[0], y + corner[1], z, classification=np.where(above > 0, 5, 2))

        height = cloud.apply(HeightAboveGround()).attributes["height_above_ground"]

        ground = above == 0
        assert (np.abs(height[ground]) > 0.01).mean() < 0.005
        clear = ~ground & (np.abs(np.abs(y - 20) - 1.5) > 1)
        np.testing.assert_allclose(height[clear], 3.0, atol=0.1)

    @pytest.mark.parametrize("aggregate", ["tin", "rbf", "nn"])
    def test_an_interpolated_grid_is_the_same_everywhere(self, ditch, aggregate):
        """`to_grid` reads the same surfaces."""
        x, y, z, _ = (values[:800] for values in ditch)
        here = PointCloud(x, y, z).to_grid(cell_size=2.0, aggregate=aggregate, bounds=(0, 0, 40, 40))

        there = PointCloud(x + 500_000, y + 5_600_000, z).to_grid(
            cell_size=2.0, aggregate=aggregate, bounds=(500_000, 5_600_000, 500_040, 5_600_040)
        )

        np.testing.assert_allclose(there.array, here.array, atol=1e-4)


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

        nothing = cloud.filter(classification=99).records
        with pytest.raises(ValueError, match="no points to measure from"):
            CloudDistance(nothing)
        with pytest.raises(ValueError, match="the reference is in"):
            cloud.apply(CloudDistance(other.records))
