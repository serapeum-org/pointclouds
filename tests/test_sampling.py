"""The thinning methods beyond a random share and one point per cube."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.distance import pdist

from pointclouds import PointCloud


@pytest.fixture
def cloud() -> PointCloud:
    """800 points in a 20 x 20 x 5 box, denser in one corner, with whole, fractional and vector attributes."""
    rng = np.random.default_rng(17)
    x, y, z = np.append(rng.uniform(0, 20, (3, 400)), rng.uniform(0, 5, (3, 400)), axis=1) * [[1], [1], [0.25]]
    return PointCloud(
        x,
        y,
        z,
        classification=rng.choice([2, 5, 6], 800),
        amplitude=rng.uniform(0, 1, 800).astype(np.float32),
        rotation=rng.normal(size=(800, 4)),
        crs="EPSG:28992",
    )


class TestRandom:
    """A share of the points, each at most once."""

    @pytest.mark.parametrize(
        ("size", "expected"), [({"target": 0}, 0), ({"target": 799}, 799), ({"fraction": 1.0}, 800)]
    )
    def test_no_point_is_taken_twice(self, cloud, size, expected):
        """Nearly all of them, all of them and none: a sample with replacement would repeat some."""
        kept = cloud.with_attributes(row=np.arange(800)).decimate(seed=3, **size)

        rows = kept.attributes["row"].tolist()
        assert len(rows) == expected
        assert rows == sorted(set(rows))

    @pytest.mark.parametrize("fraction", [0.0, 1.01])
    def test_a_share_outside_the_range_is_refused(self, cloud, fraction):
        """Nothing is no share, and there is no more than everything."""
        with pytest.raises(ValueError, match=r"fraction must be in \(0, 1\]"):
            cloud.decimate(fraction=fraction)

    @pytest.mark.parametrize("size", [0.0, float("inf"), float("nan")])
    def test_a_cube_without_a_size_is_refused(self, cloud, size):
        """For both methods that use cubes."""
        for method in ("voxel", "voxel_centroid"):
            with pytest.raises(ValueError, match="positive voxel_size"):
                cloud.decimate(method=method, voxel_size=size)


class TestPoisson:
    """No two points closer than the radius, and nowhere room for another."""

    @pytest.mark.parametrize("radius", [0.5, 2.0])
    def test_the_points_are_apart_and_fill_the_cloud(self, cloud, radius):
        """Every point left out has one that was kept within the radius."""
        kept = cloud.decimate(method="poisson", radius=radius, seed=5)

        assert pdist(kept.to_array()).min() >= radius
        distance, _ = kept.records.index(3).nearest(cloud.to_array())
        assert distance.max() <= radius
        assert 1 < len(kept) < 800

    def test_the_seed_decides(self, cloud):
        """The same one gives the same points; another gives others."""
        first, again, other = (cloud.decimate(method="poisson", radius=2.0, seed=s).x.tolist() for s in (1, 1, 2))

        assert first == again != other


class TestFarthest:
    """A few points, spread out."""

    def test_each_point_is_the_farthest_from_those_before(self):
        """The corners of a square come before anything inside it."""
        rng = np.random.default_rng(4)
        x, y = np.append(rng.uniform(0.2, 0.8, (2, 200)), [[0, 0, 1, 1], [0, 1, 0, 1]], axis=1)
        cloud = PointCloud(x, y, np.zeros(204))

        kept = cloud.decimate(method="farthest", target=4)

        assert sorted(zip(kept.x, kept.y, strict=True)) == [(0, 0), (0, 1), (1, 0), (1, 1)]

    def test_it_starts_far_from_the_middle(self):
        """At projected coordinates too: the one point far off comes first, on whichever side it is."""
        for far in (-40.0, 40.0):
            cloud = PointCloud(155_000 + np.array([0.0, 1, 2, 3, far]), np.full(5, 463_000.0), np.zeros(5))

            assert cloud.decimate(method="farthest", target=1).x.tolist() == [155_000 + far]

    @pytest.mark.parametrize(("target", "expected"), [(0, 0), (1, 1), (5, 3)])
    def test_the_number_is_met_as_far_as_the_cloud_goes(self, target, expected):
        """Points at one place are taken once each, never one of them twice."""
        cloud = PointCloud(np.zeros(3), np.zeros(3), np.zeros(3), intensity=[1, 2, 3])

        kept = cloud.decimate(method="farthest", target=target)

        assert len(set(kept.intensity.tolist())) == len(kept) == expected


class TestVoxelCentroid:
    """One new point per occupied cube."""

    def test_position_and_fractions_are_the_means_of_the_members(self, cloud):
        """The oracle groups the points by cube in plain Python."""
        xyz = cloud.to_array()
        cubes = [tuple(cube) for cube in np.floor((xyz - xyz.min(axis=0)) / 4.0).astype(int)]
        members = {cube: [i for i, c in enumerate(cubes) if c == cube] for cube in dict.fromkeys(cubes)}

        thinned = cloud.decimate(method="voxel_centroid", voxel_size=4.0)

        assert len(thinned) == len(members) < 800
        for row, points in enumerate(members.values()):
            np.testing.assert_allclose(thinned.to_array()[row], xyz[points].mean(axis=0))
            expected = cloud.attributes["amplitude"][points].astype(float).mean()
            np.testing.assert_allclose(thinned.attributes["amplitude"][row], expected, rtol=1e-6)
            nearest = min(points, key=lambda i: np.linalg.norm(xyz[i] - xyz[points].mean(axis=0)))
            assert thinned.classification[row] == cloud.classification[nearest]
            assert thinned.rotation[row].tolist() == cloud.rotation[nearest].tolist()
        assert thinned.attributes["amplitude"].dtype == np.float32
        assert thinned.crs == cloud.crs

    def test_what_has_no_mean_is_taken_from_a_member(self):
        """Two splats turned opposite ways averaged to no rotation at all. A colour and a size do have a mean."""
        turned = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [-1, 0, 0, 0]], dtype=np.float32)
        splats = PointCloud(
            x=np.array([0.0, 0.4, 0.9]), y=np.zeros(3), z=np.zeros(3), rotation=turned, normal=turned[:, :3],
            color=np.array([[0, 0, 0], [0.3, 0, 0], [0.6, 0, 0.9]]), scale=np.eye(3), opacity=np.array([0, 0.5, 1]),
        )  # fmt: skip

        thinned = splats.decimate(method="voxel_centroid", voxel_size=1.0)

        assert thinned.rotation.tolist() == [[0, 1, 0, 0]], "that of the member nearest the centre, x = 0.433"
        assert thinned.attributes["normal"].tolist() == [[0, 1, 0]], "a vector nobody described is not averaged either"
        assert thinned.color[0] == pytest.approx([0.3, 0, 0.3])
        assert thinned.scale[0] == pytest.approx([1 / 3] * 3)
        assert thinned.opacity[0] == pytest.approx(0.5)

    def test_one_cube_per_point_changes_nothing(self, cloud):
        """The order of the cloud is kept."""
        thinned = cloud.decimate(method="voxel_centroid", voxel_size=1e-4)

        np.testing.assert_allclose(thinned.to_array(), cloud.to_array())
        assert thinned.classification.tolist() == cloud.classification.tolist()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"method": "poisson"}, "radius must be a positive, finite number; got None"),
        ({"method": "voxel_centroid"}, "positive voxel_size"),
        ({"method": "farthest"}, "needs a target"),
        ({"method": "farthest", "target": -1}, "target must be non-negative; got -1"),
    ],
)
def test_a_method_without_its_own_argument_is_refused(cloud, options, message):
    """The message says which one is missing."""
    with pytest.raises(ValueError, match=message):
        cloud.decimate(**options)
