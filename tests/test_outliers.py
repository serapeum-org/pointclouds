"""Isolated points are found, removed or labelled."""

from __future__ import annotations

import numpy as np
import pytest

from pointclouds import PointCloud
from pointclouds.classify.noise import NoiseClassifier
from pointclouds.ops.outliers import RadiusOutlier, StatisticalOutlier

#: Where points were added far from everything: to the side, above, and below.
FAR = [(200.0, 200.0, 5.0), (50.0, 50.0, 90.0), (20.0, 70.0, -60.0)]


@pytest.fixture
def noisy() -> PointCloud:
    """A dense slab of 3000 points, all of them ground, with three far points put in between them."""
    rng = np.random.default_rng(12)
    slab = np.column_stack([rng.uniform(0, 100, (3000, 2)), rng.uniform(0, 5, 3000)])
    xyz = np.insert(slab, [10, 1500, 3000], FAR, axis=0)
    return PointCloud(*xyz.T, classification=np.full(len(xyz), 2), crs="EPSG:28992")


@pytest.mark.parametrize("outlier", [StatisticalOutlier(multiplier=6.0), RadiusOutlier(radius=12.0, min_neighbours=3)])
class TestOutliers:
    """Both ways of telling, on the same cloud."""

    def test_exactly_the_far_points_are_selected(self, noisy, outlier):
        """Not one of the 3000 others, at the edge of the slab or in it."""
        assert noisy.select(outlier).to_array().tolist() == [list(point) for point in FAR]

    def test_turned_around_it_removes_them(self, noisy, outlier):
        """The rest of the cloud is untouched."""
        clean = noisy.select(~outlier)

        assert len(clean) == 3000
        assert clean.z.max() <= 5.0

    def test_as_a_classifier_it_labels_them(self, noisy, outlier):
        """Class 7 for the noise; every other point keeps its class."""
        labelled = noisy.apply(NoiseClassifier(outlier))

        assert labelled.filter(classification=7).to_array().tolist() == [list(point) for point in FAR]
        assert labelled.filter(classification=2).count == 3000


class TestSmallClouds:
    """Fewer points than neighbours asked for."""

    def test_the_statistics_use_the_neighbours_there_are(self):
        """Three points, eight neighbours wanted: two are measured."""
        cloud = PointCloud(np.array([0.0, 1.0, 2.0]), np.zeros(3), np.zeros(3))

        assert len(cloud.select(StatisticalOutlier(k=8, multiplier=0.0))) == 2

    def test_a_single_point_is_judged_by_its_neighbours_only(self):
        """It has none: alone by radius, and nothing to compare by statistics."""
        cloud = PointCloud(np.zeros(1), np.zeros(1), np.zeros(1))

        assert len(cloud.select(RadiusOutlier(1.0))) == 1
        assert len(cloud.select(StatisticalOutlier())) == 0

    def test_exactly_enough_neighbours_is_enough(self):
        """The end of a row of three has one neighbour within reach, the middle two."""
        row = PointCloud(np.array([0.0, 1.0, 2.0]), np.zeros(3), np.zeros(3))

        assert row.select(RadiusOutlier(1.0, min_neighbours=1)).x.tolist() == []
        assert row.select(RadiusOutlier(1.0, min_neighbours=2)).x.tolist() == [0.0, 2.0]
        assert row.select(StatisticalOutlier(k=1, multiplier=0.0)).x.tolist() == []

    def test_points_at_one_place_keep_each_other_company(self):
        """Repeated returns are neighbours at distance zero, not outliers."""
        cloud = PointCloud(np.zeros(3), np.zeros(3), np.zeros(3))

        assert len(cloud.select(RadiusOutlier(1.0, min_neighbours=2))) == 0


def test_a_cloud_without_classes_gets_them():
    """What is not noise is "unclassified", as the ground classifier leaves what is not ground."""
    cloud = PointCloud(np.array([0.0, 0.1, 0.2, 50.0]), np.zeros(4), np.zeros(4))

    assert cloud.apply(NoiseClassifier(RadiusOutlier(1.0))).classification.tolist() == [1, 1, 1, 7]


@pytest.mark.parametrize(
    ("build", "error", "message"),
    [
        (lambda: RadiusOutlier(0.0), ValueError, "radius must be a positive"),
        (lambda: RadiusOutlier(1.0, min_neighbours=0), ValueError, "min_neighbours must be at least 1"),
        (lambda: StatisticalOutlier(k=0), ValueError, "k must be at least 1"),
        (lambda: StatisticalOutlier(multiplier=float("nan")), ValueError, "multiplier must be a finite"),
        (lambda: NoiseClassifier("radius"), TypeError, "needs a selector"),
    ],
)
def test_settings_are_checked(build, error, message):
    """When the object is built, not when it runs."""
    with pytest.raises(error, match=message):
        build()
