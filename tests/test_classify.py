"""The classification engine: ground extraction and tree-top detection.

Both run on the GDAL-free core - numpy and scipy alone, no pyramids and no geopandas - and port the two
classifiers that used to live in digital-rivers' ``lidar/classify.py`` (issue #25). ``classify_ground`` keeps the
upstream signature and ASPRS return contract; ``detect_trees`` is reshaped from a pyramids-``Dataset``-in /
``GeoDataFrame``-out form to an array-in / array-out core so it stays inside this package's dependency set.
"""

from __future__ import annotations

import numpy as np
import pytest
from pyproj import CRS

from pointclouds import PointCloud, detect_trees
from pointclouds.classify.ground import ZhangGroundClassifier, classify_ground
from pointclouds.classify.trees import TreeDetector, TreeTops
from pointclouds.geometry import Surface


def _flat_ground_with_one_tall_point() -> PointCloud:
    """A 5x5 grid of ground points at z=0 plus a single z=50 point at (2, 2) - a lone 'building'."""
    gx, gy = np.meshgrid(np.arange(5.0), np.arange(5.0))
    x = np.append(gx.ravel(), 2.0)
    y = np.append(gy.ravel(), 2.0)
    z = np.append(np.zeros(25), 50.0)
    return PointCloud(x=x, y=y, z=z, crs="EPSG:28992")


class TestClassifyGround:
    """Zhang-2003 morphological ground classification."""

    def test_the_tall_point_is_non_ground_and_the_rest_is_ground(self):
        """A point rising far above the morphological opening is non-ground (1); the flat ground is ground (2)."""
        cloud = _flat_ground_with_one_tall_point()

        classes = classify_ground(cloud, cell_size=1.0, window_cells=3, slope_threshold=1.0)

        assert classes.dtype == np.uint8
        assert classes[-1] == 1  # the tall point
        assert (classes[:25] == 2).all()  # every ground point

    @pytest.mark.parametrize("elevation", [-300.0, 0.0, 1500.0])
    def test_the_elevation_of_the_ground_does_not_matter(self, elevation):
        """Only the height above the surface counts, below sea level and in the mountains."""
        cloud = _flat_ground_with_one_tall_point()
        lifted = PointCloud(cloud.x, cloud.y, cloud.z + elevation)

        assert classify_ground(lifted, window_cells=3).tolist() == [2] * 25 + [1]

    def test_flat_terrain_is_entirely_ground(self):
        """With no structure above the surface every point is classified ground."""
        gx, gy = np.meshgrid(np.arange(4.0), np.arange(4.0))
        cloud = PointCloud(x=gx.ravel(), y=gy.ravel(), z=np.zeros(16))

        classes = classify_ground(cloud, cell_size=1.0)

        assert (classes == 2).all()

    def test_the_method_is_reachable_on_the_cloud(self):
        """``PointCloud.classify_ground`` is the same computation as the free function."""
        cloud = _flat_ground_with_one_tall_point()

        from_method = cloud.classify_ground(cell_size=1.0, window_cells=3, slope_threshold=1.0)
        from_function = classify_ground(cloud, cell_size=1.0, window_cells=3, slope_threshold=1.0)

        assert np.array_equal(from_method, from_function)

    def test_an_empty_cloud_classifies_to_an_empty_array(self):
        """No points means no classifications - an empty uint8 array, not an error."""
        empty = PointCloud(x=np.array([]), y=np.array([]), z=np.array([]))

        classes = classify_ground(empty, cell_size=1.0)

        assert classes.dtype == np.uint8
        assert classes.shape == (0,)

    def test_a_cloud_with_no_finite_ground_is_all_non_ground(self):
        """When every z is NaN the min-grid has no finite surface to open, so nothing can be ground."""
        cloud = PointCloud(x=np.arange(4.0), y=np.arange(4.0), z=np.full(4, np.nan))

        classes = classify_ground(cloud, cell_size=1.0)

        assert (classes == 1).all()

    def test_a_classifier_can_be_handed_over_as_the_method(self):
        """Its own settings count, not the arguments meant for a named method."""
        cloud = _flat_ground_with_one_tall_point()
        strict = ZhangGroundClassifier(cell_size=1.0, window_cells=3)

        by_object = cloud.classify_ground(method=strict, cell_size=99.0)

        np.testing.assert_array_equal(by_object, cloud.classify_ground(cell_size=1.0, window_cells=3))
        np.testing.assert_array_equal(classify_ground(cloud, method=strict), by_object)

    def test_as_an_operation_it_attaches_the_classes(self):
        """The points are the same; the classes they had are replaced."""
        cloud = _flat_ground_with_one_tall_point().with_attributes(classification=np.zeros(26))

        out = cloud.apply(ZhangGroundClassifier(window_cells=3))

        np.testing.assert_array_equal(out.classification, cloud.classify_ground(window_cells=3))
        assert set(cloud.classification.tolist()) == {0}
        assert len(out) == len(cloud)

    def test_an_unknown_method_is_refused(self):
        """The message lists the methods there are."""
        cloud = _flat_ground_with_one_tall_point()

        with pytest.raises(ValueError, match=r"method must be one of \['axelsson', 'pmf', 'zhang'\]; got 'csf'"):
            classify_ground(cloud, method="csf")

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"cell_size": 0.0}, "cell_size must be positive"),
            ({"window_cells": 0}, "window_cells must be"),
            ({"slope_threshold": -1.0}, "slope_threshold must be"),
        ],
    )
    def test_invalid_geometry_arguments_are_refused(self, kwargs, match):
        """Each geometry argument is range-checked before any work."""
        cloud = _flat_ground_with_one_tall_point()

        with pytest.raises(ValueError, match=match):
            classify_ground(cloud, **kwargs)


class TestDetectTrees:
    """Popescu & Wynne (2004) variable-window tree-top detection on a canopy height model."""

    def test_the_single_dominant_peak_is_the_only_tree_top(self):
        """One local maximum rising above the height floor is reported; its flanks are not."""
        # A 5x5 CHM with a single 20 m peak at the centre, decaying outward.
        chm = np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 4.0, 6.0, 4.0, 0.0],
                [0.0, 6.0, 20.0, 6.0, 0.0],
                [0.0, 4.0, 6.0, 4.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        )
        transform = (0.0, 1.0, 0.0, 5.0, 0.0, -1.0)  # 1 m cells, origin top-left at (0, 5)

        tops = detect_trees(chm, transform, crs="EPSG:28992", min_height=2.0)

        assert isinstance(tops, TreeTops)
        assert tops.row.tolist() == [2]
        assert tops.col.tolist() == [2]
        assert tops.height.tolist() == [20.0]

    def test_tops_carry_cell_centre_coordinates(self):
        """row/col are turned into x/y at the cell centre via the transform."""
        chm = np.array([[0.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]])
        transform = (100.0, 2.0, 0.0, 206.0, 0.0, -2.0)  # 2 m cells

        tops = detect_trees(chm, transform, min_height=2.0)

        # Centre cell (row 1, col 1): x = 100 + (1 + 0.5)*2 = 103; y = 206 - (1 + 0.5)*2 = 203.
        assert tops.x.tolist() == [103.0]
        assert tops.y.tolist() == [203.0]

    def test_cells_below_the_height_floor_are_never_tops(self):
        """A CHM entirely below ``min_height`` yields no tree tops."""
        chm = np.full((4, 4), 1.0)
        transform = (0.0, 1.0, 0.0, 4.0, 0.0, -1.0)

        tops = detect_trees(chm, transform, min_height=2.0)

        assert tops.height.shape == (0,)

    def test_nodata_cells_are_ignored(self):
        """A NaN in the CHM is not a candidate and does not poison its neighbours' window maximum."""
        chm = np.array([[np.nan, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]])
        transform = (0.0, 1.0, 0.0, 3.0, 0.0, -1.0)

        tops = detect_trees(chm, transform, min_height=2.0)

        assert tops.row.tolist() == [1]
        assert tops.col.tolist() == [1]

    @pytest.mark.parametrize("half", [1, 2, 3])
    def test_a_top_is_the_highest_of_its_whole_window(self, half):
        """The oracle looks at every cell of every window, at the edge of the model too."""
        heights = np.random.default_rng(half).uniform(0, 20, (25, 30))
        detector = TreeDetector(min_height=5.0, radius_fn=lambda height: half)

        tops = detector.detect(Surface(heights, (0.0, 1.0, 0.0, 25.0, 0.0, -1.0), None))

        expected = []
        for row, col in np.ndindex(heights.shape):
            near = [
                heights[r, c]
                for r in range(row - half, row + half + 1)
                for c in range(col - half, col + half + 1)
                if 0 <= r < 25 and 0 <= c < 30
            ]
            if heights[row, col] >= 5.0 and heights[row, col] == max(near):
                expected.append((row, col))
        assert list(zip(tops.row.tolist(), tops.col.tolist(), strict=True)) == expected
        assert len(expected) > 5

    def test_a_custom_radius_function_is_honoured(self):
        """The window half-width rule can be overridden; a wide window merges neighbouring near-equal peaks."""
        chm = np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 10.0, 8.0, 9.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        )
        transform = (0.0, 1.0, 0.0, 3.0, 0.0, -1.0)

        wide = detect_trees(chm, transform, min_height=2.0, radius_fn=lambda h: 5.0)

        # A 5 m half-width window spans the whole row, so only the global max (10 at col 1) survives.
        assert wide.col.tolist() == [1]

    def test_a_surface_is_accepted_in_place_of_the_array_and_transform(self):
        """A gridded `Surface` carries its own transform and CRS, so neither needs repeating."""
        chm = np.array([[0.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]])
        transform = (100.0, 2.0, 0.0, 206.0, 0.0, -2.0)

        from_surface = detect_trees(Surface(chm, transform, CRS.from_epsg(28992)), min_height=2.0)
        from_parts = detect_trees(chm, transform, crs="EPSG:28992", min_height=2.0)

        assert from_surface.row.tolist() == from_parts.row.tolist() == [1]
        assert from_surface.x.tolist() == from_parts.x.tolist() == [103.0]
        assert from_surface.y.tolist() == from_parts.y.tolist() == [203.0]
        assert from_surface.crs == from_parts.crs

    def test_an_explicit_crs_overrides_the_surfaces_own(self):
        """A `crs` argument still wins when a surface is passed."""
        surface = Surface(np.full((2, 2), 5.0), (0.0, 1.0, 0.0, 2.0, 0.0, -1.0), CRS.from_epsg(28992))

        assert detect_trees(surface, crs=4326).crs.to_epsg() == 4326

    def test_an_array_without_a_transform_is_refused(self):
        """A bare array says nothing about where its cells are."""
        with pytest.raises(ValueError, match="transform is required"):
            detect_trees(np.zeros((2, 2)))

    def test_a_non_2d_chm_is_refused(self):
        """The CHM must be a raster; a 1-D array is not one."""
        with pytest.raises(ValueError, match="chm must be a 2-D"):
            detect_trees(np.arange(5.0), (0.0, 1.0, 0.0, 5.0, 0.0, -1.0))
