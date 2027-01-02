"""Core operations on a cloud: filter, decimate, clip, merge and to_grid.

Everything here runs on the GDAL-free core - numpy and scipy alone - and leans on the DoD of issues #5 and #7:
every operation returns a new cloud with all arrays subset in step, decimation is reproducible, merge rejects a
CRS mix, and to_grid reproduces a hand-checked surface under PDAL's aggregate names.
"""

from __future__ import annotations

import numpy as np
import pytest

from pointclouds import PointCloud
from pointclouds.errors import MissingDimensionError, UnknownDimensionError
from pointclouds.geometry import Surface
from pointclouds.ops.filter import AttributeIn


@pytest.fixture
def attributed_cloud() -> PointCloud:
    """A four-point cloud carrying intensity, classification and return number, for alignment checks."""
    return PointCloud(
        x=np.array([0.0, 1.0, 2.0, 3.0]),
        y=np.array([0.0, 0.0, 0.0, 0.0]),
        z=np.array([0.0, 1.0, 2.0, 3.0]),
        intensity=np.array([100, 200, 300, 400], dtype=np.uint16),
        classification=np.array([2, 5, 2, 6], dtype=np.uint8),
        return_number=np.array([1, 1, 2, 2], dtype=np.uint8),
        crs="EPSG:28992",
    )


class TestFilter:
    """Subsetting a cloud by attribute membership and extent."""

    def test_scalar_classification_keeps_matching_points_in_step(self, attributed_cloud):
        """Every array is subset together, so attributes stay aligned with the kept coordinates."""
        ground = attributed_cloud.filter(classification=2)

        assert ground.x.tolist() == [0.0, 2.0]
        assert ground.intensity.tolist() == [100, 300]
        assert ground.return_number.tolist() == [1, 2]

    def test_an_iterable_criterion_is_a_membership_test(self, attributed_cloud):
        """An iterable keeps points whose value is in the set."""
        kept = attributed_cloud.filter(classification=[2, 6])

        assert kept.classification.tolist() == [2, 2, 6]

    @pytest.mark.parametrize(
        "wanted",
        [{2, 6}, frozenset((2, 6)), (v for v in (2, 6)), {2: "ground", 6: "building"}.keys(), np.array([2, 6])],
        ids=["set", "frozenset", "generator", "dict keys", "array"],
    )
    def test_any_iterable_will_do(self, attributed_cloud, wanted):
        """A set or a generator used to be wrapped whole into one object, which matched no point at all."""
        kept = attributed_cloud.filter(classification=wanted)

        assert kept.classification.tolist() == [2, 2, 6]

    def test_intensity_is_a_membership_criterion_too(self, attributed_cloud):
        """intensity filters by membership, exactly like the other attribute criteria."""
        kept = attributed_cloud.filter(intensity=200)

        assert kept.x.tolist() == [1.0]

    def test_a_malformed_bbox_is_refused(self, attributed_cloud):
        """A bbox whose min exceeds its max is refused rather than silently emptied."""
        with pytest.raises(ValueError, match="bbox is inverted"):
            attributed_cloud.filter(bbox=(2.0, 0.0, 1.0, 1.0))

    @pytest.mark.parametrize("operation", ["filter", "clip"])
    def test_an_infinite_edge_leaves_that_side_open(self, attributed_cloud, operation):
        """`inf` is the way to say "everything east of 1"; it must keep working."""
        kept = getattr(attributed_cloud, operation)(bbox=(1.0, -np.inf, np.inf, np.inf))

        assert kept.x.tolist() == [1.0, 2.0, 3.0]

    @pytest.mark.parametrize("operation", ["filter", "clip"])
    def test_a_nan_bbox_is_refused(self, attributed_cloud, operation):
        """A NaN corner is rejected, not answered with a silently empty cloud."""
        with pytest.raises(ValueError, match="must not be NaN"):
            getattr(attributed_cloud, operation)(bbox=(float("nan"), 0.0, 1.0, 1.0))

    @pytest.mark.parametrize("operation", ["filter", "clip"])
    def test_a_bbox_of_the_wrong_length_is_refused(self, attributed_cloud, operation):
        """Three values get the package's own message, not Python's unpacking error."""
        with pytest.raises(ValueError, match=r"bbox must be \(xmin, ymin, xmax, ymax\); got 3 value"):
            getattr(attributed_cloud, operation)(bbox=(0.0, 0.0, 1.0))

    def test_criteria_are_anded_together(self, attributed_cloud):
        """Each criterion narrows the result; here class 2 AND return number 2 leaves one point."""
        kept = attributed_cloud.filter(classification=2, return_number=2)

        assert len(kept) == 1
        assert kept.x.tolist() == [2.0]

    def test_bbox_keeps_points_inside_the_extent(self, attributed_cloud):
        """The bbox criterion is a spatial membership test, edges included."""
        kept = attributed_cloud.filter(bbox=(1.0, -1.0, 2.0, 1.0))

        assert kept.x.tolist() == [1.0, 2.0]

    def test_no_criteria_keeps_everything(self, attributed_cloud):
        """A filter with no criterion is a copy of the whole cloud."""
        assert len(attributed_cloud.filter()) == 4

    def test_an_empty_result_is_a_valid_empty_cloud(self, attributed_cloud):
        """A criterion nothing matches yields an empty cloud, not an error."""
        kept = attributed_cloud.filter(classification=99)

        assert len(kept) == 0
        assert kept.intensity.size == 0

    def test_filtering_on_an_absent_attribute_is_refused(self):
        """A cloud with no classification cannot be filtered on it, and says so."""
        cloud = PointCloud(x=np.zeros(2), y=np.zeros(2), z=np.zeros(2))

        with pytest.raises(ValueError, match="carries no classification"):
            cloud.filter(classification=2)

    def test_filtering_an_empty_selection_stays_empty(self, attributed_cloud):
        """An attribute filter after a selection that matched nothing gives an empty cloud, not an error."""
        nothing = attributed_cloud.clip(bbox=(500.0, 500.0, 600.0, 600.0))

        assert len(nothing.filter(classification=2)) == 0

    def test_filtering_an_empty_window_stays_empty(self, sample_copc):
        """A windowed read that selects no point can still be filtered - the order a viewer applies them in."""
        window = PointCloud.read_file(sample_copc, bbox=(155000.31, 463000.31, 155000.32, 463000.32))

        assert window.count == 0
        assert window.filter(classification=[2]).count == 0

    def test_the_original_is_untouched(self, attributed_cloud):
        """Filtering never mutates in place."""
        attributed_cloud.filter(classification=2)

        assert len(attributed_cloud) == 4


class TestFilterOnAnyDimension:
    """Any column a cloud carries can be a criterion, by value or by range."""

    @pytest.fixture
    def cloud(self) -> PointCloud:
        """Ten points with heights 0 to 9, a return number, a user byte and a fractional extra dimension."""
        ten = np.arange(10)
        return PointCloud(
            ten, ten, ten, return_number=1 + ten % 2, user_data=ten // 5, intensity=100 * ten, amplitude=ten / 10
        )

    def test_a_height_range_with_another_criterion(self, cloud):
        """Both ends of the range are included, and the criteria are ANDed."""
        assert cloud.filter(z=(2, 5), return_number=1).z.tolist() == [2.0, 4.0]

    @pytest.mark.parametrize(
        ("criteria", "expected"),
        [
            ({"user_data": 1}, [5, 6, 7, 8, 9]),
            ({"amplitude": (0.25, 0.5)}, [3, 4, 5]),
            ({"Amplitude": 0.5}, [5]),
            ({"x": [1, 8]}, [1, 8]),
            ({"z": (None, 1.5)}, [0, 1]),
            ({"z": (8, None)}, [8, 9]),
            ({"intensity": (700, None)}, [7, 8, 9]),
            ({"intensity": range(150, 401)}, [2, 3, 4]),
            ({"z": None}, list(range(10))),
        ],
        ids=str,
    )
    def test_by_value_or_by_range(self, cloud, criteria, expected):
        """Whole numbers, fractions, coordinates and extras alike."""
        assert cloud.filter(**criteria).z.tolist() == expected

    def test_a_pair_on_whole_numbers_is_two_values(self, cloud):
        """`classification=(2, 5)` has always meant 2 or 5, and still does."""
        assert cloud.filter(intensity=(200, 500)).z.tolist() == [2.0, 5.0]

    def test_a_masked_point_is_in_no_range(self, cloud):
        """A reprojection can leave `NaN` heights; they do not pass for low or high."""
        cloud.z[3] = np.nan

        assert cloud.filter(z=(None, 4)).x.tolist() == [0.0, 1.0, 2.0, 4.0]

    def test_a_range_can_be_a_single_value(self, cloud):
        """Both ends are included, so equal ends keep that value."""
        assert cloud.filter(z=(4, 4)).x.tolist() == [4.0]

    def test_a_name_that_is_nowhere_is_refused(self, cloud):
        """A typo is reported with what there is; a known dimension that is missing is told apart."""
        with pytest.raises(UnknownDimensionError, match="amplitud'.*'amplitude'"):
            cloud.filter(amplitud=0.5)
        with pytest.raises(MissingDimensionError, match="carries no gps_time"):
            cloud.filter(gps_time=(0, 1))

    @pytest.mark.parametrize("ends", [(5, 2), (float("nan"), 2)], ids=["inverted", "nan"])
    def test_a_range_nothing_can_be_in_is_refused(self, cloud, ends):
        """Better than an empty cloud and no reason."""
        with pytest.raises(ValueError, match="'z' needs low <= high"):
            cloud.filter(z=ends)


class TestApplyAndSelect:
    """The two ways to hand the cloud something other than keywords."""

    def test_select_takes_a_mask_or_indices(self, attributed_cloud):
        """Any NumPy condition selects; indices also decide the order."""
        assert attributed_cloud.select(attributed_cloud.z > 1.0).intensity.tolist() == [300, 400]
        assert attributed_cloud.select(np.array([3, 0])).intensity.tolist() == [400, 100]
        assert attributed_cloud.select([True, False, False, False]).x.tolist() == [0.0]

    def test_a_mask_of_another_length_is_refused(self, attributed_cloud):
        """A mask made for a different cloud cannot be applied by accident."""
        with pytest.raises(IndexError):
            attributed_cloud.select(np.ones(3, dtype=bool))

    def test_apply_runs_operations_only(self, attributed_cloud):
        """A mask given to `apply` is a mistake for `select`."""
        with pytest.raises(TypeError, match="apply needs an operation; got 'filter'"):
            attributed_cloud.apply("filter")

    def test_with_attributes_shares_nothing_with_its_sources(self, attributed_cloud):
        """Neither the cloud nor the array that was attached can be changed through the result."""
        amplitude = np.arange(4.0)

        out = attributed_cloud.with_attributes(amplitude=amplitude, classification=[1, 1, 1, 1])
        out.x[:] = -1
        out.intensity[:] = 0
        out.attributes["amplitude"][:] = -1

        assert attributed_cloud.x.tolist() == [0.0, 1.0, 2.0, 3.0]
        assert attributed_cloud.intensity.tolist() == [100, 200, 300, 400]
        assert attributed_cloud.classification.tolist() == [2, 5, 2, 6]
        assert amplitude.tolist() == [0.0, 1.0, 2.0, 3.0]
        assert out.classification.dtype == np.uint8

    @pytest.mark.parametrize("wrong", [{"intensity": [1, 2]}, {"z": np.zeros(4)}], ids=["length", "coordinate"])
    def test_with_attributes_refuses_what_is_not_an_attribute(self, attributed_cloud, wrong):
        """One value per point, and never a coordinate."""
        with pytest.raises(ValueError, match="expected 4|is a coordinate"):
            attributed_cloud.with_attributes(**wrong)

    def test_a_filter_on_several_values_per_point_is_refused(self):
        """A quaternion is not in or out of a set of numbers."""
        cloud = PointCloud(np.zeros(2), np.zeros(2), np.zeros(2), rotation=np.zeros((2, 4)))
        flat = AttributeIn("rotation", 0)

        with pytest.raises(ValueError, match="cannot filter on 'rotation'"):
            cloud.select(flat)


class TestDecimate:
    """Thinning a cloud, randomly or by voxel."""

    def test_random_target_is_reproducible_under_a_seed(self):
        """The same seed selects the same points."""
        cloud = PointCloud(x=np.arange(10.0), y=np.zeros(10), z=np.arange(10.0))

        first = cloud.decimate(target=4, seed=7)
        second = cloud.decimate(target=4, seed=7)

        assert first.x.tolist() == second.x.tolist()
        assert len(first) == 4

    def test_random_never_returns_more_than_the_cloud_holds(self):
        """A target larger than the cloud is clamped, not padded."""
        cloud = PointCloud(x=np.arange(5.0), y=np.zeros(5), z=np.zeros(5))

        assert len(cloud.decimate(target=99, seed=0)) == 5

    def test_random_fraction_keeps_that_share(self):
        """A fraction is rounded to a point count."""
        cloud = PointCloud(x=np.arange(10.0), y=np.zeros(10), z=np.zeros(10))

        assert len(cloud.decimate(fraction=0.3, seed=0)) == 3

    def test_random_needs_exactly_one_of_target_or_fraction(self):
        """Giving both, or neither, is ambiguous and refused."""
        cloud = PointCloud(x=np.arange(4.0), y=np.zeros(4), z=np.zeros(4))

        with pytest.raises(ValueError, match="exactly one of target or fraction"):
            cloud.decimate(target=2, fraction=0.5)

    def test_a_negative_target_is_refused(self):
        """A target cannot be negative."""
        cloud = PointCloud(x=np.arange(4.0), y=np.zeros(4), z=np.zeros(4))

        with pytest.raises(ValueError, match="target must be non-negative"):
            cloud.decimate(target=-1)

    def test_a_fraction_out_of_range_is_refused(self):
        """A fraction must fall in (0, 1]."""
        cloud = PointCloud(x=np.arange(4.0), y=np.zeros(4), z=np.zeros(4))

        with pytest.raises(ValueError, match=r"fraction must be in \(0, 1\]"):
            cloud.decimate(fraction=1.5)

    def test_voxel_thinning_an_empty_cloud_is_empty(self):
        """Voxel thinning a cloud with no points yields an empty cloud, not an error."""
        empty = PointCloud(x=np.empty(0), y=np.empty(0), z=np.empty(0))

        assert len(empty.decimate(method="voxel", voxel_size=1.0)) == 0

    def test_a_small_positive_fraction_keeps_at_least_one_point(self):
        """A positive fraction over a non-empty cloud never rounds down to zero points."""
        cloud = PointCloud(x=np.arange(2.0), y=np.zeros(2), z=np.zeros(2))

        assert len(cloud.decimate(fraction=0.25, seed=0)) == 1

    def test_voxel_keeps_one_point_per_cube(self):
        """Points sharing a voxel collapse to the first of them, in point order."""
        cloud = PointCloud(x=np.array([0.0, 0.5, 1.0, 1.5]), y=np.zeros(4), z=np.zeros(4))

        thinned = cloud.decimate(method="voxel", voxel_size=1.0)

        assert thinned.x.tolist() == [0.0, 1.0]

    def test_voxel_needs_a_positive_size(self):
        """Voxel thinning without a usable cube size is refused."""
        cloud = PointCloud(x=np.zeros(2), y=np.zeros(2), z=np.zeros(2))

        with pytest.raises(ValueError, match="positive voxel_size"):
            cloud.decimate(method="voxel")

    def test_an_unknown_method_is_refused(self):
        """A name that is no method is refused, and the message lists those there are."""
        cloud = PointCloud(x=np.zeros(2), y=np.zeros(2), z=np.zeros(2))

        with pytest.raises(ValueError, match="unknown decimation method"):
            cloud.decimate(method="systematic")


class TestClip:
    """Keeping the points inside an extent or a polygon."""

    def test_bbox_clip_keeps_inside_points(self):
        """The bbox form is the numpy-only fast path."""
        cloud = PointCloud(x=np.array([0.0, 5.0, 9.0]), y=np.zeros(3), z=np.zeros(3))

        assert cloud.clip(bbox=(4.0, -1.0, 10.0, 1.0)).x.tolist() == [5.0, 9.0]

    def test_polygon_clip_keeps_inside_points(self):
        """A single ring selects by even-odd ray casting, no shapely needed."""
        square = np.array([[1.0, 1.0], [1.0, 3.0], [3.0, 3.0], [3.0, 1.0]])
        cloud = PointCloud(x=np.array([2.0, 0.0, 2.0]), y=np.array([2.0, 0.0, 0.0]), z=np.zeros(3))

        kept = cloud.clip(polygon=square)

        assert kept.x.tolist() == [2.0] and kept.y.tolist() == [2.0]

    def test_a_self_closing_polygon_ring_is_accepted(self):
        """A ring whose first vertex is repeated as the last is treated the same as an open ring."""
        ring = np.array([[1.0, 1.0], [1.0, 3.0], [3.0, 3.0], [3.0, 1.0], [1.0, 1.0]])
        cloud = PointCloud(x=np.array([2.0, 0.0]), y=np.array([2.0, 0.0]), z=np.zeros(2))

        assert cloud.clip(polygon=ring).x.tolist() == [2.0]

    def test_a_concave_polygon_is_handled(self):
        """Ray casting is exact for a concave ring, not just a convex one."""
        arrow = np.array([[0.0, 0.0], [4.0, 2.0], [0.0, 4.0], [1.0, 2.0]])
        cloud = PointCloud(x=np.array([0.5, 3.0]), y=np.array([2.0, 2.0]), z=np.zeros(2))

        # (0.5, 2.0) sits in the notch (outside); (3.0, 2.0) is inside the body.
        assert cloud.clip(polygon=arrow).x.tolist() == [3.0]

    def test_exactly_one_region_is_required(self):
        """Neither, or both, is refused."""
        cloud = PointCloud(x=np.zeros(1), y=np.zeros(1), z=np.zeros(1))

        with pytest.raises(ValueError, match="exactly one of bbox, polygon or circle"):
            cloud.clip()

    def test_a_malformed_polygon_is_refused(self):
        """A ring needs at least three (x, y) vertices."""
        cloud = PointCloud(x=np.zeros(1), y=np.zeros(1), z=np.zeros(1))

        with pytest.raises(ValueError, match="at least 3 vertices"):
            cloud.clip(polygon=np.array([[0.0, 0.0], [1.0, 1.0]]))


class TestClipToAPolygon:
    """Slanted edges, against the side of each edge a point is on."""

    @pytest.mark.parametrize("turn", [1, -1], ids=["counter-clockwise", "clockwise"])
    def test_it_keeps_what_is_left_of_every_edge(self, turn):
        """For a convex ring that is what inside means; which way round it is listed makes no difference."""
        ring = np.array([[10.0, 20.0], [70.0, 5.0], [95.0, 60.0], [40.0, 90.0]]) + [155_000, 463_000]
        rng = np.random.default_rng(2)
        x, y = 155_000 + rng.uniform(0, 100, 2000), 463_000 + rng.uniform(0, 100, 2000)
        cloud = PointCloud(x, y, np.zeros(2000))

        kept = cloud.clip(polygon=ring[::turn])

        ahead = np.roll(ring, -1, axis=0) - ring
        left = [dx * (y - py) - dy * (x - px) > 0 for (px, py), (dx, dy) in zip(ring, ahead, strict=True)]
        assert kept.x.tolist() == x[np.all(left, axis=0)].tolist()
        assert 500 < len(kept) < 1500


class TestClipToACircle:
    """A round plot, as field plots are."""

    def test_it_keeps_what_a_distance_mask_keeps(self):
        """The oracle is the distance written out; points on the edge are in."""
        rng = np.random.default_rng(1)
        x, y = np.append(rng.uniform(0, 100, (2, 500)), [[70.0], [40.0]], axis=1)
        cloud = PointCloud(x, y, rng.uniform(0, 50, 501))

        kept = cloud.clip(circle=(50.0, 40.0, 20.0))

        inside = (x - 50) ** 2 + (y - 40) ** 2 <= 400
        assert kept.x.tolist() == x[inside].tolist()
        assert 0 < len(kept) < 501
        assert (70.0, 40.0) in zip(kept.x, kept.y, strict=True)

    @pytest.mark.parametrize(
        ("circle", "message"),
        [
            ((0, 0), r"circle must be \(x, y, radius\)"),
            ((0, 0, -1), "radius must be"),
            ((0, np.nan, 1), "centre must be"),
        ],
    )
    def test_a_malformed_circle_is_refused(self, circle, message):
        """Three finite numbers, the last positive."""
        cloud = PointCloud(np.zeros(1), np.zeros(1), np.zeros(1))

        with pytest.raises(ValueError, match=message):
            cloud.clip(circle=circle)


class TestMerge:
    """Concatenating clouds into one."""

    def test_merge_concatenates_in_order(self):
        """Every point from every input survives, in input order."""
        a = PointCloud(x=np.zeros(2), y=np.zeros(2), z=np.zeros(2))
        b = PointCloud(x=np.ones(3), y=np.zeros(3), z=np.zeros(3))

        merged = PointCloud.merge([a, b])

        assert merged.x.tolist() == [0.0, 0.0, 1.0, 1.0, 1.0]

    def test_merge_keeps_attributes_aligned(self, attributed_cloud):
        """Attributes present on every cloud are concatenated alongside the coordinates."""
        merged = PointCloud.merge([attributed_cloud, attributed_cloud])

        assert merged.classification.tolist() == [2, 5, 2, 6, 2, 5, 2, 6]
        assert len(merged.intensity) == 8

    def test_merge_refuses_conflicting_crs(self):
        """A CRS mix is a conflict, not something to guess through."""
        a = PointCloud(x=np.zeros(1), y=np.zeros(1), z=np.zeros(1), crs="EPSG:28992")
        b = PointCloud(x=np.zeros(1), y=np.zeros(1), z=np.zeros(1), crs="EPSG:4326")

        with pytest.raises(ValueError, match="conflicting CRSs"):
            PointCloud.merge([a, b])

    def test_merge_refuses_a_partial_attribute(self):
        """An attribute on some clouds but not others would misalign, so it is refused."""
        with_class = PointCloud(
            x=np.zeros(1), y=np.zeros(1), z=np.zeros(1), classification=np.array([2], dtype=np.uint8)
        )
        without = PointCloud(x=np.zeros(1), y=np.zeros(1), z=np.zeros(1))

        with pytest.raises(ValueError, match="present on some clouds but not others"):
            PointCloud.merge([with_class, without])

    def test_merge_of_one_cloud_is_a_copy(self, attributed_cloud):
        """Merging a single cloud is well defined - it is that cloud's points."""
        assert len(PointCloud.merge([attributed_cloud])) == 4

    def test_merge_of_nothing_is_refused(self):
        """There is no cloud to build from an empty sequence."""
        with pytest.raises(ValueError, match="at least one cloud"):
            PointCloud.merge([])

    def test_merge_accepts_an_empty_cloud_alongside_an_attributed_one(self, attributed_cloud):
        """A cloud that filtered to empty is a no-op participant in a merge, not an attribute mismatch."""
        empty = attributed_cloud.filter(classification=99)

        merged = PointCloud.merge([empty, attributed_cloud])

        assert len(merged) == 4
        assert merged.classification.tolist() == [2, 5, 2, 6]

    def test_merge_ignores_a_fresh_empty_clouds_crs(self):
        """A programmatically built empty cloud (CRS None) is a no-op and does not veto on CRS either."""
        empty = PointCloud(x=np.empty(0), y=np.empty(0), z=np.empty(0))
        real = PointCloud(x=np.zeros(2), y=np.zeros(2), z=np.zeros(2), crs="EPSG:28992")

        merged = PointCloud.merge([empty, real])

        assert len(merged) == 2
        assert merged.crs.to_epsg() == 28992

    def test_merge_treats_a_missing_crs_as_a_conflict(self):
        """A cloud with a CRS and one without do not agree, so the merge is refused, not guessed."""
        known = PointCloud(x=np.zeros(1), y=np.zeros(1), z=np.zeros(1), crs="EPSG:28992")
        unknown = PointCloud(x=np.zeros(1), y=np.zeros(1), z=np.zeros(1))

        with pytest.raises(ValueError, match="conflicting CRSs"):
            PointCloud.merge([known, unknown])


@pytest.fixture
def grid_cloud() -> PointCloud:
    """Four points over a 2x2 grid of unit cells, with the SE cell left empty.

    Layout over bounds (0, 0, 2, 2): the NW cell holds z=10 and z=20, the NE cell z=30, the SW cell z=40.
    """
    return PointCloud(
        x=np.array([0.5, 0.5, 1.5, 0.5]),
        y=np.array([1.5, 1.5, 1.5, 0.5]),
        z=np.array([10.0, 20.0, 30.0, 40.0]),
        crs="EPSG:28992",
    )


class TestToGrid:
    """Gridding a cloud to a raster surface under PDAL's aggregate vocabulary."""

    BOUNDS = (0.0, 0.0, 2.0, 2.0)

    def test_mean_matches_a_hand_checked_surface(self, grid_cloud):
        """The NW cell averages 10 and 20; the empty SE cell is nodata."""
        array, _, _ = grid_cloud.to_grid(cell_size=1.0, aggregate="mean", bounds=self.BOUNDS)

        assert array[0].tolist() == [15.0, 30.0]
        assert array[1, 0] == 40.0
        assert np.isnan(array[1, 1])

    def test_transform_and_crs_round_trip(self, grid_cloud):
        """The transform is a GDAL-style affine 6-tuple and the CRS is the cloud's own."""
        _, transform, crs = grid_cloud.to_grid(cell_size=1.0, bounds=self.BOUNDS)

        assert transform == (0.0, 1.0, 0.0, 2.0, 0.0, -1.0)
        assert crs.to_epsg() == 28992

    @pytest.mark.parametrize(
        ("aggregate", "nw_cell"),
        [
            ("min", 10.0),
            ("max", 20.0),
            ("mean", 15.0),
            ("count", 2.0),
            ("stdev", 5.0),
            ("p50", 15.0),
            ("median", 15.0),
        ],
    )
    def test_each_aggregate_reduces_the_nw_cell_correctly(self, grid_cloud, aggregate, nw_cell):
        """Each PDAL name reduces the two NW-cell points to its known value."""
        array, _, _ = grid_cloud.to_grid(cell_size=1.0, aggregate=aggregate, bounds=self.BOUNDS)

        assert array[0, 0] == pytest.approx(nw_cell)

    def test_stdev_is_numerically_stable_for_large_magnitude_z(self):
        """Two-pass variance stays accurate where a sum-of-squares formula would cancel catastrophically."""
        cloud = PointCloud(x=np.array([0.5, 0.5]), y=np.array([0.5, 0.5]), z=np.array([1.0e9, 1.0e9 + 2.0]))

        array, _, _ = cloud.to_grid(cell_size=1.0, aggregate="stdev", bounds=(0.0, 0.0, 1.0, 1.0))

        assert array[0, 0] == pytest.approx(1.0)

    def test_count_fills_empty_cells_with_zero(self, grid_cloud):
        """An empty cell honestly holds zero points, so count writes 0 there rather than nodata."""
        array, _, _ = grid_cloud.to_grid(cell_size=1.0, aggregate="count", bounds=self.BOUNDS)

        assert array[1, 1] == 0.0

    def test_nodata_is_configurable(self, grid_cloud):
        """The empty-cell fill is whatever the caller asks for."""
        array, _, _ = grid_cloud.to_grid(cell_size=1.0, aggregate="mean", bounds=self.BOUNDS, nodata=-9999.0)

        assert array[1, 1] == -9999.0

    def test_idw_weights_the_nearer_point_more(self):
        """With one point near a cell centre and one far, idw leans to the near value."""
        cloud = PointCloud(x=np.array([0.5, 0.9]), y=np.array([0.5, 0.5]), z=np.array([0.0, 100.0]))
        array, _, _ = cloud.to_grid(cell_size=1.0, aggregate="idw", bounds=(0.0, 0.0, 1.0, 1.0))

        # The point at (0.5, 0.5) sits on the centre, so its zero dominates the weighting.
        assert array[0, 0] < 1.0

    def test_default_window_is_bin(self):
        """A single point contributes to exactly one cell by default (bin mode)."""
        cloud = PointCloud(x=np.array([0.5]), y=np.array([0.5]), z=np.array([5.0]))

        array, _, _ = cloud.to_grid(cell_size=1.0, aggregate="count", bounds=(0.0, 0.0, 2.0, 2.0))

        assert array.sum() == 1.0

    def test_radius_mode_mean_averages_every_point_within_radius(self):
        """Radius mode works with a non-count aggregate: both points near the centre average together."""
        cloud = PointCloud(x=np.array([0.5, 0.9]), y=np.array([0.5, 0.9]), z=np.array([10.0, 20.0]))

        array, _, _ = cloud.to_grid(cell_size=1.0, aggregate="mean", mode="radius", bounds=(0.0, 0.0, 1.0, 1.0))

        assert array[0, 0] == pytest.approx(15.0)

    def test_a_nan_z_propagates_through_mean(self):
        """A NaN z-value is not filtered; it propagates into its cell's mean (characterization)."""
        cloud = PointCloud(x=np.array([0.5, 0.5]), y=np.array([0.5, 0.5]), z=np.array([10.0, np.nan]))

        array, _, _ = cloud.to_grid(cell_size=1.0, aggregate="mean", bounds=(0.0, 0.0, 1.0, 1.0))

        assert np.isnan(array[0, 0])

    def test_radius_window_spreads_a_point_to_nearby_cells(self):
        """In radius mode the same point reaches every cell whose centre is within sqrt(2)."""
        cloud = PointCloud(x=np.array([0.5]), y=np.array([0.5]), z=np.array([5.0]))

        array, _, _ = cloud.to_grid(cell_size=1.0, aggregate="count", mode="radius", bounds=(0.0, 0.0, 2.0, 2.0))

        assert array.sum() == 4.0

    def test_bounds_default_to_the_cloud_extent(self, grid_cloud):
        """Omitting bounds grids the cloud's own extent."""
        array, transform, _ = grid_cloud.to_grid(cell_size=1.0)

        assert array.shape[0] >= 1 and array.shape[1] >= 1
        assert transform[1] == 1.0

    def test_a_degenerate_bounds_is_refused(self, grid_cloud):
        """A zero-area extent cannot be gridded."""
        with pytest.raises(ValueError, match="positive-area extent"):
            grid_cloud.to_grid(cell_size=1.0, bounds=(0.0, 0.0, 0.0, 2.0))

    def test_a_flat_default_extent_is_refused(self):
        """A collinear cloud (all points sharing one y) has a zero-area default extent and cannot be gridded."""
        transect = PointCloud(x=np.array([0.0, 1.0, 2.0, 3.0]), y=np.zeros(4), z=np.zeros(4))

        with pytest.raises(ValueError, match="positive-area extent"):
            transect.to_grid(cell_size=1.0)

    def test_a_non_positive_cell_size_is_refused(self, grid_cloud):
        """The pixel edge must be positive."""
        with pytest.raises(ValueError, match="cell_size must be positive"):
            grid_cloud.to_grid(cell_size=0.0, bounds=self.BOUNDS)

    def test_an_unknown_aggregate_is_refused(self, grid_cloud):
        """A name outside the vocabulary is refused with the list of valid ones."""
        with pytest.raises(ValueError, match="unknown aggregate"):
            grid_cloud.to_grid(cell_size=1.0, aggregate="kriging", bounds=self.BOUNDS)

    def test_an_unknown_mode_is_refused(self, grid_cloud):
        """Only bin and radius exist."""
        with pytest.raises(ValueError, match="unknown mode"):
            grid_cloud.to_grid(cell_size=1.0, mode="kriging", bounds=self.BOUNDS)

    def test_a_percentile_out_of_range_is_refused(self, grid_cloud):
        """A p<n> whose n is above 100 is refused."""
        with pytest.raises(ValueError, match="percentile out of range"):
            grid_cloud.to_grid(cell_size=1.0, aggregate="p150", bounds=self.BOUNDS)

    def test_points_on_the_max_edge_land_in_the_last_cell(self):
        """A point exactly on xmax / ymin is kept in the last cell, not dropped (default-bounds data loss)."""
        cloud = PointCloud(x=np.array([0.0, 2.0]), y=np.array([2.0, 0.0]), z=np.array([10.0, 20.0]))

        array, _, _ = cloud.to_grid(cell_size=1.0, aggregate="count")

        assert array.sum() == 2.0
        assert array[0, 0] == 1.0 and array[1, 1] == 1.0

    def test_points_in_the_ceil_rounded_overhang_are_kept(self):
        """When bounds isn't a multiple of cell_size, the last cell accepts points in its physical overhang."""
        cloud = PointCloud(x=np.array([1.0, 10.5]), y=np.array([5.0, 5.0]), z=np.array([1.0, 2.0]))

        array, transform, _ = cloud.to_grid(cell_size=3.0, aggregate="count", bounds=(0.0, 0.0, 10.0, 10.0))

        assert array.sum() == 2.0
        assert transform[1] == 3.0

    def test_percentile_of_an_empty_grid_is_all_nodata(self):
        """A percentile grid with no points in the extent is entirely nodata, not an error."""
        cloud = PointCloud(x=np.array([9.0]), y=np.array([9.0]), z=np.array([1.0]))

        array, _, _ = cloud.to_grid(cell_size=1.0, aggregate="p50", bounds=(0.0, 0.0, 2.0, 2.0))

        assert np.isnan(array).all()

    def test_points_outside_the_bounds_are_dropped(self):
        """In bin mode a point beyond the grid extent contributes to no cell."""
        cloud = PointCloud(x=np.array([0.5, 9.0]), y=np.array([0.5, 9.0]), z=np.array([1.0, 2.0]))

        array, _, _ = cloud.to_grid(cell_size=1.0, aggregate="count", bounds=(0.0, 0.0, 2.0, 2.0))

        assert array.sum() == 1.0


class TestToGridOfAnyDimension:
    """`dimension=` picks the column; the height is only the default."""

    @pytest.mark.parametrize("aggregate", ["mean", "p90", "nn"])
    def test_it_equals_gridding_a_cloud_with_that_column_as_its_height(self, attributed_cloud, aggregate):
        """The rest of the arguments mean what they always did."""
        options = {"cell_size": 1.0, "aggregate": aggregate, "bounds": (0, -1, 4, 1), "nodata": -1.0}
        cloud = attributed_cloud
        lifted = PointCloud(cloud.x, cloud.y, cloud.intensity)

        ours = cloud.to_grid(dimension="intensity", **options)

        np.testing.assert_array_equal(ours.array, lifted.to_grid(**options).array)
        assert not np.array_equal(ours.array, cloud.to_grid(**options).array)

    def test_an_extra_dimension_and_one_that_is_not_there(self, attributed_cloud):
        """Any column of the cloud will do; a name that is none is refused."""
        cloud = attributed_cloud.with_attributes(amplitude=[0.1, 0.2, 0.3, 0.4])

        grid = cloud.to_grid(cell_size=1.0, bounds=(0, -1, 4, 0), dimension="Amplitude").array

        np.testing.assert_allclose(grid, [[0.1, 0.2, 0.3, 0.4]])
        with pytest.raises(UnknownDimensionError, match="elevation"):
            cloud.to_grid(cell_size=1.0, bounds=(0, -1, 4, 0), dimension="elevation")


class TestToGridReturnsASurface:
    """`to_grid` returns a `Surface`, which is still the three-value tuple callers unpack."""

    def test_the_result_is_a_surface_and_a_tuple(self, grid_cloud):
        """The named type and the old shape, at once."""
        result = grid_cloud.to_grid(cell_size=1.0, bounds=(0.0, 0.0, 2.0, 2.0))

        assert isinstance(result, Surface)
        assert isinstance(result, tuple)
        assert len(result) == 3

    def test_the_fields_are_the_three_unpacked_values(self, grid_cloud):
        """`array`, `transform` and `crs` are exactly what unpacking gives."""
        result = grid_cloud.to_grid(cell_size=1.0, bounds=(0.0, 0.0, 2.0, 2.0))
        array, transform, crs = result

        assert result.array is array
        assert result.transform == transform == (0.0, 1.0, 0.0, 2.0, 0.0, -1.0)
        assert result.crs is crs

    def test_the_surface_can_be_sampled_at_the_points_it_was_built_from(self, grid_cloud):
        """Each point reads back the value of its own cell under a `max` grid of one point per cell."""
        cloud = PointCloud(x=np.array([0.5, 1.5]), y=np.array([0.5, 0.5]), z=np.array([10.0, 20.0]))

        surface = cloud.to_grid(cell_size=1.0, aggregate="max", bounds=(0.0, 0.0, 2.0, 1.0))

        assert surface.sample(cloud.x, cloud.y).tolist() == [10.0, 20.0]


class TestToGridInterpolation:
    """The spatial-interpolation aggregates (nn / tin / rbf) evaluate at cell centres, from every point.

    Unlike the block / window aggregates these ignore ``mode`` and draw on all points regardless of cell
    membership, so they fill cells no point lands in (within the triangulation hull, for tin).
    """

    def test_median_is_the_per_cell_median(self):
        """``median`` buckets points by cell and takes each cell's median, like ``p50``."""
        cloud = PointCloud(x=np.array([0.5, 0.5, 0.5]), y=np.array([0.5, 0.5, 0.5]), z=np.array([1.0, 2.0, 9.0]))

        array, _, _ = cloud.to_grid(cell_size=1.0, aggregate="median", bounds=(0.0, 0.0, 1.0, 1.0))

        assert array[0, 0] == pytest.approx(2.0)

    def test_nn_assigns_each_cell_its_nearest_points_z(self):
        """Nearest-neighbour gives every cell centre the z of the closest point, even in an empty cell."""
        cloud = PointCloud(x=np.array([0.1, 1.9]), y=np.array([0.5, 0.5]), z=np.array([10.0, 20.0]))

        array, _, _ = cloud.to_grid(cell_size=1.0, aggregate="nn", bounds=(0.0, 0.0, 2.0, 1.0))

        assert array.tolist() == [[10.0, 20.0]]

    def test_tin_barycentrically_interpolates_inside_the_hull(self):
        """A planar point set is reproduced exactly by linear (barycentric) interpolation at a hull-interior cell."""
        cloud = PointCloud(
            x=np.array([0.0, 4.0, 0.0, 4.0]),
            y=np.array([0.0, 0.0, 4.0, 4.0]),
            z=np.array([0.0, 4.0, 0.0, 4.0]),  # z == x, a plane
        )

        array, _, _ = cloud.to_grid(cell_size=1.0, aggregate="tin", bounds=(0.0, 0.0, 4.0, 4.0))

        # The centre of column j sits at x = j + 0.5, and z == x on the plane.
        assert array[1, 2] == pytest.approx(2.5)

    def test_tin_cells_outside_the_hull_are_nodata(self):
        """Linear interpolation does not extrapolate: a cell centre beyond the convex hull gets nodata."""
        cloud = PointCloud(
            x=np.array([0.0, 1.0, 0.0]),
            y=np.array([0.0, 0.0, 1.0]),
            z=np.array([1.0, 2.0, 3.0]),
        )

        array, _, _ = cloud.to_grid(cell_size=1.0, aggregate="tin", bounds=(0.0, 0.0, 3.0, 1.0))

        assert np.isnan(array[0, 2])

    def test_tin_is_nodata_when_the_points_cannot_be_triangulated(self):
        """Fewer than three non-collinear points cannot form a triangulation, so tin is all nodata, not a crash."""
        cloud = PointCloud(x=np.array([0.0, 1.0]), y=np.array([0.0, 1.0]), z=np.array([1.0, 2.0]))

        array, _, _ = cloud.to_grid(cell_size=1.0, aggregate="tin", bounds=(0.0, 0.0, 2.0, 2.0))

        assert np.isnan(array).all()

    def test_rbf_reproduces_a_plane(self):
        """Exact (smoothing 0) RBF interpolation of a planar field returns the plane at every cell centre."""
        cloud = PointCloud(
            x=np.array([0.0, 4.0, 0.0, 4.0, 2.0]),
            y=np.array([0.0, 0.0, 4.0, 4.0, 2.0]),
            z=np.array([0.0, 8.0, 0.0, 8.0, 4.0]),  # z == 2*x, a plane
        )

        array, _, _ = cloud.to_grid(cell_size=1.0, aggregate="rbf", bounds=(0.0, 0.0, 4.0, 4.0))

        # Column 2's centre is x = 2.5, so the plane z = 2*x = 5.0.
        assert array[2, 2] == pytest.approx(5.0, abs=1e-6)

    def test_rbf_kernel_is_configurable(self):
        """The rbf kernel and smoothing pass through to the interpolator and change the surface."""
        cloud = PointCloud(
            x=np.array([0.0, 4.0, 0.0, 4.0, 2.0]),
            y=np.array([0.0, 0.0, 4.0, 4.0, 2.0]),
            z=np.array([0.0, 8.0, 0.0, 8.0, 4.0]),
        )

        thin_plate, _, _ = cloud.to_grid(cell_size=1.0, aggregate="rbf", bounds=(0.0, 0.0, 4.0, 4.0))
        linear, _, _ = cloud.to_grid(
            cell_size=1.0, aggregate="rbf", bounds=(0.0, 0.0, 4.0, 4.0), rbf_kernel="linear", rbf_smoothing=1.0
        )

        assert np.isfinite(linear).all()
        assert not np.allclose(thin_plate, linear)

    @pytest.mark.parametrize("kernel", ["thin_plate_spline", "linear", "cubic", "quintic"])
    def test_every_documented_rbf_kernel_runs(self, kernel):
        """Each shape-parameter-free kernel the docstring advertises grids without raising (quintic needs ~6+)."""
        rng = np.random.default_rng(0)
        pts = rng.uniform(0.0, 6.0, size=(12, 2))
        cloud = PointCloud(x=pts[:, 0], y=pts[:, 1], z=pts[:, 0] + pts[:, 1])

        array, _, _ = cloud.to_grid(cell_size=1.0, aggregate="rbf", bounds=(0.0, 0.0, 6.0, 6.0), rbf_kernel=kernel)

        assert array.shape == (6, 6)

    def test_an_epsilon_requiring_rbf_kernel_is_refused_by_scipy(self):
        """A kernel needing a shape parameter is not supported (no epsilon kwarg); scipy says so, loudly."""
        cloud = PointCloud(x=np.array([0.0, 4.0, 2.0]), y=np.array([0.0, 0.0, 4.0]), z=np.array([0.0, 8.0, 4.0]))

        with pytest.raises(ValueError, match="epsilon"):
            cloud.to_grid(cell_size=1.0, aggregate="rbf", bounds=(0.0, 0.0, 4.0, 4.0), rbf_kernel="gaussian")

    def test_rbf_on_a_singular_system_is_nodata_not_a_crash(self):
        """Coincident returns (same x/y) make the exact-rbf system singular; that is nodata, not a LinAlgError."""
        # Two returns share (0, 0) - routine in real LAS/LAZ (first/last return of one pulse).
        cloud = PointCloud(
            x=np.array([0.0, 0.0, 4.0, 0.0, 4.0]),
            y=np.array([0.0, 0.0, 0.0, 4.0, 4.0]),
            z=np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        )

        array, _, _ = cloud.to_grid(cell_size=1.0, aggregate="rbf", bounds=(0.0, 0.0, 4.0, 4.0))

        assert np.isnan(array).all()

    def test_interpolation_of_an_empty_cloud_is_all_nodata(self):
        """With no points there is nothing to interpolate from, so every cell is nodata rather than an error."""
        empty = PointCloud(x=np.array([]), y=np.array([]), z=np.array([]))

        for aggregate in ("nn", "tin", "rbf"):
            array, _, _ = empty.to_grid(cell_size=1.0, aggregate=aggregate, bounds=(0.0, 0.0, 2.0, 2.0))
            assert np.isnan(array).all()
