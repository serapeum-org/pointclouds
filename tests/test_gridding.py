"""The parts of gridding on their own: aggregates, windows, and the gridder that joins them."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass, replace

import numpy as np
import pytest

from pointclouds import PointCloud
from pointclouds.errors import MissingDimensionError
from pointclouds.geometry import GridGeometry
from pointclouds.ops.aggregate import (
    Aggregator,
    Count,
    Idw,
    Max,
    Mean,
    MergeableReducer,
    Min,
    Percentile,
    Rbf,
    Reducer,
    Stdev,
    Tin,
)
from pointclouds.ops.grid import Gridder
from pointclouds.ops.windows import BinWindow, CellWindow, Contributions, RadiusWindow
from pointclouds.records import PointRecords

#: Every named reducer with the NumPy call that says what it should give for one group.
ORACLES = {
    "count": len,
    "mean": np.mean,
    "min": np.min,
    "max": np.max,
    "stdev": np.std,
    "median": np.median,
    "p90": lambda values: np.percentile(values, 90),
}


#: One of every aggregate and window there is, and a gridder.
PARTS = [BinWindow(), RadiusWindow(2), Gridder(), *(Aggregator.parse(name) for name in sorted(Aggregator._registry))]


@pytest.fixture
def grouped() -> Contributions:
    """200 values in groups 0 to 7 of 9, so group 8 is empty."""
    rng = np.random.default_rng(5)
    return Contributions(rng.integers(0, 8, 200), rng.normal(50, 20, 200), rng.uniform(0.1, 3, 200))


@pytest.fixture
def table() -> PointRecords:
    """300 points over 20 x 20 units with an intensity."""
    rng = np.random.default_rng(6)
    xyz = rng.uniform(0, 20, (3, 300))
    return PointRecords(*xyz, {"intensity": rng.integers(0, 500, 300)}, crs="EPSG:28992")


class TestReducers:
    """A reducer gives one number per group."""

    @pytest.mark.parametrize("name", ORACLES)
    def test_each_group_is_reduced_as_numpy_would(self, grouped, name):
        """The empty group gets `nodata`, except that a count of nothing is zero."""
        reduced = Aggregator.parse(name).reduce(grouped, 9, nodata=-1.0)

        expected = [ORACLES[name](grouped.values[grouped.group == g]) for g in range(8)]
        np.testing.assert_allclose(reduced[:8], expected, rtol=1e-12)
        assert reduced[8] == (0.0 if name == "count" else -1.0)

    def test_a_group_of_one_value_has_a_spread_of_zero(self):
        """It is not an empty group: its deviation is known, and it is none."""
        one = Contributions(np.array([1]), np.array([7.0]))

        assert Stdev().reduce(one, 3, nodata=-1.0).tolist() == [-1.0, 0.0, -1.0]
        assert Mean().reduce(one, 3, nodata=-1.0).tolist() == [-1.0, 7.0, -1.0]

    def test_idw_weighs_by_the_inverse_distance(self, grouped):
        """The nearer value counts for more."""
        reduced = Idw().reduce(grouped, 9)

        members = grouped.group == 3
        expected = np.average(grouped.values[members], weights=1 / grouped.distance[members])
        assert reduced[3] == pytest.approx(expected, rel=1e-12)
        assert np.isnan(reduced[8])

    def test_idw_needs_distances(self, grouped):
        """Groups without a centre, such as the points of a tree, have none."""
        idw, nowhere = Idw(), grouped._replace(distance=None)

        with pytest.raises(ValueError, match="idw weighs by distance"):
            idw.reduce(nowhere, 9)

    @pytest.mark.parametrize("reducer", [Count(), Mean(), Min(), Max(), Idw()], ids=lambda r: type(r).__name__)
    @pytest.mark.parametrize("cut", [0, 1, 77, 200])
    def test_two_parts_give_what_the_whole_gives(self, grouped, reducer, cut):
        """Wherever the points are cut, an empty part included."""
        first, second = (Contributions(*(a[part] for a in grouped)) for part in (slice(cut), slice(cut, None)))

        state = reducer.combine(reducer.partial(first, 9), reducer.partial(second, 9))

        np.testing.assert_allclose(reducer.finalize(state, -1.0), reducer.reduce(grouped, 9, -1.0), rtol=1e-12)

    def test_which_reducers_can_be_fed_in_parts(self):
        """A percentile needs every value at once, and so does this standard deviation."""
        assert not isinstance(Percentile(), MergeableReducer)
        assert not isinstance(Stdev(), MergeableReducer)


class TestParse:
    """Names, percentiles and objects."""

    def test_the_median_is_the_fiftieth_percentile(self):
        """Two names, one object."""
        assert Aggregator.parse("median") == Aggregator.parse("p50") == Percentile(50.0)

    def test_an_object_is_taken_as_it_is(self):
        """Settings meant for names do not touch it."""
        mine = Rbf("cubic", 2.0)

        assert Aggregator.parse(mine, kernel="linear", smoothing=0.0) is mine

    def test_settings_reach_only_the_aggregate_that_has_them(self):
        """`to_grid` passes the rbf settings whatever the aggregate."""
        assert Aggregator.parse("rbf", kernel="linear", smoothing=1.0) == Rbf("linear", 1.0)
        assert Aggregator.parse("tin", kernel="linear", smoothing=1.0) == Tin()

    def test_the_ends_of_the_percentile_range_are_the_extremes(self, grouped):
        """0 and 100 are in it."""
        for name, extreme in (("p0", Min()), ("p100", Max())):
            np.testing.assert_array_equal(Aggregator.parse(name).reduce(grouped, 9), extreme.reduce(grouped, 9))

    @pytest.mark.parametrize("part", PARTS, ids=repr)
    def test_the_parts_are_values(self, part):
        """Equal settings are one dictionary key, and settings do not change once they were checked."""
        assert {part: 1}[replace(part)] == 1
        assert part != "bin"
        with pytest.raises(FrozenInstanceError):
            part.nodata = 0

    @pytest.mark.parametrize("q", [-1.0, 100.5, float("nan")])
    def test_a_percentile_out_of_range_is_refused(self, q):
        """Built directly, it is checked as it is by name."""
        with pytest.raises(ValueError, match="percentile out of range"):
            Percentile(q)

    def test_windows_by_name(self):
        """The radius belongs to one of them."""
        assert CellWindow.parse("bin", radius=5) == BinWindow()
        assert CellWindow.parse("radius") == RadiusWindow(None)

    @pytest.mark.parametrize("radius", [0, -2.0, float("nan")])
    def test_a_radius_that_reaches_nothing_is_refused(self, table, radius):
        """It used to give an empty grid without a word."""
        cloud = PointCloud._from_records(table)

        with pytest.raises(ValueError, match="radius must be a positive, finite number"):
            cloud.to_grid(cell_size=5, mode="radius", radius=radius)


class TestWindows:
    """Which points count towards a cell, against a loop over every cell and point."""

    @pytest.mark.parametrize("window", [BinWindow(), RadiusWindow(2.5), RadiusWindow()], ids=["bin", "2.5", "default"])
    def test_each_cell_gets_its_points_with_their_distances(self, table, window):
        """Cells 3 wide on a grid whose corner is not at zero."""
        table = table.with_coordinates(table.x + 1000, table.y - 500, table.z)
        grid = GridGeometry.from_extent((1002, -497, 1017, -485), 3.0)

        group, values, distance = window.contributions(table, table.z, grid)

        expected = []
        for cell, (cx, cy) in enumerate(zip(*grid.centres(), strict=True)):
            dx, dy = np.abs(table.x - cx), np.abs(table.y - cy)
            reach = getattr(window, "radius", None) or 3 * np.sqrt(2)
            near = np.maximum(dx, dy) < 1.5 if window == BinWindow() else np.hypot(dx, dy) <= reach
            expected += [(cell, z, d) for z, d in zip(table.z[near], np.hypot(dx, dy)[near], strict=True)]
        np.testing.assert_allclose(sorted(zip(group, values, distance, strict=True)), sorted(expected))
        assert len(expected) > 100


class TestGridder:
    """A window, an aggregate and a column make a surface."""

    @pytest.mark.parametrize("window", [BinWindow(), RadiusWindow(3.0)], ids=["bin", "radius"])
    @pytest.mark.parametrize("aggregate", ["max", "mean", "idw", "p25", "nn", "tin"])
    def test_a_column_is_gridded_as_if_it_were_the_height(self, table, aggregate, window):
        """The oracle is the same points with their height replaced by the column."""
        geometry = GridGeometry.from_extent(table.bounds, 4.0)
        lifted = PointRecords(table.x, table.y, table.column("intensity"))

        ours = Gridder(Aggregator.parse(aggregate), window, dimension="Intensity").grid(table, geometry)

        theirs = Gridder(Aggregator.parse(aggregate), window).grid(lifted, geometry)
        np.testing.assert_array_equal(ours.array, theirs.array)
        assert ours.crs == table.crs

    def test_a_column_the_points_do_not_carry_is_named(self, table):
        """An empty table is not asked for it."""
        geometry = GridGeometry.from_extent((0, 0, 20, 20), 10.0)
        gridder = Gridder(dimension="user_data", nodata=-1)

        with pytest.raises(MissingDimensionError, match="user_data"):
            gridder.grid(table, geometry)
        assert (gridder.grid(table.take(slice(0)), geometry).array == -1).all()

    def test_a_vector_column_has_no_single_value_to_grid(self):
        """A quaternion per point is refused."""
        splats = PointRecords(np.zeros(2), np.zeros(2), np.zeros(2), {"rotation": np.zeros((2, 4))})
        geometry = GridGeometry.from_extent((-1, -1, 1, 1), 1.0)

        gridder = Gridder(dimension="rotation")

        with pytest.raises(ValueError, match="cannot grid 'rotation'"):
            gridder.grid(splats, geometry)

    def test_an_aggregate_of_your_own(self, table):
        """One class is all it takes, by object or by name."""

        @dataclass(frozen=True)
        class Spread(Reducer, name="test_spread"):
            def reduce(self, contributions, ngroups, nodata=np.nan):
                spread = Max().reduce(contributions, ngroups) - Min().reduce(contributions, ngroups)
                return np.where(np.isnan(spread), nodata, spread)

        cloud = PointCloud._from_records(table)

        by_object = cloud.to_grid(cell_size=5, aggregate=Spread()).array

        expected = cloud.to_grid(cell_size=5, aggregate="max").array - cloud.to_grid(cell_size=5, aggregate="min").array
        np.testing.assert_array_equal(by_object, expected)
        np.testing.assert_array_equal(cloud.to_grid(cell_size=5, aggregate="test_spread").array, expected)
        beside = cloud.to_grid(cell_size=5, aggregate="test_spread", bounds=(-10, 0, 0, 5), nodata=-9999)
        assert beside.array.tolist() == [[-9999.0, -9999.0]], "an empty cell holds nodata, not a difference of two"


class TestGridChunks:
    """A grid built part by part."""

    @pytest.mark.parametrize("window", [BinWindow(), RadiusWindow(3.0)], ids=["bin", "radius"])
    @pytest.mark.parametrize("size", [1, 70, 1000])
    @pytest.mark.parametrize("name", ["count", "min", "max", "mean", "idw"])
    def test_it_equals_the_grid_of_the_whole(self, table, name, size, window):
        """Bit for bit where the order of the points cannot matter, and to 1e-12 where sums are involved."""
        geometry = GridGeometry.from_extent(table.bounds, 3.0)
        gridder = Gridder(Aggregator.parse(name), window, nodata=-1.0, dimension="intensity")

        chunked = gridder.grid_chunks(table.chunks(size), geometry)

        whole = gridder.grid(table, geometry)
        if name in ("count", "min", "max"):
            np.testing.assert_array_equal(chunked.array, whole.array)
        else:
            np.testing.assert_allclose(chunked.array, whole.array, rtol=1e-12)
        assert chunked[1:] == whole[1:]

    def test_a_file_is_gridded_without_loading_it(self, sample_laz):
        """The header gives the extent, the reader the chunks."""
        lazy = PointCloud.read_file(sample_laz)
        geometry = GridGeometry.from_extent(lazy.bounds, 50.0)
        chunks = (chunk.records for chunk in PointCloud.iter_chunks(sample_laz, points_per_iteration=100))

        surface = Gridder(Max()).grid_chunks(chunks, geometry)

        assert not lazy.loaded
        np.testing.assert_array_equal(surface.array, lazy.to_grid(cell_size=50.0, aggregate="max").array)

    @pytest.mark.parametrize("aggregator", [Percentile(), Stdev(), Tin()], ids=lambda a: type(a).__name__)
    def test_an_aggregate_that_needs_everything_is_refused(self, table, aggregator):
        """Before a chunk is read."""
        geometry = GridGeometry.from_extent(table.bounds, 3.0)

        gridder, never_read = Gridder(aggregator), iter([None])

        with pytest.raises(ValueError, match="needs all the points at once"):
            gridder.grid_chunks(never_read, geometry)
        assert list(never_read) == [None]

    def test_chunks_in_two_systems_are_refused(self, table):
        """Their coordinates do not belong on one grid."""
        geometry = GridGeometry.from_extent(table.bounds, 3.0)
        other = table.with_coordinates(table.x, table.y, table.z, crs="EPSG:32631")

        with pytest.raises(ValueError, match="not in one CRS"):
            Gridder().grid_chunks([table, other], geometry)

    def test_no_chunk_gives_an_empty_grid(self):
        """An empty source is no error."""
        geometry = GridGeometry.from_extent((0, 0, 2, 2), 1.0)

        assert (Gridder(nodata=-1).grid_chunks([], geometry).array == -1).all()
