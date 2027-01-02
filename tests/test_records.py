"""`PointRecords`: the point table that owns alignment, absence, emptiness and the CRS."""

from __future__ import annotations

from types import SimpleNamespace

import laspy
import numpy as np
import pytest
from pyproj import CRS

from pointclouds.errors import MissingDimensionError, UnknownDimensionError
from pointclouds.geometry import BBox
from pointclouds.index import SpatialIndex
from pointclouds.records import PointRecords
from pointclouds.schema import STANDARD


@pytest.fixture
def records() -> PointRecords:
    """Four points with two standard attributes, a scalar extra and a vector extra, in RD New."""
    return PointRecords(
        x=np.array([0.0, 1.0, 2.0, 3.0]),
        y=np.array([10.0, 11.0, 12.0, 13.0]),
        z=np.array([5.0, 6.0, 7.0, 8.0]),
        attributes={
            "classification": np.array([2, 5, 2, 6]),
            "intensity": np.array([100, 200, 300, 400]),
            "amplitude": np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float32),
            "normal": np.arange(12, dtype=np.float32).reshape(4, 3),
        },
        crs="EPSG:28992",
    )


def _las(**dimensions) -> laspy.LasData:
    """A point-format-6 `LasData` of two points, with the given dimensions set."""
    header = laspy.LasHeader(version="1.4", point_format=6)
    for name, values in dimensions.items():
        if name not in {"classification", "intensity", "gps_time"}:
            dtype = np.asarray(values).dtype
            header.add_extra_dim(laspy.ExtraBytesParams(name=name, type=dtype))
    las = laspy.LasData(header)
    las.x, las.y, las.z = np.array([1.0, 2.0]), np.array([3.0, 4.0]), np.array([5.0, 6.0])
    for name, values in dimensions.items():
        setattr(las, name, values)
    return las


class TestConstruction:
    """What a table accepts, casts, skips and refuses."""

    def test_coordinates_are_float64(self):
        """Whatever numeric type comes in, the coordinates are stored as doubles."""
        table = PointRecords([1, 2], [3, 4], np.array([5, 6], dtype=np.float32))

        assert table.x.dtype == table.y.dtype == table.z.dtype == np.float64

    def test_a_standard_attribute_is_cast_and_an_extra_keeps_its_dtype(self, records):
        """`classification` becomes uint8; `amplitude` stays float32."""
        assert records.column("classification").dtype == np.uint8
        assert records.column("intensity").dtype == np.uint16
        assert records.column("amplitude").dtype == np.float32

    def test_cast_false_leaves_every_dtype_alone(self):
        """A writer can ask for the values exactly as given."""
        table = PointRecords(np.zeros(1), np.zeros(1), np.zeros(1), {"classification": np.array([300])}, cast=False)

        assert table.column("classification").tolist() == [300]

    def test_names_are_lower_cased(self):
        """`Intensity` and `intensity` are one column."""
        table = PointRecords(np.zeros(1), np.zeros(1), np.zeros(1), {"Intensity": [7]})

        assert table.names == ("x", "y", "z", "intensity")

    def test_none_and_zero_length_attributes_are_absent_when_there_are_points(self):
        """Neither a `None` nor a zero-length array becomes a column of a table that has points."""
        table = PointRecords(
            np.zeros(2), np.zeros(2), np.zeros(2), {"red": None, "nir": np.empty(0), "normal": np.empty((0, 3))}
        )

        assert table.names == ("x", "y", "z")

    def test_an_empty_table_keeps_the_columns_it_is_given(self):
        """With no points every array is zero-length, so each one given is a column, with its dtype."""
        table = PointRecords(np.empty(0), np.empty(0), np.empty(0), {"classification": np.empty(0), "red": None})

        assert len(table) == 0
        assert table.names == ("x", "y", "z", "classification")
        assert table.column("classification").dtype == np.uint8

    def test_coordinate_arrays_must_share_a_length(self):
        """Three coordinate arrays, one length."""
        with pytest.raises(ValueError, match="x/y/z must share a length; got 2, 3, 2"):
            PointRecords(np.zeros(2), np.zeros(3), np.zeros(2))

    @pytest.mark.parametrize(
        ("values", "count"),
        [(np.zeros(3), 3), (np.zeros((3, 2)), 3), (np.float64(1.0), 1)],
        ids=["1-D", "vector", "0-d"],
    )
    def test_an_attribute_must_have_one_row_per_point(self, values, count):
        """A wrong length is named, on the point axis - also for a vector column and for a scalar."""
        with pytest.raises(ValueError, match=f"amplitude has length {count}, expected 0 or 2"):
            PointRecords(np.zeros(2), np.zeros(2), np.zeros(2), {"amplitude": values})

    def test_a_scalar_on_a_single_point_is_a_one_row_column(self):
        """One point, one value: stored as a column, so the table can still be subset."""
        point = PointRecords(np.zeros(1), np.zeros(1), np.zeros(1), {"amplitude": np.float64(4.0)})
        point = point.with_columns(intensity=7)

        assert point.column("amplitude").shape == point.column("intensity").shape == (1,)
        assert len(point.take(np.array([False]))) == 0

    def test_an_empty_table_refuses_an_attribute_with_rows(self):
        """Zero points cannot carry a three-row column."""
        with pytest.raises(ValueError, match="intensity has length 3, expected 0 or 0"):
            PointRecords(np.empty(0), np.empty(0), np.empty(0), {"intensity": np.zeros(3)})

    @pytest.mark.parametrize("crs", ["EPSG:28992", 28992, CRS.from_epsg(28992)])
    def test_the_crs_is_coerced(self, crs):
        """A string, an integer code and a `CRS` all end up a `CRS`."""
        assert PointRecords(np.zeros(1), np.zeros(1), np.zeros(1), crs=crs).crs == CRS.from_epsg(28992)

    def test_no_crs_is_none(self):
        """An unknown SRS stays unknown."""
        assert PointRecords(np.zeros(1), np.zeros(1), np.zeros(1)).crs is None


class TestWhatItHolds:
    """Length, membership, names and the read-only attribute mapping."""

    def test_len_names_and_repr(self, records):
        """The table reports its size, its columns and itself."""
        assert len(records) == 4
        assert records.names == ("x", "y", "z", "classification", "intensity", "amplitude", "normal")
        assert repr(records).startswith("PointRecords(count=4, columns=['x', 'y', 'z', 'classification'")
        assert "EPSG:28992" in repr(records)

    def test_membership_ignores_case_and_counts_coordinates(self, records):
        """`in` answers for any column, coordinates included."""
        assert "X" in records
        assert "Classification" in records
        assert "red" not in records
        assert 7 not in records

    def test_the_attribute_mapping_is_read_only_but_shares_its_arrays(self, records):
        """The mapping cannot be edited; the arrays in it are the table's own."""
        with pytest.raises(TypeError):
            records.attributes["red"] = np.zeros(4)

        records.attributes["intensity"][0] = 999

        assert records.column("intensity")[0] == 999

    def test_bounds_are_a_bbox_of_the_points(self, records):
        """The 2-D extent."""
        assert records.bounds == BBox(0.0, 10.0, 3.0, 13.0)

    def test_an_empty_table_has_no_bounds(self):
        """No points, no extent."""
        with pytest.raises(ValueError, match="no bounds"):
            PointRecords(np.empty(0), np.empty(0), np.empty(0)).bounds  # noqa: B018


class TestColumnAndGet:
    """Reading one column, strictly or leniently."""

    def test_column_returns_the_tables_own_array(self, records):
        """No copy is made."""
        assert records.column("X") is records.x
        assert records.column("Intensity") is records.attributes["intensity"]

    def test_a_standard_dimension_the_table_lacks_is_missing(self, records):
        """`red` is a real dimension; this table just has none."""
        with pytest.raises(MissingDimensionError, match="carries no red data"):
            records.column("red")

    def test_an_unheard_of_name_is_unknown(self, records):
        """A name that is neither a column nor a standard dimension is a typo."""
        with pytest.raises(UnknownDimensionError, match="unknown dimension 'elevation'"):
            records.column("elevation")

    def test_get_returns_a_typed_placeholder_for_an_absent_column(self, records):
        """Absent reads as empty, in the dimension's dtype; an unknown name reads as empty float64."""
        assert records.get("red").size == 0
        assert records.get("red").dtype == np.uint16
        assert records.get("elevation").dtype == np.float64
        assert records.get("classification") is records.column("classification")


class TestTake:
    """Subsetting keeps every array in step."""

    def test_a_mask_selects_the_same_rows_everywhere(self, records):
        """One mask, applied to coordinates, scalars and the vector column alike."""
        kept = records.take(np.array([True, False, True, False]))

        assert kept.x.tolist() == [0.0, 2.0]
        assert kept.column("classification").tolist() == [2, 2]
        assert kept.column("amplitude").tolist() == [0.5, 2.5]
        assert kept.column("normal").tolist() == [[0.0, 1.0, 2.0], [6.0, 7.0, 8.0]]
        assert kept.crs == records.crs

    def test_an_index_array_may_reorder(self, records):
        """Indices are honoured in the order given."""
        kept = records.take(np.array([3, 0]))

        assert kept.z.tolist() == [8.0, 5.0]
        assert kept.column("intensity").tolist() == [400, 100]

    def test_a_slice_is_accepted(self, records):
        """A slice selects a run of points."""
        assert records.take(slice(1, 3)).x.tolist() == [1.0, 2.0]

    def test_selecting_nothing_keeps_the_columns_and_their_dtypes(self, records):
        """Zero rows, every column still there - the rule that lets the next operation run."""
        nothing = records.take(np.zeros(4, dtype=bool))

        assert len(nothing) == 0
        assert nothing.names == records.names
        assert nothing.column("classification").dtype == np.uint8
        assert nothing.column("normal").shape == (0, 3)

    def test_the_original_is_untouched(self, records):
        """`take` returns a new table."""
        records.take(np.array([0]))

        assert len(records) == 4


class TestSelectAndWith:
    """Choosing columns, adding columns, replacing coordinates."""

    def test_select_keeps_the_named_attributes_in_the_order_asked(self, records):
        """Coordinates always stay; attributes follow the request."""
        assert records.select(["Intensity", "classification"]).names == ("x", "y", "z", "intensity", "classification")

    def test_select_ignores_names_the_table_lacks_and_listed_coordinates(self, records):
        """Asking for an absent attribute, or for `x`, is harmless."""
        assert records.select(["x", "red", "amplitude"]).names == ("x", "y", "z", "amplitude")

    def test_select_of_nothing_keeps_only_the_coordinates(self, records):
        """An empty request drops every attribute."""
        assert records.select([]).names == ("x", "y", "z")

    def test_with_columns_adds_and_casts(self, records):
        """A new column goes last and a standard one is cast."""
        added = records.with_columns(return_number=[1, 1, 2, 2])

        assert added.names[-1] == "return_number"
        assert added.column("return_number").dtype == np.uint8
        assert "return_number" not in records

    def test_with_columns_replaces_in_place(self, records):
        """An existing column keeps its position and gets the new values."""
        replaced = records.with_columns(classification=[1, 1, 1, 1])

        assert replaced.names == records.names
        assert replaced.column("classification").tolist() == [1, 1, 1, 1]
        assert records.column("classification").tolist() == [2, 5, 2, 6]

    def test_with_columns_refuses_a_wrong_length(self, records):
        """A column must have one row per point."""
        with pytest.raises(ValueError, match="red has length 2, expected 4"):
            records.with_columns(red=[1, 2])

    def test_with_columns_refuses_a_coordinate(self, records):
        """Coordinates are replaced through `with_coordinates`."""
        with pytest.raises(ValueError, match="is a coordinate, not an attribute"):
            records.with_columns(z=np.zeros(4))

    def test_with_coordinates_keeps_the_attributes(self, records):
        """The points are the same points; only where they are changes."""
        moved = records.with_coordinates(records.x + 100, records.y, records.z, crs="EPSG:32631")

        assert moved.x.tolist() == [100.0, 101.0, 102.0, 103.0]
        assert moved.column("intensity") is records.column("intensity")
        assert moved.crs.to_epsg() == 32631

    def test_the_crs_stays_unless_another_is_given(self, records):
        """Forgetting the argument must not lose the CRS; saying `None` clears it."""
        assert records.with_coordinates(records.x, records.y, records.z).crs == records.crs
        assert records.with_coordinates(records.x, records.y, records.z, crs=None).crs is None

    def test_with_coordinates_refuses_a_different_point_count(self, records):
        """A transform cannot change how many points there are."""
        with pytest.raises(ValueError, match="new coordinates must have 4 values each"):
            records.with_coordinates(np.zeros(3), np.zeros(3), np.zeros(3))

    def test_copy_owns_its_arrays(self, records):
        """A copy shares nothing with its source."""
        duplicate = records.copy()
        duplicate.x[0] = -1.0
        duplicate.column("normal")[0, 0] = -1.0

        assert records.x[0] == 0.0
        assert records.column("normal")[0, 0] == 0.0
        assert duplicate.crs == records.crs


class TestChunks:
    """Walking a table in pieces."""

    def test_pieces_cover_every_point_once_in_order(self, records):
        """Three then one."""
        pieces = list(records.chunks(3))

        assert [len(piece) for piece in pieces] == [3, 1]
        assert np.concatenate([piece.x for piece in pieces]).tolist() == records.x.tolist()
        assert all(piece.names == records.names for piece in pieces)

    def test_single_point_pieces_are_allowed(self, records):
        """One is the smallest size there is."""
        assert [piece.x.tolist() for piece in records.chunks(1)] == [[0.0], [1.0], [2.0], [3.0]]

    def test_an_empty_table_yields_nothing(self):
        """No points, no pieces."""
        assert list(PointRecords(np.empty(0), np.empty(0), np.empty(0)).chunks(5)) == []

    @pytest.mark.parametrize("size", [0, -3])
    def test_a_non_positive_size_is_refused(self, records, size):
        """A piece has at least one point."""
        with pytest.raises(ValueError, match="size must be positive"):
            list(records.chunks(size))


class TestConcatenate:
    """Joining tables."""

    def test_points_and_attributes_are_joined_in_order(self, records):
        """Part one's rows, then part two's."""
        joined = PointRecords.concatenate([records.take(slice(0, 2)), records.take(slice(2, 4))])

        assert joined.x.tolist() == records.x.tolist()
        assert joined.column("intensity").tolist() == records.column("intensity").tolist()
        assert joined.column("normal").shape == (4, 3)
        assert joined.crs == records.crs

    def test_standard_attributes_come_first_then_extras_by_name(self):
        """The result lists dimensions in the package's order, whatever order the parts held them in."""
        part = PointRecords(np.zeros(1), np.zeros(1), np.zeros(1), {"zeta": [1.0], "red": [5], "intensity": [9]})

        assert PointRecords.concatenate([part, part]).names == ("x", "y", "z", "intensity", "red", "zeta")

    def test_an_empty_part_is_a_no_op_participant(self, records):
        """It adds no rows and cannot cause a conflict, whatever columns or CRS it has."""
        bare_and_empty = PointRecords(np.empty(0), np.empty(0), np.empty(0), crs="EPSG:4326")

        joined = PointRecords.concatenate([bare_and_empty, records])

        assert len(joined) == 4
        assert set(joined.names) == set(records.names)
        assert joined.crs == records.crs

    def test_an_attribute_on_only_some_parts_is_refused(self, records):
        """Mixing a part that has `intensity` with one that does not would misalign the column."""
        bare = PointRecords(np.zeros(1), np.zeros(1), np.zeros(1), crs="EPSG:28992")

        with pytest.raises(MissingDimensionError, match="'intensity' is present on some clouds but not others"):
            PointRecords.concatenate([records, bare])

    def test_conflicting_crs_is_refused(self, records):
        """Two different CRSs cannot share a table."""
        other = records.with_coordinates(records.x, records.y, records.z, crs="EPSG:4326")

        with pytest.raises(ValueError, match="conflicting CRSs"):
            PointRecords.concatenate([records, other])

    def test_a_missing_crs_conflicts_with_a_present_one(self, records):
        """`None` is not a wildcard."""
        other = records.with_coordinates(records.x, records.y, records.z, crs=None)

        with pytest.raises(ValueError, match="conflicting CRSs: {EPSG:28992, None}"):
            PointRecords.concatenate([records, other])

    def test_no_parts_is_refused(self):
        """There is nothing to join."""
        with pytest.raises(ValueError, match="needs at least one cloud"):
            PointRecords.concatenate([])

    def test_all_empty_parts_give_an_empty_table_with_the_first_parts_columns(self, records):
        """Nothing carries points, so the result has none - but it is still a table with columns."""
        empty = records.take(np.zeros(4, dtype=bool))

        joined = PointRecords.concatenate([empty, empty.select([])])

        assert len(joined) == 0
        assert joined.names == records.names
        assert joined.crs == records.crs

    def test_empty_parts_in_two_systems_are_no_conflict(self, records):
        """There is nothing in either, so the result is in neither."""
        empty = records.take(slice(0))

        assert PointRecords.concatenate([empty, empty.with_crs(4326)]).crs is None
        assert PointRecords.concatenate([empty.with_crs(None), empty]).crs is None

    def test_one_part_gives_an_equal_table(self, records):
        """Joining a single table reproduces it."""
        joined = PointRecords.concatenate([records])

        assert joined.x.tolist() == records.x.tolist()
        assert set(joined.names) == set(records.names)


class TestStack:
    """Columns side by side."""

    def test_the_default_is_xyz(self, records):
        """Three coordinate columns."""
        assert records.stack().shape == (4, 3)
        assert records.stack()[1].tolist() == [1.0, 11.0, 6.0]

    def test_names_are_case_insensitive_and_ordered(self, records):
        """The columns come back in the order asked."""
        assert records.stack(("Intensity", "Z"))[0].tolist() == [100.0, 5.0]

    def test_an_unknown_name_is_refused(self, records):
        """A typo is an unknown dimension."""
        with pytest.raises(UnknownDimensionError, match="unknown dimension 'elevation'"):
            records.stack(("x", "elevation"))

    def test_a_standard_dimension_the_table_lacks_is_refused(self, records):
        """Stacking an absent attribute cannot produce a rectangular array."""
        with pytest.raises(MissingDimensionError, match=r"cannot stack dimension\(s\) \['red'\]"):
            records.stack(("x", "red"))

    def test_a_vector_column_is_refused(self, records):
        """A three-wide column has no single place in the stack."""
        with pytest.raises(ValueError, match="not a single per-point scalar column"):
            records.stack(("x", "normal"))

    def test_an_empty_table_stacks_to_zero_rows(self, records):
        """No points gives a `(0, k)` array, not an error."""
        nothing = records.take(np.zeros(4, dtype=bool))

        assert nothing.stack(("x", "y", "intensity")).shape == (0, 3)

    def test_no_names_gives_zero_columns(self, records):
        """Nothing asked for, nothing stacked."""
        assert records.stack(()).shape == (4, 0)


class TestDetachedFrom:
    """A table that shares no memory with another."""

    def test_a_view_counts_as_shared(self, records):
        """A slice is another array over the same memory, and an edit goes through it."""
        own = records.take(slice(0, 2)).detached_from(records)

        own.x[:] = -1.0

        assert records.x.min() >= 0
        assert not any(np.shares_memory(own.column(n), records.column(m)) for n in own.names for m in records.names)

    def test_what_is_not_shared_is_not_copied(self, records):
        """A selection by mask is new already."""
        taken = records.take(records.x >= 0)

        assert taken.detached_from(records).x is taken.x


class TestIndex:
    """The cached spatial index."""

    def test_the_index_is_built_once_per_dimensionality(self, records):
        """Asking twice returns the same object; 2-D and 3-D are separate."""
        assert isinstance(records.index(), SpatialIndex)
        assert records.index() is records.index(2)
        assert records.index(3) is records.index(3)
        assert records.index(3) is not records.index(2)
        assert (records.index(2).dims, records.index(3).dims) == (2, 3)

    @pytest.mark.parametrize("dims", [2, 3])
    def test_an_edit_in_place_is_noticed(self, records, dims):
        """Shifting the points and asking again must not find them where they used to be."""
        before = records.index(dims)

        records.x[:] += 100.0
        after = records.index(dims)

        distance, _ = after.nearest(after.coordinates)
        np.testing.assert_array_equal(after.coordinates[:, 0], records.x)
        assert after is not before
        assert distance.max() == 0.0
        assert records.index(dims) is after, "with nothing changed since, the tree is kept"

    def test_the_index_is_over_this_tables_points(self, records):
        """The nearest point to a table point is that point."""
        _, nearest = records.index().nearest(np.column_stack([records.x, records.y]))

        assert nearest.tolist() == [0, 1, 2, 3]

    def test_a_derived_table_gets_its_own_index(self, records):
        """A subset must not answer from its parent's tree."""
        subset = records.take(np.array([2, 3]))

        assert subset.index() is not records.index()
        assert len(subset.index()) == 2

    def test_an_unsupported_dimensionality_is_refused(self, records):
        """Points have two or three coordinates."""
        with pytest.raises(ValueError, match="dims must be 2 or 3"):
            records.index(4)


class TestOutsideDataKeepsItsValues:
    """A standard dimension gets its own type when that holds every value, and stays as it came otherwise."""

    @pytest.mark.parametrize(
        ("given", "expected"),
        [
            (np.array([0.0, 65_535.0]), "u2"),
            (np.array([1, 2], np.int64), "u2"),
            (np.array([True, False]), "u2"),
            (np.array([0.0, 65_536.0]), "f8"),
            (np.array([-1, 5], np.int16), "i2"),
            (np.array([0.5, 1.0], np.float32), "f4"),
            (np.array([np.inf, 1.0]), "f8"),
        ],
        ids=["whole", "wide type", "bool", "too large", "negative", "fraction", "infinite"],
    )
    def test_from_an_array(self, given, expected):
        """Where a caller has the array and not the choice of its type."""
        array = np.zeros(2, dtype=[("X", "f8"), ("Y", "f8"), ("Z", "f8"), ("Intensity", given.dtype)])
        array["Intensity"] = given

        column = PointRecords.from_structured(array).column("intensity")

        assert column.dtype == np.dtype(expected)
        np.testing.assert_array_equal(column, given)

    def test_the_constructor_still_casts(self):
        """There the caller made the array, and asks for the dimension by name."""
        given = {"x": [0.0], "y": [0.0], "z": [0.0], "intensity": [3.7]}

        assert PointRecords([0.0], [0.0], [0.0], {"intensity": [3.7]}).column("intensity").tolist() == [3]
        assert PointRecords.from_mapping(given).column("intensity").tolist() == [3]
        assert PointRecords.from_mapping(given, cast=False).column("intensity").tolist() == [3.7]


class TestFromLaspy:
    """Reading a laspy record source."""

    def test_only_declared_dimensions_are_read(self):
        """Point format 6 has no colour, so `red` is not a column - not an empty one."""
        table = PointRecords.from_laspy(_las(classification=[5, 6]), ("classification", "red"))

        assert table.names == ("x", "y", "z", "classification")
        assert table.column("classification").tolist() == [5, 6]

    def test_none_reads_every_standard_dimension_the_format_declares(self):
        """The default takes all of them."""
        table = PointRecords.from_laspy(_las())

        assert {"intensity", "classification", "gps_time", "return_number"} <= set(table.names)
        assert "red" not in table

    def test_coordinates_are_always_read(self):
        """A table needs them even when only an attribute is asked for."""
        table = PointRecords.from_laspy(_las(), ("intensity",))

        assert table.x.tolist() == [1.0, 2.0]
        assert table.names == ("x", "y", "z", "intensity")

    def test_extras_are_read_on_request_with_their_own_dtype(self):
        """An `ExtraBytes` dimension comes along only when asked for."""
        las = _las(amplitude=np.array([1.5, 2.5], dtype=np.float32))

        without = PointRecords.from_laspy(las)
        with_extras = PointRecords.from_laspy(las, extras=True)

        assert "amplitude" not in without
        assert with_extras.column("amplitude").tolist() == [1.5, 2.5]
        assert with_extras.column("amplitude").dtype == np.float32

    def test_coordinates_need_not_be_declared(self):
        """laspy gives scaled ones whatever the format lists; taken for absent, a file would read as empty."""
        bare = SimpleNamespace(point_format=SimpleNamespace(dimension_names=()), x=[1.0], y=[2.0], z=[3.0])

        assert PointRecords.from_laspy(bare, extras=True).stack().tolist() == [[1.0, 2.0, 3.0]]

    def test_an_extra_cannot_take_the_place_of_a_standard_dimension(self):
        """A file with an extra dimension called like one would otherwise overwrite it."""
        names = ("X", "Y", "Z", "gps_time", "Amplitude")
        fmt = SimpleNamespace(dimension_names=names, extra_dimension_names=("gps_time", "Amplitude"))
        source = SimpleNamespace(point_format=fmt, x=[0], y=[0], z=[0], gps_time=[7.5], Amplitude=np.array([2], "u1"))

        table = PointRecords.from_laspy(source, extras=True)

        assert table.names == ("x", "y", "z", "gps_time", "amplitude")
        assert table.column("gps_time").dtype == np.float64

    def test_as_a_mapping_every_name_asked_for_is_there(self):
        """What the functions of the readers return: a dimension the file lacks is empty and of its type."""
        arrays = PointRecords.from_laspy(_las(intensity=[7, 8])).as_dict()

        assert set(arrays) == set(STANDARD)
        assert {name: arrays[name].dtype for name in STANDARD} == {name: STANDARD[name].dtype for name in STANDARD}
        assert (arrays["intensity"].tolist(), arrays["red"].size) == ([7, 8], 0)

    def test_every_array_is_an_owning_copy(self):
        """Editing the table never reaches back into the laspy source."""
        las = _las(classification=[5, 6], intensity=[7, 8], amplitude=np.array([1.5, 2.5], dtype=np.float32))

        table = PointRecords.from_laspy(las, extras=True)
        for name in ("classification", "intensity", "amplitude"):
            table.column(name)[0] = 99
        table.x[0] = -1.0

        assert np.asarray(las.classification).tolist() == [5, 6]
        assert np.asarray(las.intensity).tolist() == [7, 8]
        assert np.asarray(las.amplitude).tolist() == [1.5, 2.5]
        assert np.asarray(las.x).tolist() == [1.0, 2.0]

    def test_a_source_with_no_points_keeps_its_declared_columns(self):
        """Zero rows from a format that declares `intensity` is a zero-row table with an `intensity` column."""
        empty = laspy.LasData(laspy.LasHeader(version="1.4", point_format=6))

        table = PointRecords.from_laspy(empty, ("intensity", "red"))

        assert len(table) == 0
        assert table.names == ("x", "y", "z", "intensity")
        assert table.column("intensity").dtype == np.uint16

    def test_the_crs_is_attached(self):
        """The reader passes the header's CRS along."""
        assert PointRecords.from_laspy(_las(), crs=28992).crs.to_epsg() == 28992


class TestMappingsInAndOut:
    """The plain-dict shape the readers use."""

    def test_from_mapping_splits_coordinates_from_attributes(self):
        """`x`, `y`, `z` become the coordinates; everything else an attribute."""
        arrays = {"x": np.zeros(2), "y": np.ones(2), "z": np.zeros(2), "intensity": np.array([1, 2])}

        table = PointRecords.from_mapping(arrays, crs=4326)

        assert table.names == ("x", "y", "z", "intensity")
        assert table.y.tolist() == [1.0, 1.0]
        assert table.crs.to_epsg() == 4326

    def test_from_mapping_needs_the_coordinates(self):
        """A mapping without `z` is not a set of points."""
        with pytest.raises(KeyError):
            PointRecords.from_mapping({"x": np.zeros(1), "y": np.zeros(1)})

    def test_as_dict_has_no_missing_key(self, records):
        """Every name asked for is a key; an absent one is an empty array of the right dtype."""
        arrays = records.as_dict(("intensity", "nir", "x"))

        assert list(arrays) == ["intensity", "nir", "x"]
        assert arrays["nir"].size == 0
        assert arrays["nir"].dtype == np.uint16
        assert arrays["intensity"] is records.column("intensity")

    def test_as_dict_default_is_everything_standard_then_the_extras(self, records):
        """All fifteen standard names, present or not, followed by the extras the table carries."""
        arrays = records.as_dict()

        assert list(arrays)[:4] == ["x", "y", "z", "intensity"]
        assert list(arrays)[-2:] == ["amplitude", "normal"]
        assert len(arrays) == 15 + 2
        assert arrays["red"].size == 0


class TestStructuredArrays:
    """The table as one NumPy structured array, and back."""

    def test_a_round_trip_preserves_every_column(self, records):
        """Names, dtypes, values and row order survive, a vector column included."""
        back = PointRecords.from_structured(records.to_structured(), crs=records.crs)

        assert back.names == records.names
        assert back.crs == records.crs
        for name in records.names:
            assert back.column(name).dtype == records.column(name).dtype
            assert np.array_equal(back.column(name), records.column(name))

    def test_the_array_has_one_typed_field_per_column(self, records):
        """A vector column is a sub-array field."""
        array = records.to_structured()

        assert array.shape == (4,)
        assert array.dtype.names == records.names
        assert array.dtype["classification"] == np.uint8
        assert array.dtype["normal"].shape == (3,)

    def test_the_array_is_a_copy(self, records):
        """Editing it does not reach the table, in either direction."""
        array = records.to_structured()
        array["x"][0] = -1.0
        back = PointRecords.from_structured(array)
        back.x[1] = -2.0

        assert records.x[0] == 0.0
        assert array["x"][1] == 1.0

    def test_an_empty_table_round_trips(self, records):
        """Zero rows, same columns."""
        nothing = records.take(np.zeros(4, dtype=bool))

        assert PointRecords.from_structured(nothing.to_structured()).names == records.names

    def test_pdal_names_are_matched(self):
        """PascalCase finds the standard dimension and is cast to its dtype; an unknown field is an extra."""
        fields = [
            ("X", "f8"),
            ("Y", "f8"),
            ("Z", "f8"),
            ("NumberOfReturns", "u1"),
            ("GpsTime", "f8"),
            ("OriginId", "u4"),
        ]

        table = PointRecords.from_structured(np.zeros(2, dtype=fields))

        assert table.names == ("x", "y", "z", "number_of_returns", "gps_time", "originid")

    def test_pdals_infrared_is_the_nir_channel(self):
        """PDAL calls the channel `Infrared`; it must not come out as an unrelated extra."""
        array = np.zeros(1, dtype=[("X", "f8"), ("Y", "f8"), ("Z", "f8"), ("Infrared", "u2")])
        array["Infrared"] = 40000

        table = PointRecords.from_structured(array)

        assert table.names == ("x", "y", "z", "nir")
        assert table.column("nir").tolist() == [40000]

    def test_another_librarys_scan_angle_is_not_rescaled(self):
        """`ScanAngle` in degrees stays an extra; only this package's own `scan_angle` is the LAS 1.4 field."""
        xyz = [("x", "f8"), ("y", "f8"), ("z", "f8")]
        foreign, own = (np.zeros(1, dtype=[*xyz, (name, "f4")]) for name in ("ScanAngle", "scan_angle"))
        foreign["ScanAngle"] = 12.5

        assert PointRecords.from_structured(foreign).column("scanangle").tolist() == [12.5]
        assert PointRecords.from_structured(own).column("scan_angle").dtype == np.int16

    @pytest.mark.parametrize(
        ("array", "match"),
        [
            (np.zeros((3, 3)), "structured array"),
            (np.zeros((2, 2), dtype=[("x", "f8")]), "structured array"),
            (np.zeros(2, dtype=[("x", "f8"), ("y", "f8")]), r"no field for \['z'\]"),
            (np.zeros(2, dtype=[("x", "f8"), ("X", "f8")]), "two fields name the dimension 'x'"),
        ],
        ids=["plain", "2-D", "no z", "duplicate"],
    )
    def test_an_array_that_is_not_a_point_table_is_refused(self, array, match):
        """Each malformed input is named."""
        with pytest.raises(ValueError, match=match):
            PointRecords.from_structured(array)
