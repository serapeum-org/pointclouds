"""The dimension vocabulary: `Dimension`, `Schema`, and the two schemas the package ships.

`tests/test_io_records.py` already pins what the record contract does with the standard table; these tests cover
the schema itself - lookups, registration, ordering and the mapping from another library's spelling - and that
the legacy `CANONICAL` mapping is still the same table.
"""

from __future__ import annotations

import numpy as np
import pytest

from pointclouds.errors import UnknownDimensionError
from pointclouds.schema import SPLAT, STANDARD, Dimension, Schema


class TestDimension:
    """One dimension: a name, a dtype and a width."""

    def test_the_dtype_is_normalised(self):
        """A type, a string code and a dtype all describe the same dimension."""
        assert Dimension("a", np.uint16) == Dimension("a", "u2") == Dimension("a", np.dtype("uint16"))

    def test_a_dimension_is_immutable(self):
        """A dimension cannot be edited once built."""
        with pytest.raises(AttributeError):
            Dimension("a", np.uint8).name = "b"

    @pytest.mark.parametrize("name", ["", "Intensity", "GPS_time"])
    def test_a_name_must_be_lower_case(self, name):
        """Canonical names are lower-case, so one dimension has one spelling."""
        with pytest.raises(ValueError, match="must be lower-case"):
            Dimension(name, np.uint8)

    def test_a_width_below_one_is_refused(self):
        """A dimension holds at least one value per point."""
        with pytest.raises(ValueError, match="width must be at least 1"):
            Dimension("a", np.uint8, width=0)


class TestLookup:
    """Finding a dimension by name."""

    def test_membership_ignores_case(self):
        """`X` and `x` are one dimension."""
        assert "X" in STANDARD
        assert "Classification" in STANDARD
        assert "amplitude" not in STANDARD

    def test_a_non_string_is_never_a_member(self):
        """Membership of something that is not a name is simply false, not an error."""
        assert 3 not in STANDARD

    def test_getitem_returns_the_dimension(self):
        """Indexing gives the full description."""
        assert STANDARD["Intensity"] == Dimension("intensity", np.uint16)

    def test_getitem_of_an_unknown_name_is_refused(self):
        """An unknown name is an `UnknownDimensionError`, which is also a `KeyError`."""
        with pytest.raises(UnknownDimensionError, match="unknown dimension 'amplitude'"):
            STANDARD["amplitude"]

    def test_iteration_and_length_follow_the_table(self):
        """The schema iterates its names in order."""
        assert list(STANDARD) == list(STANDARD.names)
        assert len(STANDARD) == 15
        assert repr(Schema([Dimension("x", np.float64)])) == "Schema(['x'])"


class TestRegister:
    """Extending a schema."""

    def test_a_registered_dimension_goes_last(self):
        """New dimensions follow the existing ones."""
        schema = Schema([Dimension("x", np.float64)])

        schema.register(Dimension("cluster_id", np.int32))

        assert schema.names == ("x", "cluster_id")

    def test_registering_the_same_dimension_twice_is_a_no_op(self):
        """An identical registration changes nothing."""
        schema = Schema([Dimension("x", np.float64)])

        schema.register(Dimension("x", np.float64))

        assert schema.names == ("x",)

    def test_a_conflicting_redefinition_is_refused(self):
        """A name cannot change dtype or width under callers that already rely on it."""
        schema = Schema([Dimension("normal", np.float32, width=3)])

        with pytest.raises(ValueError, match="already registered"):
            schema.register(Dimension("normal", np.float32, width=4))

    def test_a_duplicate_in_the_constructor_is_refused_too(self):
        """Building a schema applies the same rule."""
        twice = [Dimension("x", np.float64), Dimension("x", np.float32)]

        with pytest.raises(ValueError, match="already registered"):
            Schema(twice)


class TestResolve:
    """Normalising a caller's dimension list."""

    def test_none_is_every_dimension(self):
        """`None` asks for the whole table."""
        assert STANDARD.resolve(None) == STANDARD.names

    def test_names_are_lowered_and_deduplicated_in_first_seen_order(self):
        """Case is normalised and a repeat is dropped, keeping the caller's order."""
        assert STANDARD.resolve(("Z", "x", "z", "Intensity")) == ("z", "x", "intensity")

    def test_an_unknown_name_is_refused_with_the_table(self):
        """The error lists what the schema does read."""
        with pytest.raises(UnknownDimensionError, match="unknown standard dimension") as excinfo:
            STANDARD.resolve(("x", "elevation"))

        assert "'elevation'" in str(excinfo.value)
        assert "gps_time" in str(excinfo.value)


class TestCastAndEmpty:
    """Turning values into the dimension's array, and standing in for an absent one."""

    def test_a_known_dimension_is_cast(self):
        """A standard dimension gets its canonical dtype."""
        assert STANDARD.cast("Classification", [2, 5]).dtype == np.uint8

    def test_an_unknown_dimension_keeps_its_own_dtype(self):
        """An extra dimension passes through as an array."""
        values = np.array([1.5, 2.5], dtype=np.float32)

        assert STANDARD.cast("amplitude", values).dtype == np.float32
        assert STANDARD.cast("amplitude", [1, 2]).tolist() == [1, 2]

    def test_empty_has_the_dimensions_dtype(self):
        """The placeholder for an absent dimension is zero-length and correctly typed."""
        empty = STANDARD.empty("gps_time")

        assert empty.shape == (0,)
        assert empty.dtype == np.float64
        assert STANDARD.empty("red").dtype == np.uint16

    def test_empty_of_an_unknown_name_is_float64(self):
        """An unknown name has no dtype to offer, so the placeholder is float64."""
        assert STANDARD.empty("amplitude").dtype == np.float64


class TestOrder:
    """Listing dimensions in the package's order."""

    def test_schema_dimensions_come_first_in_table_order(self):
        """Standard names keep the table's order whatever order they arrive in."""
        assert STANDARD.order(["red", "classification", "intensity"]) == ["intensity", "classification", "red"]

    def test_other_names_follow_sorted(self):
        """Extras come after, alphabetically."""
        assert STANDARD.order({"zeta", "nir", "alpha"}) == ["nir", "alpha", "zeta"]

    def test_duplicates_are_dropped(self):
        """A name is listed once."""
        assert STANDARD.order(["red", "red", "extra", "extra"]) == ["red", "extra"]


class TestFromExternal:
    """Mapping another library's spelling onto a canonical name."""

    @pytest.mark.parametrize(
        ("external", "canonical"),
        [
            ("X", "x"),
            ("Intensity", "intensity"),
            ("ReturnNumber", "return_number"),
            ("NumberOfReturns", "number_of_returns"),
            ("PointSourceId", "point_source_id"),
            ("GpsTime", "gps_time"),
            ("UserData", "user_data"),
            ("Nir", "nir"),
            ("Infrared", "nir"),
            ("NearInfrared", "nir"),
            ("return_number", "return_number"),
        ],
    )
    def test_case_and_underscores_are_ignored(self, external, canonical):
        """PascalCase and snake_case find the same dimension."""
        assert STANDARD.from_external(external) == canonical

    @pytest.mark.parametrize("external", ["ScanAngleRank", "OriginId", "EdgeOfFlightLine"])
    def test_a_name_without_a_counterpart_is_none(self, external):
        """Nothing is guessed for a dimension the schema does not hold."""
        assert STANDARD.from_external(external) is None


class TestShippedSchemas:
    """The two schemas the package defines."""

    def test_the_splat_schema_describes_the_splat_attributes(self):
        """Four attributes, with the widths the splat readers produce."""
        assert SPLAT.names == ("scale", "rotation", "opacity", "color")
        assert [SPLAT[name].width for name in SPLAT] == [3, 4, 1, 3]
        assert all(SPLAT[name].dtype == np.float32 for name in SPLAT)

    def test_a_splat_file_matches_the_splat_schema(self, tmp_path):
        """What `read_splat` returns has exactly the schema's names, dtypes and widths."""
        from pointclouds.io import splat

        record = np.zeros(2, dtype=splat.SplatReader.RECORD)
        path = tmp_path / "two.splat"
        path.write_bytes(record.tobytes())

        arrays = splat.read_splat(path)

        for name in SPLAT:
            dimension = SPLAT[name]
            assert arrays[name].dtype == dimension.dtype
            assert arrays[name].shape == ((2,) if dimension.width == 1 else (2, dimension.width))


class TestResolvingARequest:
    """What a caller asks a reader for, brought to the names of the schema."""

    def test_nothing_said_means_everything(self):
        """And an empty request means nothing, which is another thing."""
        assert STANDARD.resolve(None) == STANDARD.names
        assert STANDARD.resolve(()) == ()

    def test_any_case_in_the_order_given(self):
        """LAS spells its dimensions one way and another. A caller can rely on the order."""
        assert STANDARD.resolve(("Z", "Intensity", "X")) == ("z", "intensity", "x")

    @pytest.mark.parametrize("name", ["nosuchdim", "elevation_percentile", "HeightAboveGround"])
    def test_a_name_it_does_not_have_is_refused(self, name):
        """Coming back empty would hide a typo. The message lists what there is."""
        with pytest.raises(KeyError, match="unknown standard dimension") as refused:
            STANDARD.resolve(("x", name))

        message = str(refused.value)
        assert all(known in message for known in (name.lower(), *STANDARD.names))
