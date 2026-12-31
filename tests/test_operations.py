"""The operation base: families, scope, the registry, and turning an operation into a spec and back."""

from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np
import pytest
from pyproj import CRS

from pointclouds import _registry
from pointclouds.geometry import BBox
from pointclouds.ops.base import (
    AllOf,
    Annotator,
    Not,
    Operation,
    Resampler,
    Scope,
    Selector,
    Transform,
    require_positive,
)
from pointclouds.records import PointRecords


@dataclass(frozen=True)
class Above(Selector, kind="test.above", scope=Scope.POINT):
    """Keep points above a height."""

    height: float

    def select(self, records):
        return records.z > self.height


@dataclass(frozen=True)
class First(Selector, kind="test.first"):
    """Keep the first points: an index array, and a choice that needs the whole cloud."""

    count: int = 1

    def select(self, records):
        return np.arange(min(self.count, len(records)))


@dataclass(frozen=True)
class Doubled(Annotator, kind="test.doubled", scope=Scope.POINT):
    """Add twice the height as a column."""

    def compute(self, records):
        return {"doubled": records.z * 2}


@dataclass(frozen=True)
class Lifted(Transform, kind="test.lifted", scope=Scope.POINT):
    """Raise every point."""

    by: float = 0.0

    def apply(self, records):
        return records.with_coordinates(records.x, records.y, records.z + self.by)


@dataclass(frozen=True)
class Everything(Resampler, kind="test.everything"):
    """A resampler whose parameters are of every type a spec can hold."""

    box: BBox
    crs: CRS
    limits: tuple[float, float]
    inner: Selector
    label: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "box", BBox.of(self.box))
        object.__setattr__(self, "crs", CRS.from_user_input(self.crs))

    def apply(self, records):
        return records


@pytest.fixture
def table() -> PointRecords:
    """Four points at heights 0 to 3, with a class each."""
    return PointRecords(np.arange(4.0), np.zeros(4), np.arange(4.0), {"classification": [2, 5, 2, 6]})


class TestFamilies:
    """Each family turns its own question into the same `apply`."""

    def test_a_selector_keeps_what_it_selects(self, table):
        """Coordinates and attributes are subset together."""
        kept = Above(1.0).apply(table)

        assert kept.z.tolist() == [2.0, 3.0]
        assert kept.column("classification").tolist() == [2, 6]

    def test_an_annotator_adds_its_columns_and_keeps_the_rest(self, table):
        """The points and the columns already there are untouched."""
        out = Doubled().apply(table)

        assert out.column("doubled").tolist() == [0.0, 2.0, 4.0, 6.0]
        assert out.column("classification").tolist() == [2, 5, 2, 6]
        assert "doubled" not in table

    @pytest.mark.parametrize("family", [Operation, Selector, Annotator, Transform, Resampler])
    def test_a_family_is_abstract(self, family):
        """Only a concrete operation can be built."""
        with pytest.raises(TypeError, match="abstract"):
            family()


class TestMask:
    """A selector answers as a mask or as indices; `mask` gives either as a mask."""

    def test_indices_become_a_mask(self, table):
        """An index array is spread over the points."""
        assert First(2).mask(table).tolist() == [True, True, False, False]

    def test_a_mask_is_returned_as_it_is(self, table):
        """A boolean selection needs no conversion."""
        assert Above(1.0).mask(table).tolist() == [False, False, True, True]


class TestCombinators:
    """Selectors combine with `&` and `~`."""

    def test_and_keeps_what_every_part_keeps(self, table):
        """The order of the points is kept even where a part answers with indices."""
        both = Above(0.5) & First(3)

        assert both == AllOf((Above(0.5), First(3)))
        assert both.apply(table).z.tolist() == [1.0, 2.0]

    def test_chained_ands_stay_flat(self):
        """Three conditions are one `AllOf` of three, not a nest."""
        assert (Above(0.0) & Above(1.0) & Above(2.0)).parts == (Above(0.0), Above(1.0), Above(2.0))

    def test_no_condition_keeps_everything(self, table):
        """An empty conjunction is true."""
        assert len(AllOf(()).apply(table)) == 4

    def test_not_keeps_the_others(self, table):
        """Negating twice gives the selector back."""
        assert (~Above(1.0)).apply(table).z.tolist() == [0.0, 1.0]
        assert (~First(1)).apply(table).z.tolist() == [1.0, 2.0, 3.0]
        assert ~~Above(1.0) == Above(1.0)

    @pytest.mark.parametrize("parts", [(Above(1.0), "z > 2"), (Doubled(),)])
    def test_only_selectors_combine(self, parts):
        """Anything else is refused when the combination is built, not when it runs."""
        with pytest.raises(TypeError, match="selectors"):
            AllOf(parts)
        with pytest.raises(TypeError, match="a selector"):
            Not(parts[-1])


class TestScope:
    """How much of a cloud an operation needs."""

    def test_the_declared_scope_is_reported_and_global_is_the_default(self):
        """An operation that says nothing is assumed to need the whole cloud."""
        assert Above(1.0).scope is Scope.POINT
        assert First().scope is Scope.GLOBAL
        assert Above(1.0).halo == 0.0

    def test_a_combination_needs_what_its_widest_part_needs(self):
        """One part that needs the whole cloud makes the combination need it."""
        assert (Above(0.0) & Above(1.0)).scope is Scope.POINT
        assert (Above(0.0) & First()).scope is Scope.GLOBAL
        assert (~First()).scope is Scope.GLOBAL
        assert AllOf(()).scope is Scope.POINT

    def test_the_halo_of_a_combination_is_the_largest(self):
        """Each part has to see its own neighbourhood."""

        @dataclass(frozen=True)
        class Near(Selector, scope=Scope.LOCAL):
            radius: float

            @property
            def halo(self):
                return self.radius

            def select(self, records):
                return np.ones(len(records), dtype=bool)

        both = Near(2.0) & Near(5.0)

        assert both.scope is Scope.LOCAL
        assert both.halo == 5.0
        assert (~Near(3.0)).halo == 3.0


class TestRequirePositive:
    """The check shared by every size, radius and distance."""

    def test_a_usable_number_comes_back_as_a_float(self):
        """An integer and a NumPy scalar are normalised, so equal settings compare equal."""
        assert repr(require_positive("radius", 2)) == "2.0"
        assert repr(require_positive("radius", np.float32(0.5))) == "0.5"

    @pytest.mark.parametrize("value", [0, -1.0, float("nan"), float("inf"), None])
    def test_anything_else_is_refused_by_name(self, value):
        """The message names the parameter and shows what was given."""
        with pytest.raises(ValueError, match=f"radius must be a positive, finite number; got {value!r}"):
            require_positive("radius", value)


class TestSpec:
    """An operation is a value: it can be written down, compared, and built again."""

    @pytest.mark.parametrize(
        "operation",
        [
            Above(1.5),
            Above(float("-inf")),
            First(),
            Doubled(),
            Lifted(by=2.0),
            Above(1.0) & ~First(2),
            Everything(BBox(0, 0, float("inf"), 5), CRS(28992), (1.0, 2.0), Above(3.0) & Above(4.0), "x"),
        ],
        ids=lambda operation: type(operation).__name__,
    )
    def test_a_round_trip_compares_equal(self, operation):
        """The spec holds plain JSON values only, and rebuilds an equal operation; so does a pickle."""
        import json

        text = json.dumps(operation.to_spec(), allow_nan=False)

        assert Operation.from_spec(json.loads(text)) == operation
        assert pickle.loads(pickle.dumps(operation)) == operation  # noqa: S301 - our own bytes
        assert hash(Operation.from_spec(json.loads(text))) == hash(operation)

    def test_the_spec_reads_as_a_type_and_its_parameters(self):
        """NumPy scalars are written as the numbers they are."""
        assert Above(np.float32(1.5)).to_spec() == {"type": "test.above", "height": 1.5}

    @pytest.mark.parametrize(
        ("spec", "message"),
        [
            ({"height": 1.0}, 'needs a "type"'),
            ({"type": "test.nothing"}, "unknown operation 'test.nothing'"),
            ({"type": "test.above", "height": 1.0, "tall": 2}, r"test.above takes no parameter\(s\) \['tall'\]"),
            ({"type": "test.above"}, r"test.above needs parameter\(s\) \['height'\]"),
        ],
    )
    def test_a_spec_that_names_no_operation_is_refused(self, spec, message):
        """A typo is reported and never ignored."""
        with pytest.raises(ValueError, match=message):
            Operation.from_spec(spec)

    def test_a_family_builds_only_its_own_members(self):
        """`Selector.from_spec` does not hand back a transform."""
        spec = Lifted(1.0).to_spec()

        assert Transform.from_spec(spec) == Lifted(1.0)
        with pytest.raises(ValueError, match="'test.lifted' is not a Selector"):
            Selector.from_spec(spec)

    def test_a_parameter_that_cannot_be_written_is_named(self):
        """An operation holding data, such as an array, runs but has no spec."""
        holding_an_array = First(np.zeros(2))

        with pytest.raises(TypeError, match=r"test.first.*'count'.*ndarray"):
            holding_an_array.to_spec()

    def test_an_operation_without_a_kind_of_its_own_has_no_spec(self):
        """A subclass that names no kind would otherwise be written down as its parent."""

        @dataclass(frozen=True)
        class Higher(Above):
            pass

        higher = Higher(1.0)

        with pytest.raises(TypeError, match="Higher has no kind of its own"):
            higher.to_spec()


class TestRegistry:
    """Operations are found by kind, whoever wrote them."""

    def test_a_kind_cannot_be_taken_twice(self):
        """Two classes under one name would make a stored pipeline ambiguous."""
        with pytest.raises(ValueError, match="operation name 'test.above' is already taken by .*Above"):

            class Other(Selector, kind="test.above"):
                def select(self, records):
                    return np.ones(len(records), dtype=bool)

        assert Operation.from_spec({"type": "test.above", "height": 1.0}) == Above(1.0)

    def test_defining_the_same_class_again_replaces_it(self):
        """Re-running a notebook cell is not a conflict."""

        def define():
            @dataclass(frozen=True)
            class Again(Selector, kind="test.again"):
                def select(self, records):
                    return np.ones(len(records), dtype=bool)

            return Again

        define()
        latest = define()

        assert type(Operation.from_spec({"type": "test.again"})) is latest

    def test_a_plugin_is_loaded_the_first_time_its_kind_is_asked_for(self, monkeypatch):
        """A package that advertises an operation need not be imported by the caller."""
        loaded = []

        class FakeEntryPoint:
            name = "test.plugged"

            @staticmethod
            def load():
                @dataclass(frozen=True)
                class Plugged(Selector, kind="test.plugged", scope=Scope.POINT):
                    def select(self, records):
                        return np.zeros(len(records), dtype=bool)

                loaded.append(Plugged)
                return Plugged

        def entry_points(*, group, name):
            found = group == "pointclouds.operations" and name == "test.plugged"
            return [FakeEntryPoint] if found else []

        monkeypatch.setattr(_registry, "entry_points", entry_points)

        first = Operation.from_spec({"type": "test.plugged"})
        Operation.from_spec({"type": "test.plugged"})

        assert type(first) is loaded[0]
        assert len(loaded) == 1
