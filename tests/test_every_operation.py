"""What every operation the package registers has to hold to, whatever it does.

One example of each is listed in `EXAMPLES`; the first test fails when an operation is added without one. The scope an
operation declares is checked by running it that way: a `POINT` operation chunk by chunk, a `LOCAL` one on tiles
widened by its halo. A scope that promises too much gives a different answer at the edges, and fails here.
"""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from pointclouds import PointCloud
from pointclouds.classify.clusters import ConnectedComponents, Dbscan
from pointclouds.classify.distance import CloudDistance
from pointclouds.classify.features import EigenFeatures, Normals
from pointclouds.classify.ground import AxelssonGroundClassifier, PmfGroundClassifier, ZhangGroundClassifier
from pointclouds.classify.height import HeightAboveGround, HeightAboveTerrain
from pointclouds.classify.noise import NoiseClassifier
from pointclouds.classify.trees import TreeSegmenter
from pointclouds.geometry import Surface
from pointclouds.ops.affine import AffineTransform
from pointclouds.ops.base import AllOf, Annotator, Not, Operation, Resampler, Scope, Selector
from pointclouds.ops.clip import InBBox, InCircle, InPolygon
from pointclouds.ops.decimate import (
    FarthestPointSample,
    PoissonSample,
    RandomSample,
    VoxelCentroid,
    VoxelSample,
)
from pointclouds.ops.filter import AttributeIn, AttributeRange
from pointclouds.ops.outliers import RadiusOutlier, StatisticalOutlier
from pointclouds.ops.pipeline import Pipeline
from pointclouds.ops.reproject import Reprojection
from pointclouds.records import PointRecords

RING = [(10, 10), (90, 20), (50, 90)]

EXAMPLES: list[Operation] = [
    AxelssonGroundClassifier(seed_size=30.0),
    Normals(k=6),
    Pipeline((Normals(radius=9.0), EigenFeatures(radius=5.0))),
    PmfGroundClassifier(cell_size=2.0, max_window=12.0),
    TreeSegmenter(cell_size=5.0, dimension="z"),
    AffineTransform([[0, -1, 0, 10], [1, 0, 0, -5], [0, 0, 2, 0], [0, 0, 0, 1]]),
    AllOf((InBBox((10, 10, 80, 80)), AttributeIn("classification", [2, 5]))),
    Not(InBBox((10, 10, 80, 80))),
    AttributeIn("classification", [2, 5]),
    AttributeRange("z", 1.0, None),
    ConnectedComponents(4.0),
    Dbscan(6.0, min_points=4),
    EigenFeatures(radius=12.0),
    HeightAboveGround("nn"),
    InBBox((20, 0, float("inf"), 70)),
    InCircle((50, 50), 30),
    InPolygon(RING),
    Pipeline(()),
    Pipeline((AttributeIn("classification", [2, 5]), InPolygon(RING), Reprojection("EPSG:32631"))),
    NoiseClassifier(RadiusOutlier(6.0, min_neighbours=6)),
    RadiusOutlier(6.0, min_neighbours=6),
    RandomSample(fraction=0.5, seed=3),
    StatisticalOutlier(k=5, multiplier=1.0),
    Reprojection("EPSG:32631", on_invalid="drop"),
    FarthestPointSample(25),
    PoissonSample(8.0, seed=2),
    VoxelCentroid(15.0),
    VoxelSample(15.0),
    ZhangGroundClassifier(cell_size=10.0, window_cells=3),
]


#: Operations that hold data. They have no spec, but hold to everything else.
HOLDING_DATA: list[Operation] = [
    CloudDistance(PointRecords(np.arange(100.0), np.arange(100.0), np.zeros(100), crs="EPSG:28992")),
    HeightAboveTerrain(Surface(np.arange(100.0).reshape(10, 10), (0.0, 10.0, 0.0, 100.0, 0.0, -10.0), None)),
]


def name(operation: Operation) -> str:
    """Label a test case with what the operation is called."""
    return operation.label


@pytest.fixture(scope="module")
def table() -> PointRecords:
    """600 points over 100 x 100 units, with a class, an intensity and an extra dimension."""
    rng = np.random.default_rng(42)
    x, y = rng.uniform(0, 100, 600), rng.uniform(0, 100, 600)
    return PointRecords(
        x,
        y,
        0.05 * x + rng.uniform(0, 8, 600) * (rng.random(600) < 0.3),
        {
            "intensity": rng.integers(0, 900, 600),
            "classification": rng.choice([1, 2, 5, 6], 600),
            "amplitude": rng.uniform(0, 1, 600),
        },
        crs="EPSG:28992",
    )


def assert_same(ours: PointRecords, theirs: PointRecords) -> None:
    """The two tables hold the same points in the same order, column for column."""
    assert ours.names == theirs.names
    assert ours.crs == theirs.crs
    for column in theirs.names:
        a, b = ours.column(column), theirs.column(column)
        assert a.dtype == b.dtype, column
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9, err_msg=column)


def test_every_registered_operation_has_an_example():
    """A new operation is added to `EXAMPLES`, and so to every check below."""
    kinds = Operation._registry
    ours = {kind for kind in kinds if kinds.find(kind).__module__.startswith("pointclouds.")}

    assert ours == {operation.kind for operation in EXAMPLES}


@pytest.mark.parametrize("operation", EXAMPLES, ids=name)
def test_it_can_be_written_down_and_read_back(operation):
    """The spec is plain JSON, and gives back an equal operation of the same class."""
    text = json.dumps(operation.to_spec(), allow_nan=False)

    assert Operation.from_spec(json.loads(text)) == operation


@pytest.mark.parametrize("operation", EXAMPLES, ids=name)
def test_it_is_a_value(operation):
    """It can be a dictionary key, and nothing changes it after it was checked."""
    parameter = next(iter(vars(operation)))

    assert {operation: 1}[Operation.from_spec(operation.to_spec())] == 1
    with pytest.raises(FrozenInstanceError):
        setattr(operation, parameter, None)


@pytest.mark.parametrize("operation", HOLDING_DATA, ids=name)
def test_one_that_holds_data_says_that_it_cannot_be_saved(operation):
    """Also as a stage of a pipeline, where it is named. It is still an object like any other: it can be a key."""
    assert len({operation, operation}) == 1
    pipeline = Pipeline((operation,))
    with pytest.raises(TypeError, match=f"{operation.label} has no kind of its own"):
        pipeline.to_json()


@pytest.mark.parametrize("operation", EXAMPLES + HOLDING_DATA, ids=name)
class TestEveryOperation:
    """The contract of `Operation`, checked on each one."""

    def test_it_leaves_its_input_alone(self, operation, table):
        """No array of the input changes, and the result is a table of its own."""
        before = table.copy()

        out = operation.apply(table)

        assert out is not table
        assert_same(table, before)

    def test_a_cloud_with_no_points_stays_one(self, operation, table):
        """A window or a filter that found nothing must not break the step after it."""
        nothing = table.take(np.zeros(len(table), dtype=bool))

        out = operation.apply(nothing)

        assert len(out) == 0
        assert set(nothing.names) <= set(out.names)

    def test_it_does_what_its_family_does(self, operation, table):
        """A selector returns points of the input, an annotator returns all of them with a column more or replaced."""
        out = operation.apply(table)

        if isinstance(operation, Selector):
            assert_same(out, table.take(operation.mask(table)))
        elif isinstance(operation, Annotator):
            np.testing.assert_array_equal(out.stack(), table.stack())
            assert set(operation.compute(table)) <= set(out.names)
        elif not isinstance(operation, Resampler):
            assert len(out) <= len(table)

    def test_the_facade_runs_it(self, operation, table):
        """`cloud.apply` gives the same points, in arrays the caller may edit freely."""
        cloud = PointCloud.from_records(table)

        out = cloud.apply(operation)

        assert_same(out.records, operation.apply(table))
        assert not any(
            np.shares_memory(out.records.column(n), table.column(n)) for n in set(out.records.names) & set(table.names)
        )

    def test_it_keeps_values_their_own_type_does_not_hold(self, operation, table):
        """An intensity between 0 and 1, and a class above 255, as PCD, PLY and text files have them."""
        codes = np.where(table.column("classification") == 2, 2.0, 300.0)
        columns = {"intensity": table.column("amplitude") * 0.5 + 0.25, "classification": codes}
        given = PointRecords(table.x, table.y, table.z, columns, crs=table.crs, cast=False)

        out = operation.apply(given)

        assert len(out)
        assert out.column("intensity").min() >= 0.25
        assert set(out.column("classification").tolist()) <= {1, 2, 7, 300}

    def test_its_scope_is_true(self, operation, table):
        """Run in pieces as its scope allows, it gives what it gives on the whole cloud."""
        whole = operation.apply(table)
        if operation.scope is Scope.POINT:
            assert_same(PointRecords.concatenate([operation.apply(chunk) for chunk in table.chunks(47)]), whole)
        elif operation.scope is Scope.LOCAL:
            assert operation.halo > 0
            assert_same(_run_tiled(operation, table, tile=25.0), _in_tile_order(whole, tile=25.0))
        else:
            assert operation.halo == 0


#: What a masked point, one whose coordinates are `NaN`, does to an operation that looks at more than one point.
NEEDS_A_PLACE = [*(operation for operation in EXAMPLES if operation.scope is not Scope.POINT), *HOLDING_DATA]


@pytest.mark.parametrize("operation", NEEDS_A_PLACE, ids=name)
def test_a_masked_point_does_not_spoil_the_others(operation, table):
    """`to_crs(on_invalid="mask")` leaves such points. An operation refuses them, and says what to do, or copes.

    Coping means that the other points get what they get without it.
    """
    masked = PointRecords.concatenate([table, table.take([0]).with_coordinates([np.nan], [np.nan], [np.nan])])

    try:
        out = operation.apply(masked)
    except ValueError as refusal:
        assert "1 of 601 points" in str(refusal)
        assert "isfinite" in str(refusal)
    else:
        kept = out.take(np.isfinite(out.x))
        if isinstance(operation, RandomSample):
            assert len(kept) in (300, 299)
        else:
            assert_same(kept, operation.apply(table))


def test_a_masked_point_with_a_height_does_not_spoil_the_trees(table):
    """Its height above the ground was worked out before it was masked, so it is part of the canopy."""
    tall = PointRecords(table.x, table.y, table.z, {"height_above_ground": np.full(len(table), 9.0)})
    masked = tall.with_coordinates(np.append(np.nan, table.x[1:]), table.y, table.z)

    segmenter = TreeSegmenter(cell_size=5.0)

    with pytest.raises(ValueError, match=r"1 of 600 points.*isfinite"):
        segmenter.apply(masked)


@pytest.mark.parametrize("bounds", [None, (0, 0, 100, 100)], ids=["own extent", "bounds"])
@pytest.mark.parametrize("aggregate", ["mean", "nn", "tin", "rbf"])
def test_a_masked_point_does_not_spoil_a_grid(table, aggregate, bounds):
    """Counted into cells it falls into none. A surface through every point, or an extent, cannot be had with it."""
    whole = PointCloud.from_records(table)
    masked = PointCloud.from_records(
        PointRecords.concatenate([table, table.take([0]).with_coordinates([np.nan], [np.nan], [np.nan])])
    )

    if bounds is not None and aggregate == "mean":
        ours, theirs = (cloud.to_grid(cell_size=10, bounds=bounds).array for cloud in (masked, whole))
        np.testing.assert_array_equal(ours, theirs)
    else:
        with pytest.raises(ValueError, match=r"1 of 601 points.*isfinite"):
            masked.to_grid(cell_size=10, aggregate=aggregate, bounds=bounds)


def _tiles(tile: float) -> list[tuple[float, float]]:
    """The lower-left corners of the tiles covering the test table."""
    return [(x, y) for x in np.arange(0, 100, tile) for y in np.arange(0, 100, tile)]


def _inside(records: PointRecords, corner: tuple[float, float], tile: float, halo: float = 0.0) -> np.ndarray:
    """The mask of points in a tile, or in the tile widened by a halo."""
    (left, bottom), x, y = corner, records.x, records.y
    if halo:
        return InBBox((left - halo, bottom - halo, left + tile + halo, bottom + tile + halo)).select(records)
    return (x >= left) & (x < left + tile) & (y >= bottom) & (y < bottom + tile)


def _run_tiled(operation: Operation, table: PointRecords, tile: float) -> PointRecords:
    """Apply a `LOCAL` operation tile by tile, each widened by the halo and trimmed afterwards."""
    parts = []
    for corner in _tiles(tile):
        out = operation.apply(table.take(_inside(table, corner, tile, operation.halo)))
        parts.append(out.take(_inside(out, corner, tile)))
    return PointRecords.concatenate(parts)


def _in_tile_order(records: PointRecords, tile: float) -> PointRecords:
    """The same points, tile by tile, to compare with a tiled run."""
    return PointRecords.concatenate([records.take(_inside(records, corner, tile)) for corner in _tiles(tile)])
