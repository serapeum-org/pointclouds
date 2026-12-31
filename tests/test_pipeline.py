"""A pipeline is the same as calling the methods in turn, saved or not, whole or in chunks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from pointclouds import PointCloud
from pointclouds.ops.base import Scope, Selector
from pointclouds.ops.clip import InBBox, InPolygon
from pointclouds.ops.decimate import RandomSample, VoxelSample
from pointclouds.ops.filter import AttributeIn
from pointclouds.ops.pipeline import Pipeline
from pointclouds.ops.reproject import Reprojection
from pointclouds.records import PointRecords


@dataclass(frozen=True)
class Crowded(Selector, scope=Scope.LOCAL):
    """Keeps the points with enough others within a radius: a simple selection that looks around."""

    radius: float
    others: int = 1

    @property
    def halo(self):
        return self.radius

    def select(self, records):
        found = records.index(2).within(records.stack(("x", "y")), self.radius)
        return np.array([len(points) > self.others for points in found], dtype=bool)


@pytest.fixture
def cloud() -> PointCloud:
    """200 points over 100 x 100 units with a class each."""
    rng = np.random.default_rng(8)
    x, y, z = rng.uniform(0, 100, (3, 200))
    return PointCloud(x, y, z, classification=rng.integers(0, 6, 200), crs="EPSG:28992")


def test_it_equals_the_methods_called_in_turn(cloud):
    """Digital-Earth applies filter, decimate and clip in this order from a dict of options."""
    pipeline = Pipeline(
        (AttributeIn("classification", [1, 2, 3]), RandomSample(fraction=0.6, seed=4), InBBox((10, 10, 80, 90)))
    )

    ours = cloud.apply(pipeline)

    theirs = cloud.filter(classification=[1, 2, 3]).decimate(fraction=0.6, seed=4).clip(bbox=(10, 10, 80, 90))
    np.testing.assert_array_equal(ours.to_structured(), theirs.to_structured())
    assert 0 < len(ours) < len(cloud)
    np.testing.assert_array_equal(
        cloud.apply(Pipeline.from_json(pipeline.to_json())).to_structured(), ours.to_structured()
    )


@pytest.mark.parametrize("size", [1, 33, 500])
def test_in_chunks_it_equals_the_whole(cloud, size):
    """Any chunking will do, since each stage decides one point at a time."""
    pipeline = Pipeline((InPolygon([(0, 0), (90, 10), (40, 95)]), Reprojection("EPSG:32631")))

    parts = list(pipeline.stream(cloud.records.chunks(size)))

    joined = PointRecords.concatenate(parts)
    np.testing.assert_allclose(joined.stack(), cloud.apply(pipeline).records.stack(), rtol=1e-12)
    assert len(parts) == -(-200 // size)


def test_streaming_takes_one_chunk_at_a_time(cloud):
    """Nothing is read ahead of what the caller asks for."""
    taken = []

    def chunks():
        for chunk in cloud.records.chunks(50):
            taken.append(len(chunk))
            yield chunk

    results = Pipeline((InBBox((0, 0, 50, 50)),)).stream(chunks())
    next(results)

    assert taken == [50]


def test_a_stage_that_needs_the_whole_cloud_refuses_to_stream(cloud):
    """It would give another answer; the message names the stage, before any chunk is read."""
    pipeline = Pipeline((InBBox((0, 0, 50, 50)), VoxelSample(5.0)))

    chunks = cloud.records.chunks(50)

    with pytest.raises(ValueError, match=r"cannot run chunk by chunk: \['sample.voxel'\]"):
        pipeline.stream(chunks)


class TestScope:
    """What a pipeline needs is worked out from its stages."""

    def test_the_halos_of_successive_stages_add_up(self):
        """The point at 0 stays only if the one at 1 passes the first stage, and that takes the one at 2.5.

        So a tile around 0 has to reach 2.5 away. The larger of the two halos, 1.5, would lose the point.
        """
        pipeline = Pipeline((Crowded(1.5, others=3), Crowded(1.0, others=2)))
        x = np.array([-1.0, -0.5, 0.0, 1.0, 2.5])
        line = PointRecords(x, np.zeros(5), np.zeros(5))

        def survives_within(reach):
            return 0.0 in pipeline.apply(line.take(np.abs(x) <= reach)).x

        assert (pipeline.scope, pipeline.halo) == (Scope.LOCAL, 2.5)
        assert 0.0 in pipeline.apply(line).x
        assert survives_within(pipeline.halo)
        assert not survives_within(1.5)

    def test_a_distance_after_a_transform_is_in_other_units(self):
        """Tiles are cut in the input's units, so a halo measured after a reprojection cannot widen them."""
        after = Pipeline((Reprojection("EPSG:4326"), Crowded(1.0)))
        before = Pipeline((Crowded(1.0), Reprojection("EPSG:4326")))

        assert after.scope is Scope.GLOBAL
        assert before.scope is Scope.LOCAL

    def test_a_transform_inside_a_stage_counts_as_well(self):
        """A pipeline is an operation, so one that reprojects can be a stage of another."""
        after = Pipeline((Pipeline((Pipeline((Reprojection("EPSG:4326"),)),)), Crowded(1.0)))
        before = Pipeline((Crowded(1.0), Pipeline((Reprojection("EPSG:4326"),))))

        assert after.scope is Scope.GLOBAL
        assert before.scope is Scope.LOCAL
        assert after.moves
        assert not Pipeline((Crowded(1.0),)).moves

    def test_no_stage_changes_nothing(self, cloud):
        """An empty pipeline is a valid one: a configuration with every step switched off."""
        nothing = Pipeline(())

        assert nothing.scope is Scope.POINT
        np.testing.assert_array_equal(cloud.apply(nothing).to_structured(), cloud.to_structured())


class TestRefusals:
    """Mistakes are reported when the pipeline is built."""

    def test_a_stage_must_be_an_operation(self):
        """A dict of options is a spec, not a stage."""
        with pytest.raises(TypeError, match="made of operations"):
            Pipeline(({"type": "sample.voxel"},))

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("[]", "got a list"),
            ("{nonsense", "Expecting"),
            ('{"type": "sample.voxel", "size": 1}', "'sample.voxel' is not a Pipeline"),
            ('{"type": "pipeline", "stages": [{"type": "filters.range"}]}', "unknown operation 'filters.range'"),
            ('{"type": "pipeline", "stages": [{"type": ["sample.voxel"]}]}', "unknown operation"),
            ('{"type": "pipeline", "stages": [5]}', "pipeline cannot be built .* made of operations; got"),
            ('{"type": "pipeline", "stages": 5}', "pipeline cannot be built from {'stages': 5}"),
            (
                '{"type": "pipeline", "stages": [{"type": "sample.voxel", "size": "wide"}]}',
                "sample.voxel cannot be built",
            ),
            ('{"type": "pipeline", "stages": [{"type": "crop.bbox", "bbox": 3}]}', "crop.bbox cannot be built from"),
        ],
    )
    def test_text_that_is_no_pipeline_is_refused(self, text, message):
        """Every one of them is a `ValueError`, so a caller has one thing to catch."""
        with pytest.raises(ValueError, match=message):
            Pipeline.from_json(text)
