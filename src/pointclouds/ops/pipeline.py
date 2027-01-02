"""Run several operations one after another, as one object that can be saved."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from pointclouds.ops.base import Operation, Scope
from pointclouds.records import PointRecords

__all__ = ["Pipeline"]


@dataclass(frozen=True)
class Pipeline(Operation, kind="pipeline"):
    """An ordered list of operations, itself an operation.

    Each stage works on what the one before it returned. A pipeline holds no reader and no writer:
    :meth:`~pointclouds.points.PointCloud.apply` runs it on a cloud.

    Attributes:
        stages: the operations, in the order to run them.

    Examples:
        - Ground points inside a box, one per half unit, as one step:
            ```python
            >>> import numpy as np
            >>> from pointclouds import PointCloud
            >>> from pointclouds.ops.clip import InBBox
            >>> from pointclouds.ops.decimate import VoxelSample
            >>> from pointclouds.ops.filter import AttributeIn
            >>> x = np.arange(0, 4, 0.25)
            >>> cloud = PointCloud(x, np.zeros(16), np.zeros(16), classification=np.where(x < 3, 2, 5))
            >>> pipeline = Pipeline((AttributeIn("classification", 2), InBBox((1, -1, 9, 1)), VoxelSample(0.5)))
            >>> cloud.apply(pipeline).x.tolist()
            [1.0, 1.5, 2.0, 2.5]

            ```
        - Saved and read back, it is the same pipeline:
            ```python
            >>> from pointclouds.ops.decimate import VoxelSample
            >>> pipeline = Pipeline((VoxelSample(0.5),))
            >>> pipeline.to_json()
            '{"type": "pipeline", "stages": [{"type": "sample.voxel", "size": 0.5}]}'
            >>> Pipeline.from_json(pipeline.to_json()) == pipeline
            True

            ```
    """

    stages: tuple[Operation, ...]

    def __post_init__(self) -> None:
        """Hold the stages as a tuple.

        Raises:
            TypeError: when a stage is not an operation.
        """
        object.__setattr__(self, "stages", tuple(self.stages))
        if strangers := [stage for stage in self.stages if not isinstance(stage, Operation)]:
            raise TypeError(f"a pipeline is made of operations; got {strangers!r}")

    @property
    def scope(self) -> Scope:
        """The widest scope among the stages.

        A stage that looks a distance around each point measures it in the units the points are in by then. After a
        transform those are not the units a caller cuts tiles in, so such a pipeline needs the whole cloud.
        """
        moved = False
        for stage in self.stages:
            if moved and stage.scope is Scope.LOCAL:
                return Scope.GLOBAL
            moved = moved or stage.moves
        return Scope.widest(stage.scope for stage in self.stages)

    @property
    def moves(self) -> bool:
        """Whether any of the stages moves the points."""
        return any(stage.moves for stage in self.stages)

    @property
    def halo(self) -> float:
        """The sum of the stages' halos.

        A point's result depends on its neighbours' results from the stage before, and each of those on neighbours of
        its own, so the distances add up.
        """
        return sum(stage.halo for stage in self.stages)

    def apply(self, records: PointRecords) -> PointRecords:
        """Run every stage in order.

        Args:
            records: the points to start from; never modified.

        Returns:
            What the last stage returned. With no stages, a table equal to the input.
        """
        result = records.take(slice(None)) if not self.stages else records
        for stage in self.stages:
            result = stage.apply(result)
        return result

    def stream(self, chunks: Iterable[PointRecords]) -> Iterator[PointRecords]:
        """Run the pipeline chunk by chunk, so the whole cloud is never in memory.

        Args:
            chunks: the cloud in parts, such as :meth:`~pointclouds.records.PointRecords.chunks` gives. They are
                taken one at a time, as the results are asked for.

        Returns:
            An iterator over the result of each chunk. Together they are what :meth:`apply` returns for the whole.
            A chunk nothing is left of gives a table with no points.

        Raises:
            ValueError: at once, when a stage has to see more than one point at a time. Run in chunks it would give a
                different answer.

        Examples:
            - A crop in chunks of two points:
                ```python
                >>> import numpy as np
                >>> from pointclouds.ops.clip import InBBox
                >>> records = PointRecords(np.arange(5.0), np.zeros(5), np.zeros(5))
                >>> crop = Pipeline((InBBox((1, -1, 3, 1)),))
                >>> [part.x.tolist() for part in crop.stream(records.chunks(2))]
                [[1.0], [2.0, 3.0], []]

                ```
        """
        if self.scope is not Scope.POINT:
            wide = [stage.label for stage in self.stages if stage.scope is not Scope.POINT]
            raise ValueError(f"this pipeline cannot run chunk by chunk: {wide} need more than one point at a time")
        return (self.apply(chunk) for chunk in chunks)

    def to_json(self) -> str:
        """Write the pipeline as JSON text.

        Returns:
            The text; :meth:`from_json` reads it.

        Raises:
            TypeError: when a stage holds data that has no place in a spec; see
                :meth:`~pointclouds.ops.base.Operation.to_spec`.
        """
        return json.dumps(self.to_spec(), allow_nan=False)

    @classmethod
    def from_json(cls, text: str) -> Pipeline:
        """Read a pipeline from JSON text.

        Args:
            text: what :meth:`to_json` wrote, or the same written by hand.

        Returns:
            The pipeline.

        Raises:
            ValueError: when the text is not JSON, or does not describe a pipeline of known operations.

        Examples:
            - A stage may leave out a parameter that has a default:
                ```python
                >>> text = '{"type": "pipeline", "stages": [{"type": "sample.random", "target": 10}]}'
                >>> Pipeline.from_json(text).stages
                (RandomSample(target=10, fraction=None, seed=None),)

                ```
        """
        spec = json.loads(text)
        if not isinstance(spec, dict):
            raise ValueError(f'a pipeline is a JSON object with a "type" and "stages"; got a {type(spec).__name__}')
        built = cls.from_spec(spec)
        assert isinstance(built, Pipeline)  # noqa: S101 - from_spec returns only what this class covers
        return built
