"""Many files as one cloud.

A survey comes in tiles, and together they seldom fit in memory. A :class:`Catalog` knows them by their headers, reads
what a question needs, and runs an operation over all of them a part at a time.
"""

from __future__ import annotations

import itertools
import os
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Executor, Future
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import CRS

from pointclouds._crs import same_crs
from pointclouds.geometry import BBox, GridGeometry, Surface
from pointclouds.io.base import FORMATS, ChunkedReader, ChunkedWriter, Encoding, Reader, Window, WindowedReader
from pointclouds.ops.aggregate import Aggregator
from pointclouds.ops.base import Operation, Scope, require_positive
from pointclouds.ops.grid import Gridder
from pointclouds.points import PointCloud
from pointclouds.records import PointRecords

__all__ = ["Catalog", "CatalogFile", "Tile"]

#: How many points are read at a time from a file without an index.
_CHUNK = 1_000_000

#: The column that marks the points a part is responsible for while an operation runs on it and its surroundings.
_OWN = "__own__"


@dataclass(frozen=True, eq=False)
class CatalogFile:
    """One file of a catalog.

    Attributes:
        reader: what reads it. Its header has been read.
        bounds: the extent of its points, `None` when it has none.
        count: how many points it has.
        dimensions: the attributes to read, or `None` for all.
    """

    reader: Reader
    bounds: BBox | None
    count: int
    dimensions: tuple[str, ...] | None = None

    @classmethod
    def open(cls, source: Any, dimensions: tuple[str, ...] | None = None) -> CatalogFile:
        """Read the header of a source.

        Args:
            source: a path, a URL, an open file or a reader.
            dimensions: the attributes to read later.

        Returns:
            The file.

        Raises:
            ValueError: when no format reads the source, or its format does not say where the points are.

        Examples:
            - From the header alone:
                ```python
                >>> import tempfile
                >>> x = np.arange(4.0)
                >>> path = PointCloud(x, x * 0, x).to_file(Path(tempfile.mkdtemp()) / "line.laz")
                >>> file = CatalogFile.open(path)
                >>> file.count, file.bounds.xmax
                (4, 3.0)

                ```
        """
        reader = source if isinstance(source, Reader) else FORMATS.open(source)
        header = reader.header
        if header is None:
            raise ValueError(
                f"{reader.source!s} does not say where its points are without reading them, which a catalog has to "
                "know; write it as LAZ or COPC first"
            )
        return cls(reader, BBox.of(header.bounds) if header.count else None, int(header.count), dimensions)

    def read(self) -> PointRecords:
        """Read every point.

        Returns:
            The points, with the attributes asked for when the file was opened.

        Examples:
            - Two of them are enough to see it:
                ```python
                >>> import tempfile
                >>> x = np.arange(4.0)
                >>> path = PointCloud(x, x * 0, x).to_file(Path(tempfile.mkdtemp()) / "line.laz")
                >>> CatalogFile.open(path).read().z.tolist()
                [0.0, 1.0, 2.0, 3.0]

                ```
        """
        return self.reader.read(self.dimensions)

    def chunks(self, size: int = _CHUNK) -> Iterator[PointRecords]:
        """Read the points in parts, or whole when the format has no parts. There is always at least one table.

        Args:
            size: how many points a part has.

        Returns:
            An iterator over the tables, in the order of the file.

        Examples:
            - A small file is one part:
                ```python
                >>> import tempfile
                >>> x = np.arange(4.0)
                >>> path = PointCloud(x, x * 0, x).to_file(Path(tempfile.mkdtemp()) / "line.laz")
                >>> [len(chunk) for chunk in CatalogFile.open(path).chunks()]
                [4]

                ```
        """
        if self.count and isinstance(self.reader, ChunkedReader):
            yield from self.reader.iter_chunks(size, self.dimensions)
        else:
            yield self.read()

    def within(self, box: BBox, resolution: float | None = None) -> PointRecords:
        """Read the points in a box, by the index when there is one and else by looking at all of them.

        When the box is beside the file, one point is enough to know the columns of the empty result.

        Args:
            box: the box, edges included.
            resolution: the point spacing to aim for, which takes an index.

        Returns:
            The points.

        Raises:
            ValueError: when a resolution is asked for and the file has no index.

        Examples:
            - A plain LAZ file has no index, so all its points are looked at:
                ```python
                >>> import tempfile
                >>> x = np.arange(4.0)
                >>> path = PointCloud(x, x * 0, x).to_file(Path(tempfile.mkdtemp()) / "line.laz")
                >>> CatalogFile.open(path).within(BBox(1, -1, 2, 1)).x.tolist()
                [1.0, 2.0]

                ```
        """
        if isinstance(self.reader, WindowedReader):
            return self.reader.window(Window(box, resolution, dimensions=self.dimensions))
        if resolution is not None:
            raise ValueError(f"{self.reader.source!s} has no index, so it cannot be read at a resolution")
        if not self.near(box):
            return next(self.chunks(1)).take(slice(0))
        return PointRecords.concatenate([chunk.take(box.contains(chunk.x, chunk.y)) for chunk in self.chunks()])

    def near(self, box: BBox) -> bool:
        """Whether the file may have points in a box.

        Args:
            box: the box, edges included.

        Returns:
            `False` when its extent and the box have nothing in common, or it has no points.

        Examples:
            - Told from the header:
                ```python
                >>> import tempfile
                >>> x = np.arange(4.0)
                >>> path = PointCloud(x, x * 0, x).to_file(Path(tempfile.mkdtemp()) / "line.laz")
                >>> file = CatalogFile.open(path)
                >>> file.near(BBox(3, 0, 9, 9)), file.near(BBox(4, 0, 9, 9))
                (True, False)

                ```
        """
        return self.bounds is not None and self.bounds.intersects(box)


@dataclass(frozen=True, eq=False)
class Tile:
    """A square of a catalog, with the points in it and in a rim around it.

    The squares share their edges, but every point belongs to one of them.

    Attributes:
        core: the square.
        buffer: how wide the rim is.
        files: the files that reach into either.
        grid: the squares of the catalog.
        place: which of them this is, `(row, column)`.
    """

    core: BBox
    buffer: float
    files: tuple[CatalogFile, ...]
    grid: GridGeometry
    place: tuple[int, int]

    @cached_property
    def records(self) -> PointRecords:
        """The points of the square and its rim, read on first use.

        Returns:
            The table, from every file that reaches into the square or its rim.

        Examples:
            - A square of two with a rim of one:
                ```python
                >>> import tempfile
                >>> x = np.arange(4.0)
                >>> path = PointCloud(x, x * 0, x).to_file(Path(tempfile.mkdtemp()) / "line.laz")
                >>> first, *_ = Catalog([path]).tiles(2, buffer=1)
                >>> first.records.x.tolist(), first.owned.tolist()
                ([0.0, 1.0, 2.0, 3.0], [True, True, False, False])

                ```
        """
        around = _widened(self.core, self.buffer)
        return PointRecords.concatenate([file.within(around) for file in self.files])

    @property
    def owned(self) -> np.ndarray:
        """Which of :attr:`records` belong to the square: a mask that leaves the rim out."""
        row, column = self.grid.cell_index(self.records.x, self.records.y)
        # The outermost squares also take a point that the extent in a header leaves out by a rounding error.
        return (row == self.place[0]) & (column == self.place[1])

    def run(self, operation: Operation) -> Iterator[PointRecords]:
        """Run an operation on the points and return those of the square.

        Args:
            operation: what to do.

        Returns:
            An iterator over one table, or none when no point belongs to the square.

        Examples:
            - The rim is looked at and left out of the result:
                ```python
                >>> import tempfile
                >>> x = np.arange(4.0)
                >>> path = PointCloud(x, x * 0, x).to_file(Path(tempfile.mkdtemp()) / "line.laz")
                >>> from pointclouds.ops.filter import AttributeRange
                >>> first, *_ = Catalog([path]).tiles(2, buffer=1)
                >>> [part.x.tolist() for part in first.run(AttributeRange("z", 1, 9))]
                [[1.0]]

                ```
        """
        owned = self.owned
        if owned.any():
            yield _run_on(self.records, owned, operation)


@dataclass(frozen=True, eq=False)
class _WholeFile:
    """A file as a part to work on, with a rim of points from the files around it.

    Attributes:
        file: the file.
        others: the files around it.
        buffer: how wide the rim is; `None` when every point is worked on by itself, and the file goes in chunks.
    """

    file: CatalogFile
    others: tuple[CatalogFile, ...] = ()
    buffer: float | None = None

    def run(self, operation: Operation) -> Iterator[PointRecords]:
        """Run an operation on the file and return its own points."""
        if self.buffer is None:
            yield from (operation.apply(chunk) for chunk in self.file.chunks())
            return
        own = self.file.read()
        rims = []
        if self.file.bounds is not None:
            around = _widened(self.file.bounds, self.buffer)
            rims = [other.within(around) for other in self.others]
        together = PointRecords.concatenate([own, *rims])
        yield _run_on(together, np.arange(len(together)) < len(own), operation)


def _run_on(records: PointRecords, owned: np.ndarray, operation: Operation) -> PointRecords:
    """Run an operation on some points and return what became of a part of them.

    They are marked by a column, which every operation carries along as it does any other, so it does not matter whether
    the operation drops, reorders or moves them.

    Args:
        records: the points and their surroundings.
        owned: which of them the result is about.
        operation: what to do.

    Returns:
        The result for the owned points, without the mark.
    """
    result = operation.apply(records.with_columns(**{_OWN: owned}))
    kept = result.take(result.column(_OWN).astype(bool))
    return kept.select([name for name in kept.attributes if name != _OWN])


def _widened(box: BBox, buffer: float) -> BBox:
    """Return a box with a rim, and a hair more: what lies exactly on the edge must not be lost to rounding."""
    margin = buffer + 1e-9 * max(1.0, *map(abs, box))
    return BBox(box.xmin - margin, box.ymin - margin, box.xmax + margin, box.ymax + margin)


class Catalog:
    """Many files read and processed as one cloud.

    It is built from the headers, so it costs little however large the files are. They have to be in one CRS.

    Attributes:
        files: the files, in the order given. Every result that has an order follows it.

    Examples:
        - Two tiles of a survey, and the ground of both as one grid:
            ```python
            >>> import tempfile
            >>> from pointclouds.ops.filter import AttributeIn
            >>> folder = Path(tempfile.mkdtemp())
            >>> for start in (0, 100):
            ...     x = np.arange(start, start + 100.0)
            ...     tile = PointCloud(x, x * 0, x, classification=np.where(x % 2, 2, 5))
            ...     _ = tile.to_file(folder / f"{start:03}.laz")
            >>> catalog = Catalog.from_directory(folder)
            >>> len(catalog), catalog.count, catalog.bounds.width
            (2, 200, 199.0)
            >>> ground = AttributeIn("classification", 2)
            >>> dtm = catalog.to_grid(cell_size=100, aggregate="max", operation=ground, bounds=(0, 0, 200, 100))
            >>> dtm.array.tolist()
            [[99.0, 199.0]]
            >>> PointCloud.read_file(catalog.to_file(folder / "ground.laz", ground)).count
            100

            ```
    """

    def __init__(self, sources: Iterable[Any], *, dimensions: Iterable[str] | None = None) -> None:
        """Read the headers.

        Args:
            sources: paths, URLs or readers.
            dimensions: the attributes to read from every file; `None` for all. Files that do not have the same ones can
                be joined by naming those they share. Only standard dimensions can be named, not extra ones.

        Raises:
            UnknownDimensionError: when a dimension is not a standard one. It is also a `KeyError`.
            ValueError: when a source is not a point cloud, has no header, or is in another CRS than the first.
            FileNotFoundError: when a file is not there.
        """
        wanted = None if dimensions is None else Window(dimensions=dimensions).dimensions
        self.files = tuple(CatalogFile.open(source, wanted) for source in sources)
        for file in self.files[1:]:
            if not same_crs(self._crs_of(file), self.crs):
                raise ValueError(
                    f"the files are not in one CRS: {self.files[0].reader.source!s} is in {self._shown(self.crs)} and "
                    f"{file.reader.source!s} in {self._shown(self._crs_of(file))}"
                )

    @classmethod
    def from_directory(
        cls, path: str | Path, pattern: str = "*.la[sz]", *, dimensions: Iterable[str] | None = None
    ) -> Catalog:
        """Collect the files of a directory.

        Args:
            path: the directory.
            pattern: which files, as :meth:`pathlib.Path.glob` understands it; `"**/*.laz"` looks in subdirectories too.
            dimensions: the attributes to read from every file, of the standard ones; `None` for all.

        Returns:
            The catalog, its files sorted by path.

        Raises:
            FileNotFoundError: when there is no such file.
        """
        found = sorted(Path(path).glob(pattern))
        if not found:
            raise FileNotFoundError(f"no file in {path!s} matches {pattern!r}")
        return cls(found, dimensions=dimensions)

    @staticmethod
    def _crs_of(file: CatalogFile) -> CRS | None:
        """Return the CRS a file names."""
        return None if file.reader.header is None else file.reader.header.crs

    @staticmethod
    def _shown(crs: CRS | None) -> str:
        """Return a CRS as a message shows it."""
        return "no CRS it names" if crs is None else crs.to_string()

    def __len__(self) -> int:
        """Return how many files there are."""
        return len(self.files)

    def __repr__(self) -> str:
        """Describe the catalog without reading a point."""
        crs = None if self.crs is None else self.crs.to_string()
        return f"Catalog(files={len(self)}, count={self.count}, crs={crs!r})"

    @property
    def count(self) -> int:
        """How many points the files have together."""
        return sum(file.count for file in self.files)

    @property
    def crs(self) -> CRS | None:
        """The CRS of the files, or `None` when they name none."""
        return self._crs_of(self.files[0]) if self.files else None

    @property
    def bounds(self) -> BBox:
        """The extent of all points.

        Raises:
            ValueError: when there are none.
        """
        boxes = np.array([tuple(file.bounds) for file in self.files if file.bounds is not None])
        if not len(boxes):
            raise ValueError("a catalog without points has no bounds")
        return BBox(*boxes[:, :2].min(axis=0).tolist(), *boxes[:, 2:].max(axis=0).tolist())

    def read(self) -> PointCloud:
        """Read every point of every file into one cloud.

        Returns:
            The cloud, its points in the order of the files.

        Raises:
            ValueError: when the files do not have the same attributes; name those they share with `dimensions=`.
        """
        return self._cloud([file.read() for file in self.files])

    def window(self, bbox: BBox | Iterable[float], *, resolution: float | None = None) -> PointCloud:
        """Read the points in a box, from every file that reaches into it.

        A COPC file or an EPT dataset is read by its index. Of any other file all points are looked at, a part at a
        time.

        Args:
            bbox: `(xmin, ymin, xmax, ymax)` in the CRS of the files, edges included.
            resolution: the point spacing to aim for. Every file then has to have an index.

        Returns:
            The cloud; empty when there is nothing in the box.

        Raises:
            ValueError: when the box is malformed, or a resolution is asked of a file without an index.
        """
        box = BBox.of(tuple(bbox), finite=True)
        parts = [file.within(box, resolution) for file in self.files if file.near(box)]
        return self._cloud(parts or [file.within(box) for file in self.files[:1]])

    def _cloud(self, parts: list[PointRecords]) -> PointCloud:
        """Return parts as one cloud, which knows how the files stored them."""
        return PointCloud.from_records(PointRecords.concatenate(parts), encoding=self._encoding)

    @property
    def _encoding(self) -> Encoding | None:
        """How to store the points of all files in one."""
        return Encoding.common(file.reader.encoding for file in self.files if file.count)

    def tiles(self, size: float, *, buffer: float = 0.0) -> Iterator[Tile]:
        """Cut the extent into squares, for work that is done one square at a time.

        Args:
            size: the side of a square, in CRS units. The first starts at the lowest x and the highest y.
            buffer: how much to read around each square, for work that looks at the surroundings of a point.

        Returns:
            An iterator over the squares that a file reaches into, row by row from the north-west. Their points are read
            when they are asked for.

        Raises:
            ValueError: when the size is not a positive, finite number, or the buffer is negative.

        Examples:
            - Every point is in one square, however wide the rim:
                ```python
                >>> import tempfile
                >>> x = np.arange(100.0)
                >>> path = PointCloud(x, x * 0, x).to_file(Path(tempfile.mkdtemp()) / "line.laz")
                >>> [(len(tile.records), int(tile.owned.sum())) for tile in Catalog([path]).tiles(50, buffer=5)]
                [(56, 50), (55, 50)]

                ```
        """
        if not 0 <= buffer < np.inf:
            raise ValueError(f"buffer must be a finite number from zero up; got {buffer!r}")
        return self._cut(require_positive("size", size), buffer)

    def _cut(self, size: float, buffer: float) -> Iterator[Tile]:
        """Go through the squares.

        Args:
            size: see :meth:`tiles`.
            buffer: see :meth:`tiles`.

        Returns:
            An iterator over them.
        """
        if not self.count:
            return
        xmin, ymin, xmax, ymax = self.bounds
        # An extent without an area, such as that of a single point, still takes one square.
        grid = GridGeometry.from_extent((xmin, ymin, max(xmax, xmin + size / 2), max(ymax, ymin + size / 2)), size)
        for row, column in itertools.product(*map(range, grid.shape)):
            left, top = grid.extent.xmin + column * size, grid.extent.ymax - row * size
            core = BBox(left, top - size, left + size, top)
            around = _widened(core, buffer)
            if files := tuple(file for file in self.files if file.near(around)):
                yield Tile(core, buffer, files, grid, (row, column))

    def apply(
        self, operation: Operation, *, tile_size: float | None = None, executor: Executor | None = None
    ) -> Iterator[PointRecords]:
        """Run an operation over all points, a part at a time.

        How depends on what the operation needs to see. When it decides every point by itself, the files are read in
        chunks. When it looks at the surroundings of a point, each file is read whole, with a rim from the files around
        it as wide as the operation looks, so that the result is the one the whole cloud would give.

        Args:
            operation: what to do, such as a :class:`~pointclouds.ops.pipeline.Pipeline`.
            tile_size: work on squares of this side and not on whole files, for files that are too large to be in
                memory. The results then come square by square. It has no effect on an operation that works in chunks.
            executor: where to do the work, such as a :class:`~concurrent.futures.ProcessPoolExecutor`; `None` for here.
                The results are the same and come in the same order. On Linux before Python 3.14 a process pool forks
                unless it is told not to, which does not go with the threads that decompress LAZ. Give it
                `mp_context=multiprocessing.get_context("spawn")` there.

        Returns:
            An iterator over the results. Without `tile_size` they are, one after another, what the operation gives for
            all files merged. They can go to :meth:`~pointclouds.ops.grid.Gridder.grid_chunks` or the
            :class:`~pointclouds.io.base.Sink` of a file, which :meth:`to_grid` and :meth:`to_file` do.

        Raises:
            ValueError: at once, when the operation has to see the whole cloud, or the executor forks.

        Examples:
            - Leave out a point with no other near it, in a line that is cut in two:
                ```python
                >>> import tempfile
                >>> from pointclouds.ops.outliers import RadiusOutlier
                >>> folder = Path(tempfile.mkdtemp())
                >>> for name, x in (("a", [0.0, 1.0, 2.0]), ("b", [3.0, 9.0])):
                ...     _ = PointCloud(np.array(x), np.zeros(len(x)), np.zeros(len(x))).to_file(folder / f"{name}.laz")
                >>> keep = ~RadiusOutlier(radius=1.0, min_neighbours=1)
                >>> [part.x.tolist() for part in Catalog.from_directory(folder).apply(keep)]
                [[0.0, 1.0, 2.0], [3.0]]

                ```
        """
        if operation.scope is Scope.GLOBAL:
            raise ValueError(
                f"{operation.label} has to see the whole cloud, so it cannot run on a part of it; if everything fits "
                "in memory, use catalog.read().apply(...)"
            )
        # The start method is known only to the pool; one that has no such attribute does not fork.
        context = getattr(executor, "_mp_context", None)
        if context is not None and context.get_start_method() == "fork":
            raise ValueError(
                "a process pool that forks can wait forever: the threads that decompress LAZ do not survive a fork; "
                "create it with mp_context=multiprocessing.get_context('spawn')"
            )
        parts: Iterable[Tile | _WholeFile]
        if operation.scope is Scope.POINT:
            parts = map(_WholeFile, self.files)
        elif tile_size is not None:
            parts = self.tiles(tile_size, buffer=operation.halo)
        else:
            parts = [_WholeFile(file, self._around(file, operation.halo), operation.halo) for file in self.files]
        if executor is None:
            return itertools.chain.from_iterable(part.run(operation) for part in parts)
        return self._in_order(executor, [(part.run, operation) for part in parts])

    def _around(self, file: CatalogFile, buffer: float) -> tuple[CatalogFile, ...]:
        """Return the other files that reach into the rim of a file."""
        if file.bounds is None:
            return ()
        around = _widened(file.bounds, buffer)
        return tuple(other for other in self.files if other is not file and other.near(around))

    @staticmethod
    def _in_order(
        executor: Executor, work: Iterable[tuple[Callable[[Operation], Iterator[PointRecords]], Operation]]
    ) -> Iterator[PointRecords]:
        """Do work elsewhere and give the results in the order of the work.

        No more is handed out than there are processors, so that results do not pile up while the first is waited for.
        """
        waiting: deque[Future[list[PointRecords]]] = deque()
        try:
            for run, operation in work:
                waiting.append(executor.submit(_collect, run, operation))
                if len(waiting) > (os.cpu_count() or 1):
                    yield from waiting.popleft().result()
            while waiting:
                yield from waiting.popleft().result()
        finally:
            for future in waiting:
                future.cancel()

    def to_file(
        self,
        path: str | Path,
        operation: Operation | None = None,
        *,
        tile_size: float | None = None,
        executor: Executor | None = None,
        **options: Any,
    ) -> Path:
        """Write all points, or what an operation makes of them, to one file.

        `.las` and `.laz` are written a part at a time. For any other format, COPC among them, the result has to fit in
        memory.

        Args:
            path: the file to write; its suffix decides the format. It can be one of the files read.
            operation: what to do first; `None` for nothing.
            tile_size: see :meth:`apply`.
            executor: see :meth:`apply`.
            **options: those of the format, such as `scales` for LAS.

        Returns:
            The path written.

        Raises:
            ValueError: when the operation has to see the whole cloud, the files do not have the same attributes, or no
                format is written with that suffix.
        """
        parts = self._parts(operation, tile_size, executor)
        encoding = self._encoding
        if encoding is not None and operation is not None and operation.moves:
            encoding = encoding.after_moving()
        first = next(parts, None)
        if first is None:
            raise ValueError("a catalog without files has nothing to write")
        # The first part with points says where to number them from. Those without have nothing to write either.
        first = next((part for part in itertools.chain([first], parts) if len(part)), first)
        if encoding is not None and not same_crs(first.crs, self.crs):
            encoding = encoding.after_moving(first.crs)
        writer = FORMATS.writer_for(path, records=first)
        if not isinstance(writer, ChunkedWriter):
            return writer.write(PointRecords.concatenate([first, *parts]), path, encoding, **options)
        with writer.open(path, first, encoding, **options) as sink:
            for part in itertools.chain([first], parts):
                sink.write(part)
        return Path(path)

    def to_grid(
        self,
        *,
        cell_size: float,
        aggregate: str | Aggregator = "mean",
        operation: Operation | None = None,
        bounds: BBox | tuple[float, float, float, float] | None = None,
        nodata: float = np.nan,
        dimension: str = "z",
        tile_size: float | None = None,
        executor: Executor | None = None,
    ) -> Surface:
        """Grid all points, or what an operation makes of them, without having them in memory together.

        Args:
            cell_size: the cell edge length in CRS units.
            aggregate: `"min"`, `"max"`, `"mean"`, `"count"` or `"idw"`, or an aggregator that can be worked out in
                parts.
            operation: what to do first, such as keeping the ground; `None` for nothing.
            bounds: the extent of the grid; `None` for that of the files.
            nodata: what an empty cell holds.
            dimension: the column to grid.
            tile_size: see :meth:`apply`.
            executor: see :meth:`apply`.

        Returns:
            The surface :meth:`PointCloud.to_grid <pointclouds.points.PointCloud.to_grid>` gives for all points.

        Raises:
            ValueError: when the aggregate needs all values of a cell at once, or the operation the whole cloud; or when
                the operation moves the points and no bounds say where to.
        """
        if bounds is None and operation is not None and operation.moves:
            raise ValueError("the operation moves the points, so the extent of the files is not theirs; pass bounds=")
        geometry = GridGeometry.from_extent(self.bounds if bounds is None else bounds, cell_size)
        gridder = Gridder.parse(aggregate, nodata=nodata, dimension=dimension)
        return gridder.grid_chunks(self._parts(operation, tile_size, executor), geometry)

    def _parts(
        self, operation: Operation | None, tile_size: float | None, executor: Executor | None
    ) -> Iterator[PointRecords]:
        """Return the points in parts, worked on or as they are.

        Args:
            operation: what to do first, or `None`.
            tile_size: see :meth:`apply`.
            executor: see :meth:`apply`.

        Returns:
            An iterator over the parts.
        """
        if operation is None:
            return itertools.chain.from_iterable(file.chunks() for file in self.files)
        return iter(self.apply(operation, tile_size=tile_size, executor=executor))


def _collect(run: Callable[[Operation], Iterator[PointRecords]], operation: Operation) -> list[PointRecords]:
    """Do the work of a part. It is a function because another process has to find it by name."""
    return list(run(operation))
