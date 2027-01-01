"""The :class:`PointCloud` container.

A point cloud is held as parallel 1-D arrays - index `i` selects the i-th point across every field - so a filter
or decimation stays aligned across coordinates and attributes. This module is the nucleus of the package and must
import with the core dependency set alone (numpy / laspy / pyproj); it must never import GDAL or pyramids.

Reading is **header-first** (T-8). :meth:`PointCloud.read_file` opens a file and, by default, reads only its
header: `crs`, `bounds`, `count` and `dimensions` answer immediately, at a cost independent of the file's
size. The record arrays decompress on first access to `x` / `y` / `z` or to any attribute array, or eagerly
via :meth:`PointCloud.load`. The distinction that matters, and the reason `count` is not an alias for `len`:

- `cloud.count` is the header's point count - free, no records read.
- `len(cloud)` is how many points are **in memory**, so on a lazy cloud it forces the read.

Reading can also be **windowed** (T-16). :meth:`PointCloud.read_window` - and `read_file(bbox=, resolution=)`,
which delegates to it - asks a COPC file's octree for only the points inside a bounding box, or only a coarse
enough level of detail, instead of decompressing the whole cloud and masking it afterwards. A windowed cloud is
eager and carries no header, so its `count` and `bounds` describe the window rather than the file.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pyproj import CRS

from pointclouds._crs import as_crs
from pointclouds.classify.ground import GroundClassifier
from pointclouds.geometry import GridGeometry, Mesh, Surface
from pointclouds.io.base import FORMATS, ChunkedReader, Encoding, FileObject, Header, Reader, Window, WindowedReader
from pointclouds.ops.aggregate import Aggregator
from pointclouds.ops.base import Operation, Selector
from pointclouds.ops.boundary import ConcaveHull
from pointclouds.ops.clip import Region
from pointclouds.ops.decimate import Sampler
from pointclouds.ops.filter import AttributeSelector
from pointclouds.ops.grid import Gridder
from pointclouds.ops.reproject import Reprojection
from pointclouds.ops.summary import CloudSummary, Inspector, Problem
from pointclouds.ops.triangulate import Triangulator
from pointclouds.records import PointRecords

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["PointCloud"]


class PointCloud:
    """In-memory point cloud: parallel per-dimension arrays plus a CRS.

    The constructor builds an eager cloud from arrays already in hand. To read a file, use
    :meth:`read_file`, which is header-first and loads records only when they are asked for, or
    :meth:`read_window` to pull back only part of a COPC cloud.

    A subclass keeps its type through every operation. For that its constructor must accept `x`, `y`, `z` and
    `crs` alone; anything else it takes needs a default.

    Attributes:
        x: `(N,)` float64 x-coordinates.
        y: `(N,)` float64 y-coordinates.
        z: `(N,)` float64 z-coordinates.
        intensity: `(N,)` uint16 return intensity, or empty when the file/caller carried none. This and every other
            standard dimension keeps the type of a file, structured array or data frame whose values its own would not
            hold, such as an intensity between 0 and 1. Arrays given here are cast.
        classification: `(N,)` uint8 ASPRS class codes, or empty.
        return_number: `(N,)` uint8 return-number-within-pulse, or empty.
        crs: a :class:`pyproj.CRS`, or `None` when no SRS is known.

    Examples:
        >>> import numpy as np
        >>> cloud = PointCloud(x=np.arange(3.0), y=np.zeros(3), z=np.array([1.0, 2.0, 3.0]))
        >>> len(cloud), cloud.count
        (3, 3)
        >>> cloud.to_array(("X", "Z")).shape
        (3, 2)
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        *,
        crs: CRS | str | int | None = None,
        **attributes: np.ndarray | None,
    ) -> None:
        """Build a cloud from arrays, rejecting coordinate arrays that disagree in length.

        Any per-point attribute is passed by keyword: the standard LAS dimensions (`intensity`,
        `classification`, `return_number`, `number_of_returns`, `scan_angle`, `point_source_id`,
        `gps_time`, `red`/`green`/`blue`, `nir`, `user_data`) are cast to their canonical dtype;
        any other keyword is kept as an extra dimension of its own dtype. A `None` or zero-length attribute
        means "absent", and is simply not carried: it does not appear in :attr:`attributes`, and its property
        reads as an empty array.

        Args:
            x: `(N,)` x-coordinates.
            y: `(N,)` y-coordinates.
            z: `(N,)` z-coordinates.
            crs: a :class:`pyproj.CRS`, or anything it accepts (an authority string, WKT, an integer EPSG code),
                or `None`.
            **attributes: per-point arrays by dimension name, e.g. `classification=...`, `gps_time=...`.

        Raises:
            ValueError: if `x`, `y` and `z` do not all share one length, or if an attribute array is
                neither empty (absent) nor exactly one value per point.
        """
        self._records: PointRecords | None = PointRecords(x, y, z, attributes, crs=crs)
        self._reader: Reader | None = None
        self._encoding: Encoding | None = None

    @classmethod
    def from_records(cls, records: PointRecords, *, encoding: Encoding | None = None) -> PointCloud:
        """Wrap a point table as a cloud, the inverse of :attr:`records`.

        It goes through the constructor, so a subclass's own `__init__` runs, and then adopts the table itself -
        already validated, and carrying any spatial index it has built.

        Args:
            records: the points, with their CRS.
            encoding: how the file they came from stored them, which :meth:`to_file` follows; a reader has it as its
                `encoding`.

        Returns:
            A loaded cloud of this class holding `records`.

        Examples:
            - What an operation or a reader returns, as a cloud:
                ```python
                >>> import numpy as np
                >>> from pointclouds.records import PointRecords
                >>> records = PointRecords(np.arange(3.0), np.zeros(3), np.zeros(3), crs="EPSG:28992")
                >>> cloud = PointCloud.from_records(records)
                >>> cloud.count, cloud.crs.to_epsg()
                (3, 28992)

                ```
        """
        cloud = cls(x=records.x, y=records.y, z=records.z, crs=records.crs)
        cloud._records, cloud._encoding = records, encoding
        return cloud

    @classmethod
    def _lazy(cls, reader: Reader) -> PointCloud:
        """Build a cloud that reads its records on first use.

        Args:
            reader: what to read them from, and what the header is asked of until then.

        Returns:
            A cloud with no records in memory.
        """
        cloud = cls(x=np.empty(0), y=np.empty(0), z=np.empty(0))
        cloud._records, cloud._reader, cloud._encoding = None, reader, reader.encoding
        return cloud

    @property
    def _header(self) -> Header | None:
        """The header of the source, when there is one that has one."""
        return None if self._reader is None else self._reader.header

    @classmethod
    def read_file(
        cls,
        path: str | Path,
        *,
        lazy: bool | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        resolution: float | None = None,
        level: int | range | None = None,
    ) -> PointCloud:
        """Open a file of any format the package reads.

        Those are LAS, LAZ, COPC, EPT, `.ply` and `.splat` with Gaussian splats, and `.ply`, `.pcd`, `.xyz`, `.txt` and
        `.csv` with plain points.

        Args:
            path: the file to read, or for an EPT dataset its directory, its `ept.json` or a URL to either. An open
                file object is taken for COPC.
            lazy: when left unset or `True` only the header is read and the record arrays decompress on first
                access; `False` reads the records immediately. Only LAS, LAZ, COPC and EPT have a header that can be
                read first. Any other format is always read at once, and a windowed read *is* the read, so passing
                `lazy` with either is refused rather than silently ignored.
            bbox: `(xmin, ymin, xmax, ymax)` in the file's CRS. Passing it makes this a windowed read, which
                requires a COPC file or an EPT dataset - see :meth:`read_window`.
            resolution: target point spacing; makes this a windowed read. Mutually exclusive with `level`.
            level: an exact octree level or a `range` of them; makes this a windowed read. Mutually exclusive
                with `resolution`.

        Returns:
            A cloud carrying the file's header metadata, and - unless `lazy` is `False` - its points. With a
            window, whatever :meth:`read_window` returns.

        Raises:
            FileNotFoundError: when the path does not exist.
            ValueError: when no format reads the file (the message lists the suffixes that are read); when `lazy` is
                passed together with a window argument or for a format without a header; or, for a windowed read,
                anything :meth:`read_window` rejects.

        Examples:
            Without a window the read is header-first: the metadata costs nothing and the records wait:

            >>> cloud = PointCloud.read_file("examples/data/sample.laz")  # doctest: +SKIP
            >>> cloud.count, cloud.crs is not None  # header only - no records touched  # doctest: +SKIP
            (400, True)
            >>> cloud.loaded  # doctest: +SKIP
            False

            Passing a window makes it a COPC read instead, and the cloud comes back already populated:

            >>> window = PointCloud.read_file(  # doctest: +SKIP
            ...     "examples/data/sample.copc.laz", bbox=(155000, 463000, 155020, 463020)
            ... )
            >>> window.count, window.loaded  # doctest: +SKIP
            (121, True)
        """
        windowed = not (bbox is None and resolution is None and level is None)
        if windowed and lazy is None:
            return cls.read_window(path, bbox=bbox, resolution=resolution, level=level)
        cloud = cls._lazy(FORMATS.reader_for(path))
        if lazy is not None and (windowed or cloud._header is None):
            why = "a window is always read at once" if windowed else "nothing is known of it before it is read"
            raise ValueError(f"lazy has no meaning for {cloud.source!s} here: {why}")
        # Unset means lazy, as far as there is a header that answers until the points are asked for.
        return cloud.load() if lazy is False or cloud._header is None else cloud

    @classmethod
    def read_window(
        cls,
        source: str | os.PathLike[str] | FileObject,
        *,
        bbox: tuple[float, float, float, float] | None = None,
        resolution: float | None = None,
        level: int | range | None = None,
        dimensions: tuple[str, ...] | None = None,
    ) -> PointCloud:
        """Read only part of a cloud-optimised source - a COPC file or an EPT dataset - using its octree.

        This is the path a large cloud is meant to be read through: `bbox` prunes the octree to the nodes
        whose cube overlaps the box, and `resolution` stops the descent at the coarsest level that still
        satisfies it. Reading the whole thing and masking it afterwards costs the full decode; this does not.

        The returned cloud is **eager and header-less**: :attr:`count` and :attr:`bounds` describe the points
        actually read, not the file they came from. For the source's own count and bounds, open it with
        :meth:`read_file`, which reads the header only.

        Args:
            source: a COPC file (path or open file object) or an EPT dataset (path or URL to the directory or
                its `ept.json`). A remote source goes through `fsspec` (the `[cloud]` extra).
            bbox: `(xmin, ymin, xmax, ymax)` in the source's CRS. 2-D: the full z range is kept.
            resolution: target point spacing, measured against the octree's root spacing (COPC) or `span`
                (EPT). Mutually exclusive with `level`.
            level: the level-of-detail knob. For COPC, an exact octree level or a `range`. For EPT, an `int`
                read as a maximum depth (`0` = root), inclusive; a `range` is not accepted for EPT. Mutually
                exclusive with `resolution`.
            dimensions: which attribute arrays to carry, case-insensitive. `None` reads every mapped
                dimension and any extra (`ExtraBytes`) dimension the source's LAZ data carries. `x` / `y` /
                `z` are always read whatever is asked for, since a cloud needs its coordinates. Selects what is
                returned, not what is decoded.

        Returns:
            A cloud holding only the selected points, with the source's CRS. A window that selects nothing gives
            an empty cloud, whose :attr:`count` is `0`.

        Raises:
            FileNotFoundError: when the path does not exist.
            ValueError: when the source is malformed for its kind; when `bbox` is malformed; when
                `resolution` is not positive; when `resolution` and `level` are both given; or when
                `level` is a `range` against an EPT source.

        Examples:
            A box reads a corner of the cloud, and the resulting cloud describes the window it holds:

            >>> window = PointCloud.read_window(  # doctest: +SKIP
            ...     "examples/data/sample.copc.laz", bbox=(155000, 463000, 155020, 463020)
            ... )
            >>> window.count  # 121 of the file's 1600 points  # doctest: +SKIP
            121

            An EPT dataset reads the same way, by directory:

            >>> coarse = PointCloud.read_window("examples/data/sample-ept", resolution=50.0)  # doctest: +SKIP
            >>> coarse.count, coarse.crs.to_epsg()  # doctest: +SKIP
            (100, 28992)
        """
        window = Window(bbox, resolution, level, dimensions)
        reader = FORMATS.reader_for(source, WindowedReader)
        return cls.from_records(reader.window(window), encoding=reader.encoding)

    @classmethod
    def iter_chunks(
        cls,
        path: str | Path,
        points_per_iteration: int = 1_000_000,
        *,
        crs: CRS | str | int | None = None,
    ) -> Iterator[PointCloud]:
        """Stream a plain LAS/LAZ file as a sequence of eager clouds, a fixed number of points at a time.

        For a large non-indexed tile that will not fit in memory at once. Each yielded cloud is eager and holds
        one chunk; the whole file is never materialised. For spatial (rather than linear) access to a large
        cloud, use COPC/EPT and :meth:`read_window` instead.

        Args:
            path: the LAS/LAZ file to stream.
            points_per_iteration: how many points each yielded cloud holds (the last holds the remainder).
            crs: the CRS to attach to each chunk; `None` reads it from the file header once, up front.

        Yields:
            One eager :class:`PointCloud` per chunk, in file order.

        Raises:
            FileNotFoundError: when the path does not exist.
            ValueError: when the file's format cannot be read in chunks, or `points_per_iteration` is not positive.

        Examples:
            - Count the ground points of a file without holding it in memory:
                ```python
                >>> import tempfile
                >>> from pathlib import Path
                >>> import numpy as np
                >>> cloud = PointCloud(x=np.arange(5.0), y=np.zeros(5), z=np.zeros(5), classification=[2, 1, 2, 2, 5])
                >>> path = cloud.to_file(Path(tempfile.mkdtemp()) / "five.laz")
                >>> sum(len(chunk.filter(classification=2)) for chunk in PointCloud.iter_chunks(path, 2))
                3

                ```
        """
        given = as_crs(crs)
        reader = FORMATS.reader_for(path, ChunkedReader)
        for records in reader.iter_chunks(points_per_iteration):
            records = records if given is None else records.with_crs(given)
            yield cls.from_records(records, encoding=reader.encoding)

    def to_file(
        self,
        path: str | Path,
        *,
        scales: tuple[float, float, float] | None = None,
        offsets: tuple[float, float, float] | None = None,
    ) -> Path:
        """Write this cloud to `path`, the suffix picking the format.

        Those are `.las`, `.laz`, `.copc.laz`, `.ply`, `.pcd`, `.xyz`, `.txt`, `.csv` and `.splat`. A lazy cloud is
        loaded first.

        For `.las`, `.laz` and `.copc.laz` the point format is chosen from the attributes present (RGB or NIR preserved)
        and extra (`ExtraBytes`) dimensions are written back as their own; `scales`/`offsets` tune the LAS quantisation.
        Left out, a cloud that came from a LAS, COPC or EPT source is written on the grid it was stored on, so a file
        that is read, filtered and written keeps every coordinate to the last digit.

        For `.splat` the cloud must carry the splat attributes (`scale`, `rotation`, `opacity`, `color`). A `.ply` holds
        splats when it does, and plain points otherwise.

        Args:
            path: destination file; its suffix decides the format.
            scales: LAS only - the per-axis quantisation step stored in the header. `None` uses that of the source, and
                a centimetre for a cloud without one or reprojected from it (1e-7 degrees for longitude and latitude).
            offsets: LAS only - the per-axis header offset; `None` uses that of the source while the points fit around
                it, and else the whole number at or below each axis's minimum.

        Returns:
            The path written, as a :class:`~pathlib.Path`.

        Raises:
            ValueError: when no format is written with that suffix (the message lists those that are); for `.splat`,
                when the cloud does not carry the splat attributes; for LAS, when a point has no place, such as one
                :meth:`to_crs` masked, or when a field of whole numbers would get a fraction, such as an intensity of
                0.5.
            OverflowError: for LAS, when a value is beyond the type of its field, such as an intensity of 70,000, or a
                coordinate is out of reach of the given `scales` and `offsets`.

        Examples:
            >>> import numpy as np
            >>> cloud = PointCloud(x=np.arange(3.0), y=np.zeros(3), z=np.zeros(3),
            ...                    classification=np.array([2, 2, 5], dtype=np.uint8))
            >>> out = cloud.to_file("round_trip.laz")  # doctest: +SKIP
            >>> PointCloud.read_file(out).classification.tolist()  # doctest: +SKIP
            [2, 2, 5]
        """
        writer = FORMATS.writer_for(path, records=self.records)
        options: dict[str, Any] = {"scales": scales, "offsets": offsets}
        known = {name: options[name] for name in writer.options & set(options)}
        return writer.write(self.records, path, self._encoding, **known)

    def load(self) -> PointCloud:
        """Read this cloud's record arrays if they are not in memory yet.

        Returns:
            `self`, so a read can be chained (`PointCloud.read_file(p).load()`).

        Examples:
            - A cloud read from a file is lazy until something needs its points:
                ```python
                >>> import tempfile
                >>> from pathlib import Path
                >>> import numpy as np
                >>> three = PointCloud(x=np.arange(3.0), y=np.zeros(3), z=np.zeros(3))
                >>> cloud = PointCloud.read_file(three.to_file(Path(tempfile.mkdtemp()) / "three.las"))
                >>> cloud.loaded, cloud.load().loaded
                (False, True)

                ```
        """
        if self._records is None:
            assert self._reader is not None  # noqa: S101 - a cloud has its records or what reads them
            self._records = self._reader.read()
        return self

    @property
    def records(self) -> PointRecords:
        """The cloud's point table, loading the records first if needed.

        This is the :class:`~pointclouds.records.PointRecords` behind the cloud: the coordinates, the attributes
        and the CRS in one object, which is what the operations work on.

        Examples:
            - The table holds the same arrays the cloud exposes:
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(x=np.arange(3.0), y=np.zeros(3), z=np.zeros(3), intensity=np.array([1, 2, 3]))
                >>> cloud.records.names
                ('x', 'y', 'z', 'intensity')
                >>> cloud.records.x is cloud.x
                True

                ```
        """
        self.load()
        assert self._records is not None  # noqa: S101 - load() either sets it or raises
        return self._records

    @property
    def loaded(self) -> bool:
        """Whether the record arrays are in memory. Reading this never triggers a load."""
        return self._records is not None

    @property
    def source(self) -> Path | str | FileObject | None:
        """What :meth:`read_file` was given: a path, a URL as text, or an open file.

        `None` for a cloud built from arrays, for a window and for the result of an operation.
        """
        source = None if self._reader is None else self._reader.source
        return Path(source) if isinstance(source, str | os.PathLike) and "://" not in str(source) else source

    @property
    def x(self) -> np.ndarray:
        """`(N,)` float64 x-coordinates, loading the records first if needed."""
        return self.records.x

    @property
    def y(self) -> np.ndarray:
        """`(N,)` float64 y-coordinates, loading the records first if needed."""
        return self.records.y

    @property
    def z(self) -> np.ndarray:
        """`(N,)` float64 z-coordinates, loading the records first if needed."""
        return self.records.z

    def _attribute(self, name: str) -> np.ndarray:
        """Return the attribute array named `name`, loading first, or an empty array of its dtype when absent.

        Args:
            name: a canonical attribute name.

        Returns:
            The `(N,)` array, or a zero-length array of the canonical dtype when the cloud does not carry it.
        """
        return self.records.get(name)

    @property
    def intensity(self) -> np.ndarray:
        """`(N,)` uint16 return intensity (empty when absent), loading the records first if needed."""
        return self._attribute("intensity")

    @property
    def classification(self) -> np.ndarray:
        """`(N,)` uint8 ASPRS class codes (empty when absent), loading the records first if needed."""
        return self._attribute("classification")

    @property
    def return_number(self) -> np.ndarray:
        """`(N,)` uint8 return numbers (empty when absent), loading the records first if needed."""
        return self._attribute("return_number")

    @property
    def number_of_returns(self) -> np.ndarray:
        """`(N,)` uint8 number of returns in the pulse (empty when absent), loading the records if needed."""
        return self._attribute("number_of_returns")

    @property
    def scan_angle(self) -> np.ndarray:
        """`(N,)` int16 scan angle (empty when absent), loading the records first if needed.

        This is the LAS 1.4 `scan_angle` field (point formats 6-10, 0.006-degree increments). The legacy
        `scan_angle_rank` of formats 0-5 uses different units and is not mapped onto this field, so it reads
        back empty on a pre-1.4 file.
        """
        return self._attribute("scan_angle")

    @property
    def point_source_id(self) -> np.ndarray:
        """`(N,)` uint16 point source id (empty when absent), loading the records first if needed."""
        return self._attribute("point_source_id")

    @property
    def gps_time(self) -> np.ndarray:
        """`(N,)` float64 GPS time (empty when absent), loading the records first if needed."""
        return self._attribute("gps_time")

    @property
    def red(self) -> np.ndarray:
        """`(N,)` uint16 red channel (empty when absent), loading the records first if needed."""
        return self._attribute("red")

    @property
    def green(self) -> np.ndarray:
        """`(N,)` uint16 green channel (empty when absent), loading the records first if needed."""
        return self._attribute("green")

    @property
    def blue(self) -> np.ndarray:
        """`(N,)` uint16 blue channel (empty when absent), loading the records first if needed."""
        return self._attribute("blue")

    @property
    def nir(self) -> np.ndarray:
        """`(N,)` uint16 near-infrared channel (empty when absent), loading the records first if needed."""
        return self._attribute("nir")

    @property
    def user_data(self) -> np.ndarray:
        """`(N,)` uint8 user-data field (empty when absent), loading the records first if needed."""
        return self._attribute("user_data")

    @property
    def scale(self) -> np.ndarray:
        """`(N, 3)` per-point Gaussian-splat scale (standard deviation along the splat's own axes).

        A splat attribute, empty when the cloud carries none. Read from a `.splat`/3DGS `.ply` file in linear
        units (the 3DGS log-scale is exponentiated on read), loading the records first if needed.
        """
        return self._attribute("scale")

    @property
    def rotation(self) -> np.ndarray:
        """`(N, 4)` per-point Gaussian-splat rotation quaternion, `w` first.

        A splat attribute, empty when the cloud carries none, loading the records first if needed.
        """
        return self._attribute("rotation")

    @property
    def opacity(self) -> np.ndarray:
        """`(N,)` per-point Gaussian-splat opacity in `0-1`.

        A splat attribute, empty when the cloud carries none. The 3DGS pre-sigmoid value is passed through a
        sigmoid on read, loading the records first if needed.
        """
        return self._attribute("opacity")

    @property
    def color(self) -> np.ndarray:
        """`(N, 3)` per-point Gaussian-splat RGB color in nominally `0-1` floats.

        A splat attribute distinct from the integer ASPRS `red`/`green`/`blue` channels, empty when the cloud
        carries none, loading the records first if needed. A `.splat` color is exactly `0-1` (from bytes); a
        3DGS `.ply` color is the unclamped SH band-0 reconstruction, which can fall slightly outside `[0, 1]`.
        """
        return self._attribute("color")

    @property
    def attributes(self) -> dict[str, np.ndarray]:
        """The per-point attribute arrays by name, loading the records first if needed.

        The mapping holds only the dimensions the cloud actually carries - the standard attribute table where
        populated, plus any extra (`ExtraBytes`) dimensions. It is a fresh dict, so adding or removing a key
        does not change the cloud; the arrays inside are the cloud's own, so editing one *in place* does reach
        the cloud (copy an array first if that matters).

        Examples:
            - The mapping holds exactly the attributes the cloud was built with, standard or extra:
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(x=np.zeros(2), y=np.zeros(2), z=np.zeros(2),
                ...                    classification=np.array([2, 5], dtype=np.uint8),
                ...                    amplitude=np.array([1.5, 2.5], dtype=np.float32))
                >>> sorted(cloud.attributes)
                ['amplitude', 'classification']
                >>> cloud.attributes["classification"].tolist()
                [2, 5]

                ```
            - It is a fresh dict, so adding a key to it does not change the cloud:
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(x=np.zeros(2), y=np.zeros(2), z=np.zeros(2))
                >>> cloud.attributes["classification"] = np.ones(2)
                >>> "classification" in cloud.attributes
                False

                ```
        """
        return dict(self.records.attributes)

    @property
    def crs(self) -> CRS | None:
        """The cloud's CRS as a :class:`pyproj.CRS`, or `None`. Answers from the header; never loads records."""
        if self._records is None and self._header is not None:
            return self._header.crs
        return self.records.crs

    @property
    def count(self) -> int:
        """How many points the cloud holds, from the header when there is one.

        This is the cheap question: on a lazy cloud it answers without decompressing a single record, which is
        what `len(cloud)` cannot do. The two agree once the records are in memory.
        """
        return int(self._header.count) if self._header is not None else len(self.records)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """`(xmin, ymin, xmax, ymax)`, from the header when there is one, else computed from the arrays.

        Raises:
            ValueError: when the cloud is empty and has no header to take bounds from.
        """
        if self._header is not None:
            return self._header.bounds
        x, y = self.records.x, self.records.y
        if x.size == 0:
            raise ValueError("an empty cloud with no header has no bounds")
        return (float(x.min()), float(y.min()), float(x.max()), float(y.max()))

    @property
    def dimensions(self) -> tuple[str, ...]:
        """The dimension names available on this cloud.

        These are the coordinates and the names of :attr:`attributes`, whether the cloud was read or built from arrays,
        so every one of them can be asked for. Before the points of a file are read its header answers. An EPT dataset
        with LAZ nodes is the one source that may turn out to carry more once it is loaded.

        Examples:
            - A file read and the arrays it was written from name the same things:
                ```python
                >>> import tempfile
                >>> from pathlib import Path
                >>> import numpy as np
                >>> cloud = PointCloud(np.arange(3.0), np.zeros(3), np.zeros(3), Amplitude=np.ones(3))
                >>> cloud.dimensions
                ('X', 'Y', 'Z', 'amplitude')
                >>> back = PointCloud.read_file(cloud.to_file(Path(tempfile.mkdtemp()) / "three.las"))
                >>> back.dimensions[-1], back.loaded
                ('amplitude', False)

                ```
        """
        header = self._header if self._records is None else None
        return ("X", "Y", "Z", *(self.records.attributes if header is None else header.attributes))

    def describe(self) -> CloudSummary:
        """Summarise every column: how many values, the lowest, the highest, the mean and the standard deviation.

        Returns:
            A mapping of column name to :class:`~pointclouds.ops.summary.ColumnSummary`, which prints as a table. A
            `NaN` value is left out of the statistics.

        Examples:
            - The heights of three points:
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(x=np.zeros(3), y=np.zeros(3), z=np.array([1.0, 2.0, 6.0]))
                >>> cloud.describe()["z"].maximum, cloud.describe()["z"].mean
                (6.0, 3.0)

                ```
        """
        return CloudSummary(self.records)

    def check(self, *, scale: float | None = None) -> tuple[Problem, ...]:
        """Look for the usual problems in the data.

        Reported are points at exactly the place of another, return numbers above the number of returns, a missing
        CRS and, when `scale` is given, coordinates that are not on that grid.

        Args:
            scale: the resolution the coordinates should sit on, in CRS units, such as `0.001` for millimetres.
                Coordinates off it lose digits when they are written at that scale.

        Returns:
            One :class:`~pointclouds.ops.summary.Problem` per kind found, with how many points it concerns; empty when
            nothing was.

        Raises:
            ValueError: when `scale` is not a positive, finite number.

        Examples:
            - A point given twice:
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(np.array([1.0, 1.0, 2.0]), np.zeros(3), np.zeros(3), crs=28992)
                >>> cloud.check()[0].message
                '1 point(s) at exactly the place of another'

                ```
        """
        return Inspector(scale).inspect(self.records)

    def to_array(self, dimensions: tuple[str, ...] = ("X", "Y", "Z")) -> np.ndarray:
        """Stack the requested dimensions column-wise into an `(N, k)` array.

        Args:
            dimensions: dimension names, case-insensitive (`"X"`/`"Y"`/`"Z"` map to the coordinate arrays).

        Returns:
            `(N, k)` float64 array, one column per requested dimension.

        Raises:
            KeyError: when a requested dimension is not one this container holds.
            ValueError: when a requested dimension is empty (the file/caller carried none of it) while others
                are populated, which would otherwise surface as an opaque numpy broadcast error.

        Examples:
            - Two columns, in the order asked for:
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(x=np.array([1.0, 2.0]), y=np.zeros(2), z=np.zeros(2), intensity=np.array([7, 8]))
                >>> cloud.to_array(("intensity", "X")).tolist()
                [[7.0, 1.0], [8.0, 2.0]]

                ```
        """
        return self.records.stack(dimensions)

    def apply(self, operation: Operation) -> PointCloud:
        """Run an operation on the cloud, returning a new cloud.

        Every step the package offers is an :class:`~pointclouds.ops.base.Operation`: a small object holding its
        parameters. The named methods (:meth:`filter`, :meth:`clip`, :meth:`decimate`, :meth:`to_crs`) build one and
        run it here; this method takes one that was built elsewhere, read from a file, or written by you.

        Args:
            operation: what to do.

        Returns:
            A new cloud of the same class as this one, sharing no array with it. The original is untouched.

        Raises:
            TypeError: when `operation` is not an operation.

        Examples:
            - The same crop as `cloud.clip(bbox=...)`, as an object:
                ```python
                >>> import numpy as np
                >>> from pointclouds.ops.clip import InBBox
                >>> cloud = PointCloud(x=np.array([0.0, 5.0, 9.0]), y=np.zeros(3), z=np.zeros(3))
                >>> cloud.apply(InBBox((4, -1, 10, 1))).x.tolist()
                [5.0, 9.0]

                ```
        """
        if not isinstance(operation, Operation):
            raise TypeError(f"apply needs an operation; got {operation!r}")
        records = operation.apply(self.records).detached_from(self.records)
        encoding = self._encoding
        if encoding is not None and operation.moves:
            encoding = encoding.after_moving(None if records.crs == self.crs else records.crs)
        return self.from_records(records, encoding=encoding)

    def select(self, points: Selector | np.ndarray) -> PointCloud:
        """Keep the chosen points, returning a new cloud.

        Args:
            points: which points to keep: a :class:`~pointclouds.ops.base.Selector`, a boolean mask with one entry
                per point, or an array of indices into the points, in the order to keep them.

        Returns:
            A new cloud of the same class as this one, holding the chosen points with every array subset in step.
            Choosing none gives a cloud with zero rows and every attribute it had, each still typed and shaped as
            before.

        Raises:
            IndexError: when a mask does not have one entry per point, or an index is out of range.

        Examples:
            - Selectors combine, with `&` for "and" and `~` for "not":
                ```python
                >>> import numpy as np
                >>> from pointclouds.ops.clip import InBBox
                >>> from pointclouds.ops.filter import AttributeIn
                >>> cloud = PointCloud(np.arange(4.0), np.zeros(4), np.zeros(4), classification=[2, 7, 2, 5])
                >>> cloud.select(InBBox((1, -1, 9, 1)) & ~AttributeIn("classification", 7)).x.tolist()
                [2.0, 3.0]

                ```
            - Any condition NumPy can express:
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(x=np.arange(4.0), y=np.zeros(4), z=np.array([1.0, 9.0, 2.0, 8.0]))
                >>> cloud.select(cloud.z > 5).x.tolist()
                [1.0, 3.0]

                ```
        """
        if isinstance(points, Selector):
            return self.apply(points)
        return self.from_records(self.records.take(np.asarray(points)), encoding=self._encoding)

    def filter(self, *, bbox: tuple[float, float, float, float] | None = None, **criteria: Any) -> PointCloud:
        """Keep the points matching every given criterion, returning a new cloud.

        A criterion is any column the cloud carries, a coordinate or an extra dimension included, and what to keep of
        it: a value, an iterable of values, or a `(low, high)` range with both ends included. The criteria are ANDed
        together. Passing none returns a copy of the whole cloud.

        A two-value tuple is a range on a column of fractions, such as `z` or `gps_time`, and on any column when one
        end is `None`. On a column of whole numbers it is two values: `classification=(2, 5)` keeps classes 2 and 5.
        For a closed range there, give `range(100, 201)`, or pass :meth:`select` an
        :class:`~pointclouds.ops.filter.AttributeRange`.

        Args:
            bbox: `(xmin, ymin, xmax, ymax)` extent to keep, edges included. An infinite edge leaves that
                side open.
            **criteria: column name to what to keep, such as `classification=2` for the ground. `None` is ignored.

        Returns:
            A new cloud holding only the matching points, every array subset in step. The original is untouched.

        Raises:
            MissingDimensionError: when a criterion names a standard dimension this cloud does not carry. It is also a
                `ValueError`. A cloud with no points is never refused.
            UnknownDimensionError: when a criterion is neither a column of this cloud nor a standard dimension. It is
                also a `KeyError`.
            ValueError: when `bbox` or a range is malformed.

        Examples:
            - Two classes, and first returns in a slice of heights:
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(
                ...     x=np.arange(4.0), y=np.zeros(4), z=np.array([1.0, 3.0, 4.0, 9.0]),
                ...     classification=[2, 5, 2, 6], return_number=[1, 1, 2, 1],
                ... )
                >>> cloud.filter(classification=[2, 5]).x.tolist()
                [0.0, 1.0, 2.0]
                >>> cloud.filter(z=(2, 5), return_number=1).x.tolist()
                [1.0]

                ```
        """
        return self.select(AttributeSelector.matching(criteria, self.records, bbox))

    def decimate(
        self,
        *,
        target: int | None = None,
        fraction: float | None = None,
        method: str = "random",
        voxel_size: float | None = None,
        radius: float | None = None,
        seed: int | None = None,
    ) -> PointCloud:
        """Thin the cloud, returning a new cloud with fewer points.

        Args:
            target: how many points to keep, never more than the cloud holds; for `"random"` and `"farthest"`.
            fraction: the share of points to keep, in `(0, 1]`; for `"random"`. A positive fraction over a non-empty
                cloud keeps at least one point.
            method: `"random"`, a uniform sample without replacement; `"voxel"`, the first point in each cube of
                space; `"voxel_centroid"`, a new point at the centre of those in each cube; `"poisson"`, points no
                closer to each other than `radius`; or `"farthest"`, `target` points spread as widely as possible.
                :mod:`pointclouds.ops.decimate` compares them.
            voxel_size: the cube's edge length in CRS units; for `"voxel"` and `"voxel_centroid"`.
            radius: the least distance between two kept points; for `"poisson"`.
            seed: seeds the random choice so a run is reproducible; for `"random"` and `"poisson"`.

        Returns:
            A new, thinned cloud; the original is untouched. Point order is preserved.

        Raises:
            ValueError: when the arguments for the chosen method are missing, ambiguous, or out of range, or when
                `method` is not one of those above.

        Examples:
            - Three of ten points, and one per two units:
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(x=np.arange(10.0), y=np.zeros(10), z=np.zeros(10))
                >>> len(cloud.decimate(target=3, seed=0))
                3
                >>> cloud.decimate(method="voxel", voxel_size=2.0).x.tolist()
                [0.0, 2.0, 4.0, 6.0, 8.0]

                ```
        """
        sampler = Sampler.parse(
            method, target=target, fraction=fraction, voxel_size=voxel_size, radius=radius, seed=seed
        )
        return self.apply(sampler)

    def clip(
        self,
        *,
        bbox: tuple[float, float, float, float] | None = None,
        polygon: np.ndarray | None = None,
        circle: tuple[float, float, float] | None = None,
    ) -> PointCloud:
        """Keep the points inside an extent, a polygon or a circle, returning a new cloud.

        Give exactly one of them. All are pure NumPy, so clipping needs no GIS stack; see :mod:`pointclouds.ops.clip`
        for the scope of the polygon form (a single ring, no holes). A slice of heights is a :meth:`filter` on `z`.

        Args:
            bbox: `(xmin, ymin, xmax, ymax)` extent, edges included. An infinite edge leaves that side open.
            polygon: an `(M, 2)` array of `(x, y)` vertices forming a single ring (closed or open).
            circle: `(x, y, radius)`, the edge included; height does not count.

        Returns:
            A new cloud holding only the points inside the region; the original is untouched.

        Raises:
            ValueError: when none or several of them are given, or the one given is malformed.

        Examples:
            >>> import numpy as np
            >>> cloud = PointCloud(x=np.array([0.0, 5.0, 9.0]), y=np.zeros(3), z=np.zeros(3))
            >>> len(cloud.clip(bbox=(4.0, -1.0, 10.0, 1.0)))
            2
        """
        return self.select(Region.parse(bbox=bbox, polygon=polygon, circle=circle))

    @classmethod
    def merge(cls, clouds: Sequence[PointCloud]) -> PointCloud:
        """Concatenate several clouds into one, rejecting a mix of CRSs.

        A zero-point cloud (for example one that filtered to empty) is a no-op participant: it contributes no
        points and takes no part in resolving the CRS or which attributes are present.

        Args:
            clouds: the clouds to merge, in order. Each is loaded if its records are not in memory yet.

        Returns:
            A new cloud holding every point from every input, in input order.

        Raises:
            ValueError: when `clouds` is empty, the clouds disagree on CRS, or an attribute is present on some
                clouds but absent on others.

        Examples:
            >>> import numpy as np
            >>> a = PointCloud(x=np.zeros(2), y=np.zeros(2), z=np.zeros(2))
            >>> b = PointCloud(x=np.ones(3), y=np.zeros(3), z=np.zeros(3))
            >>> len(PointCloud.merge([a, b]))
            5
        """
        records = PointRecords.concatenate([cloud.records for cloud in clouds])
        return cls.from_records(records, encoding=Encoding.common(cloud._encoding for cloud in clouds if len(cloud)))

    def to_grid(
        self,
        *,
        cell_size: float,
        dimension: str = "z",
        aggregate: str | Aggregator = "mean",
        mode: str = "bin",
        radius: float | None = None,
        bounds: tuple[float, float, float, float] | None = None,
        nodata: float = np.nan,
        rbf_kernel: str = "thin_plate_spline",
        rbf_smoothing: float = 0.0,
    ) -> Surface:
        """Grid the cloud onto a regular raster surface, without GDAL.

        The block/window aggregation names follow PDAL's `writers.gdal` vocabulary, and the window defaults to
        `"bin"` (only points inside the pixel contribute). Three spatial interpolators - `nn`, `tin` and
        `rbf` - instead fit a surface to every point and sample it at each cell centre, filling cells no point
        lands in; see :mod:`pointclouds.ops.grid` for the full rationale.

        Args:
            cell_size: the pixel edge length in CRS units; must be positive.
            dimension: the column to grid: `"z"` for a height surface, or any other the cloud carries, such as
                `"intensity"`.
            aggregate: a block/window reduction - `min`, `max`, `mean`, `count`, `stdev`, `median`,
                `idw`, or a percentile `p<n>` - or a spatial interpolation - `nn` (nearest neighbour),
                `tin` (Delaunay barycentric) or `rbf` (radial basis function) - or an
                :class:`~pointclouds.ops.aggregate.Aggregator` of your own.
            mode: `"bin"` (points inside the pixel) or `"radius"` (points within `radius` of the centre).
                The interpolators `nn`/`tin`/`rbf` ignore it - they always draw on every point.
            radius: the search radius for `mode="radius"`; defaults to `cell_size * sqrt(2)` when `None`.
            bounds: `(xmin, ymin, xmax, ymax)` extent to grid; defaults to the cloud's own bounds.
            nodata: the value written to empty cells (`count` excepted, which writes `0`). For `tin` it
                also fills cells outside the convex hull.
            rbf_kernel: the kernel for `aggregate="rbf"` (e.g. `"thin_plate_spline"`, `"linear"`); ignored
                otherwise.
            rbf_smoothing: the smoothing parameter for the rbf kernel; `0.0` interpolates exactly.

        Returns:
            A :class:`~pointclouds.geometry.Surface`, which unpacks as `(array, transform, crs)`: an
            `(nrows, ncols)` float64 array with row 0 northernmost, a GDAL-style affine 6-tuple
            `(xmin, cell_size, 0, ymax, 0, -cell_size)`, and the cloud's CRS.

        Raises:
            ValueError: on a non-positive `cell_size`; a non-positive-area extent (a degenerate `bounds`, or
                the default extent of a flat cloud whose points share a single x or a single y); an unknown
                `mode`; a `radius` that is not positive with `mode="radius"`; an unrecognised `aggregate`; a
                `dimension` with several values per point; or a point whose x or y is not finite, unless `bounds` is
                given and the aggregate only counts the points in each cell.
            MissingDimensionError: when `dimension` is a standard dimension this cloud does not carry. It is also a
                `ValueError`.
            UnknownDimensionError: when `dimension` is neither a column of this cloud nor a standard dimension. It is
                also a `KeyError`.

        Examples:
            >>> import numpy as np
            >>> ground = PointCloud(x=np.array([0.5, 1.5]), y=np.array([0.5, 0.5]), z=np.array([10.0, 20.0]))
            >>> array, _, _ = ground.to_grid(cell_size=1.0, aggregate="min", bounds=(0, 0, 2, 1))
            >>> array.tolist()
            [[10.0, 20.0]]
        """
        extent = self.bounds if bounds is None else bounds
        if bounds is None and np.isnan(extent).any():
            self.records.require_finite(("x", "y"))  # says which points have no place, and what to do
        gridder = Gridder.parse(
            aggregate, mode=mode, radius=radius, nodata=nodata, dimension=dimension, rbf_kernel=rbf_kernel,
            rbf_smoothing=rbf_smoothing,
        )  # fmt: skip
        return gridder.grid(self.records, GridGeometry.from_extent(extent, cell_size))

    def classify_ground(
        self,
        *,
        method: str | GroundClassifier = "zhang",
        cell_size: float = 1.0,
        window_cells: int = 5,
        slope_threshold: float = 1.0,
    ) -> np.ndarray:
        """Classify each point as ground or non-ground, returning a per-point ASPRS array.

        This returns the classes and leaves the cloud alone. To get a cloud that carries them, apply the classifier:
        `cloud.apply(ZhangGroundClassifier(cell_size=2.0))`; see :mod:`pointclouds.classify.ground` for the methods.

        Args:
            method: `"zhang"` (the default), `"pmf"` or `"axelsson"`, or a
                :class:`~pointclouds.classify.ground.GroundClassifier` built with settings of its own, for which the
                arguments below are ignored.
            cell_size: the edge length of the intermediate lowest-point grid, in CRS units. Zhang and PMF.
            window_cells: the side length, in cells, of the morphological window. Zhang only.
            slope_threshold: how far a point may rise above the opening at its cell and still be ground. Zhang only.

        Returns:
            An `(N,)` uint8 array of ASPRS codes - `2` (ground) or `1` (non-ground) - parallel to this cloud's points.

        Raises:
            ValueError: on an unknown `method` or an out-of-range setting.

        Examples:
            - A flat plane and one point 50 units above it:
                ```python
                >>> import numpy as np
                >>> gx, gy = (axis.ravel() for axis in np.meshgrid(np.arange(3.0), np.arange(3.0)))
                >>> cloud = PointCloud(x=np.append(gx, 1.0), y=np.append(gy, 1.0), z=np.append(np.zeros(9), 50.0))
                >>> cloud.classify_ground(cell_size=1.0, window_cells=3).tolist()
                [2, 2, 2, 2, 2, 2, 2, 2, 2, 1]

                ```
        """
        classifier = GroundClassifier.parse(
            method, cell_size=cell_size, window_cells=window_cells, slope_threshold=slope_threshold
        )
        return classifier.classify(self.records)

    def with_crs(self, crs: CRS | str | int | None) -> PointCloud:
        """Say which CRS the coordinates are in, for a source that does not. Nothing is computed.

        To have the points in another CRS than they are in, use :meth:`to_crs`.

        Args:
            crs: the CRS, as anything :class:`pyproj.CRS` accepts.

        Returns:
            A new, loaded cloud of the same class as this one.

        Examples:
            - A text file has no place for one:
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(np.array([155000.0]), np.array([463000.0]), np.zeros(1))
                >>> cloud.with_crs(28992).crs.to_epsg()
                28992

                ```
        """
        records = self.records.with_crs(crs).detached_from(self.records)
        return self.from_records(records, encoding=self._encoding)

    def with_attributes(self, **attributes: Any) -> PointCloud:
        """Return a cloud with attributes added or replaced.

        Args:
            **attributes: attribute name to one value per point. A standard dimension is cast to its canonical dtype;
                any other name becomes an extra dimension.

        Returns:
            A new cloud of the same class as this one, with the same points. The original is untouched and shares no
            array with it.

        Raises:
            ValueError: when an attribute does not have one value per point, or is named `x`, `y` or `z`.

        Examples:
            - Attach a classification, then keep the ground:
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(x=np.arange(3.0), y=np.zeros(3), z=np.array([0.0, 9.0, 0.0]))
                >>> labelled = cloud.with_attributes(classification=np.where(cloud.z > 5, 1, 2))
                >>> labelled.filter(classification=2).x.tolist()
                [0.0, 2.0]

                ```
        """
        given = {name: np.array(values) for name, values in attributes.items()}
        records = self.records.with_columns(**given).detached_from(self.records)
        return self.from_records(records, encoding=self._encoding)

    def to_dataset(
        self,
        *,
        cell_size: float,
        dimension: str = "z",
        aggregate: str | Aggregator = "mean",
        mode: str = "bin",
        radius: float | None = None,
        bounds: tuple[float, float, float, float] | None = None,
        nodata: float = np.nan,
        rbf_kernel: str = "thin_plate_spline",
        rbf_smoothing: float = 0.0,
    ) -> Any:
        """Grid the cloud and wrap it as a pyramids `Dataset` (needs the `[gis]` extra).

        A convenience wrapper over :func:`pointclouds.convert.to_dataset` with the same arguments as
        :meth:`to_grid`; unlike `to_grid` (which is GDAL-free and returns a raw `(array, transform, crs)`
        tuple), this calls into pyramids and so requires the optional GIS stack.

        Args:
            cell_size: the pixel edge length in CRS units; must be positive.
            dimension: the column to grid; `"z"` unless stated.
            aggregate: a block/window reduction - `min`, `max`, `mean`, `count`, `stdev`, `median`,
                `idw`, or a percentile `p<n>` - or a spatial interpolation - `nn`, `tin` or `rbf`.
            mode: `"bin"` (points inside the pixel) or `"radius"` (points within `radius` of the centre).
                The interpolators ignore it.
            radius: the search radius for `mode="radius"`; defaults to `cell_size * sqrt(2)` when `None`.
            bounds: `(xmin, ymin, xmax, ymax)` extent to grid; defaults to the cloud's own bounds.
            nodata: the value written to empty cells and recorded as the `Dataset`'s no-data value
                (`count` excepted, which writes `0`, so the recorded no-data does not apply there).
            rbf_kernel: the kernel for `aggregate="rbf"`; ignored otherwise.
            rbf_smoothing: the smoothing parameter for the rbf kernel; `0.0` interpolates exactly.

        Returns:
            A `pyramids.dataset.Dataset` wrapping the gridded surface.

        Raises:
            ModuleNotFoundError: when pyramids is not installed (names the `[gis]` extra).
            ValueError: for a non-positive `cell_size`, an empty extent, an unknown `mode`, a `radius` that is not
                positive with `mode="radius"`, or an unrecognised `aggregate`.

        Examples:
            - Grid to a raster and read its CRS (needs the `[gis]` extra):
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(x=np.array([0.0, 2]), y=np.array([0.0, 2]), z=np.array([5.0, 7]), crs=28992)
                >>> cloud.to_dataset(cell_size=1.0, aggregate="max").epsg  # doctest: +SKIP
                28992

                ```
        """
        from pointclouds import convert

        return convert.to_dataset(
            self, cell_size=cell_size, dimension=dimension, aggregate=aggregate, mode=mode, radius=radius,
            bounds=bounds, nodata=nodata, rbf_kernel=rbf_kernel, rbf_smoothing=rbf_smoothing,
        )  # fmt: skip

    def to_feature_collection(self, *, dimensions: tuple[str, ...] = ()) -> Any:
        """Build a point `FeatureCollection` from the cloud (needs the `[gis]` extra).

        A convenience wrapper over :func:`pointclouds.convert.to_feature_collection`: one 2-D `POINT` feature
        per point in the cloud's CRS, `z` as a column, plus any attribute named in `dimensions`.

        Args:
            dimensions: the attribute names to attach as columns besides `z` - e.g. `("intensity",)`.
                `x`, `y` and `z` are also accepted; the default empty tuple attaches nothing beyond `z`.

        Returns:
            A `pyramids.feature.FeatureCollection` of one point per cloud point, in the cloud's CRS.

        Raises:
            ModuleNotFoundError: when pyramids is not installed (names the `[gis]` extra).
            ValueError: when a name in `dimensions` is neither `x`/`y`/`z` nor a dimension the cloud
                carries.
        """
        from pointclouds import convert

        return convert.to_feature_collection(self, dimensions=dimensions)

    def to_structured(self) -> np.ndarray:
        """Return the points as one NumPy structured array, a field per dimension, loading them first if needed.

        Returns:
            An `(N,)` structured array with fields `x`, `y`, `z` and one per attribute the cloud carries. It is a
            copy, and it does not carry the CRS. See :meth:`pointclouds.records.PointRecords.to_structured`.

        Examples:
            - The array goes back into a cloud unchanged:
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(x=np.arange(2.0), y=np.zeros(2), z=np.zeros(2), intensity=np.array([5, 6]))
                >>> back = PointCloud.from_structured(cloud.to_structured())
                >>> back.x.tolist(), back.intensity.tolist()
                ([0.0, 1.0], [5, 6])

                ```
        """
        return self.records.to_structured()

    @classmethod
    def from_structured(cls, array: np.ndarray, *, crs: CRS | str | int | None = None) -> PointCloud:
        """Build a cloud from a NumPy structured array, such as the arrays PDAL's Python bindings return.

        Args:
            array: an `(N,)` structured array with fields for `x`, `y` and `z`. Names are matched ignoring case
                and underscores; see :meth:`pointclouds.records.PointRecords.from_structured`.
            crs: the CRS the coordinates are in.

        Returns:
            A loaded cloud.

        Raises:
            ValueError: when the array is not one-dimensional and structured, lacks a coordinate field, or names
                one dimension twice.

        Examples:
            - An array spelt PDAL's way:
                ```python
                >>> import numpy as np
                >>> array = np.array([(1.0, 2.0, 3.0, 2)], dtype=[("X", "f8"), ("Y", "f8"), ("Z", "f8"),
                ...                                               ("Classification", "u1")])
                >>> PointCloud.from_structured(array, crs=28992).classification.tolist()
                [2]

                ```
        """
        return cls.from_records(PointRecords.from_structured(array, crs=crs))

    def to_pandas(self) -> pd.DataFrame:
        """Return the points as a pandas data frame, a column per dimension, loading them first if needed.

        Returns:
            The frame, which is a copy; see :meth:`pointclouds.records.PointRecords.to_pandas`.

        Raises:
            MissingExtraError: when pandas is not installed (`pip install pointclouds[pandas]`).

        Examples:
            - How high the points of each class are:
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(np.zeros(3), np.zeros(3), np.array([1.0, 3.0, 9.0]), classification=[2, 2, 6])
                >>> cloud.to_pandas().groupby("classification")["z"].mean().to_dict()  # doctest: +SKIP
                {2: 2.0, 6: 9.0}

                ```
        """
        return self.records.to_pandas()

    @classmethod
    def from_pandas(cls, frame: pd.DataFrame, *, crs: CRS | str | int | None = None) -> PointCloud:
        """Build a cloud from a pandas data frame.

        Args:
            frame: a frame of numbers with columns for `x`, `y` and `z`; see
                :meth:`pointclouds.records.PointRecords.from_pandas`.
            crs: the CRS the coordinates are in; `None` takes the one :meth:`to_pandas` left with the frame, if any.

        Returns:
            A loaded cloud.

        Raises:
            ValueError: when the frame does not describe points.

        Examples:
            - Points from a table of measurements:
                ```python
                >>> import pandas as pd  # doctest: +SKIP
                >>> frame = pd.DataFrame({"X": [1.0], "Y": [2.0], "Z": [3.0], "station": [7]})  # doctest: +SKIP
                >>> PointCloud.from_pandas(frame, crs=28992).attributes["station"].tolist()  # doctest: +SKIP
                [7]

                ```
        """
        return cls.from_records(PointRecords.from_pandas(frame, crs=crs))

    def to_mesh(self, *, max_edge: float | None = None) -> Mesh:
        """Triangulate the cloud into a TIN: its points as vertices, joined by the 2-D Delaunay triangulation.

        Args:
            max_edge: the longest edge, in x/y and CRS units, a triangle may have. `None` keeps every triangle,
                so the mesh covers the convex hull.

        Returns:
            A :class:`~pointclouds.geometry.Mesh` in the cloud's CRS, whose vertex `i` is the cloud's point `i`.
            Where several points share an x/y the surface passes through the lowest. The same points in another
            order give the same triangles.

        Raises:
            ValueError: when the points cannot be triangulated (fewer than three, all on one line, or not
                finite), or `max_edge` is not positive.

        Examples:
            - A square of four points is two triangles:
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(x=np.array([0.0, 1, 1, 0]), y=np.array([0.0, 0, 1, 1]), z=np.zeros(4))
                >>> mesh = cloud.to_mesh()
                >>> mesh.vertices.shape, mesh.faces.shape
                ((4, 3), (2, 3))

                ```
        """
        return Triangulator(max_edge=max_edge).triangulate(self.records)

    def boundary(self, *, max_edge: float | None = None) -> np.ndarray:
        """Trace the outline of the cloud as a polygon ring.

        To outline one class, filter first: `cloud.filter(classification=9).boundary(max_edge=5)` is the shore of
        the points classified as water. The ring can be passed straight to :meth:`clip` as its `polygon`.

        Args:
            max_edge: how far apart, in x/y and CRS units, two points may be and still be joined across. Two to
                three times the point spacing follows bays and corners; `None` gives the convex hull.

        Returns:
            An `(M, 2)` array of `(x, y)` vertices, counter-clockwise, first vertex not repeated. For a cloud in
            several separate parts it is the outline that encloses the largest area; parts that meet only at a
            single point count as separate. Holes are not reported.

        Raises:
            ValueError: when the points cannot be triangulated, or `max_edge` is not positive or is smaller than
                the point spacing.

        Examples:
            - The convex hull of five points, one of them inside:
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(x=np.array([0.0, 2, 2, 0, 1]), y=np.array([0.0, 0, 2, 2, 1]), z=np.zeros(5))
                >>> cloud.boundary().shape
                (4, 2)

                ```
        """
        return ConcaveHull(max_edge=max_edge).ring(self.records)

    def to_crs(
        self,
        crs: CRS | str | int,
        *,
        vertical: bool = False,
        on_invalid: Literal["raise", "mask", "drop"] = "raise",
    ) -> PointCloud:
        """Reproject the cloud into another CRS with pyproj, returning a new cloud.

        The transform is built with `Transformer.from_crs(..., always_xy=True)`, so coordinates are always
        read and written in `(x, y)` / easting-northing / longitude-latitude order regardless of the axis
        order the EPSG registry declares for either CRS (e.g. EPSG:4326's registry order is lat/lon, yet this
        returns lon in `x` and lat in `y`).

        **Vertical datum.** By default (`vertical=False`) only x and y are transformed; z is carried over
        unchanged, still in the source vertical datum. This is the right choice when the target is a 2-D
        horizontal CRS - there is no vertical transformation to apply - but it means a 3-D reprojection is never
        done implicitly. To shift z as well, pass `vertical=True`; this requires a compound or 3-D CRS on both
        sides (one that carries a vertical axis) and raises `ValueError` otherwise. The most accurate vertical
        operation is then used, and if its grid (e.g. a geoid model) is not installed the transform is refused
        with `ValueError` rather than falling back to a less-accurate operation or to one that passes z through
        untouched. The trade-off is strict - a legitimate vertical reprojection is refused on an install lacking
        that grid - but it guarantees z is never silently left in the source datum when a vertical transform was
        asked for, and it does so the same way on every pyproj/PROJ build.

        **Out-of-domain points** are handled by `on_invalid`. By default (`"raise"`) a coordinate outside the
        transform's area of use raises `ProjError`, and because that is all-or-nothing a single non-computable
        point aborts the whole reprojection. A cloud that may carry sentinel or noise coordinates (e.g. stray
        `0, 0`) can instead pass `on_invalid="mask"` to set each unreprojectable point to `NaN` in x/y/z
        (keeping the point count and attribute alignment), or `on_invalid="drop"` to remove those points and
        their attribute rows (shrinking the cloud). Both lenient modes keep every other point.

        Present attribute arrays (intensity, classification, return number) are carried over by value - the
        returned cloud owns independent copies, so editing it never reaches back into the source - and stay
        aligned with the reprojected coordinates; an absent attribute is carried over as the same empty array. The
        whole cloud is materialised: a lazy source is loaded first, and the cost is O(N) in points, with no
        chunked/streaming path.

        Args:
            crs: the target CRS, as anything :class:`pyproj.CRS` accepts (an int or string EPSG code, WKT, a
                `CRS`).
            vertical: when `True`, transform z as well as x/y; requires a vertical/compound CRS on both sides.
            on_invalid: what to do with points outside the transform's domain - `"raise"` (the default; one bad
                point raises `ProjError`), `"mask"` (set them to `NaN`, preserving count and alignment), or
                `"drop"` (remove them and their attribute rows).

        Returns:
            A new, loaded cloud of the same class as this one, in `crs`, with x/y (and z when `vertical`)
            transformed. With `on_invalid="drop"` it holds only the points that reprojected; otherwise it has
            the same count as `self`.

        Raises:
            ValueError: when `on_invalid` is not one of `"raise"`/`"mask"`/`"drop"`; when :attr:`crs` is
                `None` (no source CRS to transform from); when `vertical` is `True` but the source or target
                CRS carries no vertical axis; or when `vertical` is `True` and the required vertical-datum
                operation (e.g. a geoid grid) is not installed.
            pyproj.exceptions.ProjError: when `on_invalid="raise"` and a point falls outside the transform's
                domain (a single such point aborts the whole reprojection).

        Examples:
            - Reproject a Dutch RD New cloud into UTM zone 31N; the result reports the target CRS:
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(x=np.array([155000.0]), y=np.array([463000.0]), z=np.zeros(1),
                ...                    crs="EPSG:28992")
                >>> utm = cloud.to_crs("EPSG:32631")
                >>> utm.crs.to_epsg()
                32631

                ```
            - `always_xy=True` means longitude lands in `x` and latitude in `y` even for EPSG:4326,
              whose registry order is lat/lon:
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(x=np.array([155000.0]), y=np.array([463000.0]), z=np.zeros(1),
                ...                    crs="EPSG:28992")
                >>> wgs = cloud.to_crs("EPSG:4326")
                >>> round(float(wgs.x[0]), 2), round(float(wgs.y[0]), 2)
                (5.39, 52.16)

                ```
            - A cloud with no CRS has nothing to transform from, so it refuses:
                ```python
                >>> import numpy as np
                >>> cloud = PointCloud(x=np.zeros(1), y=np.zeros(1), z=np.zeros(1))
                >>> cloud.to_crs("EPSG:4326")
                Traceback (most recent call last):
                    ...
                ValueError: cannot reproject a cloud whose crs is None; set a source CRS first

                ```
        """
        return self.apply(Reprojection(crs, vertical=vertical, on_invalid=on_invalid))

    def __len__(self) -> int:
        """Return how many points are in memory, loading the records first if needed.

        Use :attr:`count` instead when the header's number is enough - that one is free.
        """
        return len(self.records)

    def __repr__(self) -> str:
        """Describe the cloud without loading anything."""
        crs = self.crs.to_string() if self.crs is not None else None
        state = "loaded" if self.loaded else "lazy"
        return f"PointCloud(count={self.count}, crs={crs!r}, {state})"
