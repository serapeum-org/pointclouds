"""LAS and LAZ files, read and written with laspy.

:class:`LasReader` keeps three things apart, because the split is the point of the design:

- its `header` holds metadata only. No point record is decompressed, so the cost is constant whatever the file's
  size - a 40 GB tile answers as fast as a 40 KB one;
- :meth:`~LasReader.read` decompresses the record arrays whole, optionally only the dimensions asked for;
- :meth:`~LasReader.iter_chunks` goes through them a fixed number of points at a time, for a tile without an octree
  that is too large to hold at once.

:class:`LasWriter` writes a cloud back out as `.las` / `.laz`, attributes and CRS included, whole or in parts.
:func:`read_header`, :func:`read_points`, :func:`read_points_chunked` and :func:`write` are the same as functions that
take and return plain arrays.

Everything here imports with the core dependency set (numpy, laspy, pyproj). Spatially-indexed windowed reads
live in :mod:`pointclouds.io.copc` (COPC) and :mod:`pointclouds.io.ept` (EPT). Every reader builds the same point
table, :class:`pointclouds.records.PointRecords`, so they agree on names, dtypes and what an absent dimension is.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Self

import laspy
import numpy as np
from pyproj import CRS

from pointclouds.errors import MissingDimensionError, UnsupportedFormatError
from pointclouds.io.base import ChunkedReader, ChunkedWriter, Encoding, Format, Sink, Unfinished
from pointclouds.records import PointRecords
from pointclouds.schema import STANDARD

__all__ = [
    "FORMAT",
    "LasEncoding",
    "LasHeaderInfo",
    "LasPacker",
    "LasReader",
    "LasSink",
    "LasWriter",
    "read_header",
    "read_points",
    "read_points_chunked",
    "write",
]

_SUFFIXES = {".las", ".laz"}


@dataclass(frozen=True)
class LasHeaderInfo:
    """Everything the LAS/LAZ header can answer without touching a point record.

    Attributes:
        count: the header's point count. On a lazy cloud this is known before any record is read, which is why it
            is not simply `len(cloud)`.
        bounds: `(xmin, ymin, xmax, ymax)` as recorded in the header.
        crs: the file's CRS as a :class:`pyproj.CRS`, or `None` when the header carries no SRS. Never a GDAL or
            pyramids object - that is the dependency boundary this package exists to keep.
        dimensions: every dimension name the point format declares, in file order.
        version: the LAS version string, e.g. `"1.4"`.
        point_format: the point format id, e.g. `3`.
        attributes: the names :meth:`LasReader.read` gives the dimensions it reads, without the coordinates.
        scales: the step each axis is stored in. A coordinate is kept as a whole number of them.
        offsets: what is subtracted from each axis before that.
    """

    count: int
    bounds: tuple[float, float, float, float]
    crs: CRS | None
    dimensions: tuple[str, ...]
    version: str
    point_format: int
    attributes: tuple[str, ...] = field(default=(), kw_only=True)
    scales: tuple[float, ...] = field(default=(0.01, 0.01, 0.01), kw_only=True)
    offsets: tuple[float, ...] = field(default=(0.0, 0.0, 0.0), kw_only=True)

    @classmethod
    def from_laspy(cls, header: laspy.LasHeader, **more: Any) -> Self:
        """Take the metadata out of an open file's header.

        Args:
            header: the header laspy read.
            **more: the fields a subclass adds.

        Returns:
            The metadata, independent of the open file.

        Examples:
            - The names of the format, and those a read gives:
                ```python
                >>> info = LasHeaderInfo.from_laspy(laspy.LasHeader(version="1.4", point_format=6))
                >>> "synthetic" in info.dimensions, "synthetic" in info.attributes, info.attributes[:2]
                (True, False, ('intensity', 'return_number'))

                ```
        """
        return cls(
            count=int(header.point_count),
            bounds=(float(header.x_min), float(header.y_min), float(header.x_max), float(header.y_max)),
            # prefer_wkt=True (also laspy's default): an OGC-WKT VLR wins over the legacy GeoTIFF-key VLR when a file
            # carries both. Stated explicitly so the choice survives a laspy default change, and so that every format
            # resolves the CRS in the same way.
            crs=header.parse_crs(prefer_wkt=True),
            dimensions=tuple(str(name) for name in header.point_format.dimension_names),
            version=str(header.version),
            point_format=int(header.point_format.id),
            attributes=cls._attributes_of(header.point_format),
            scales=tuple(float(step) for step in header.scales),
            offsets=tuple(float(shift) for shift in header.offsets),
            **more,
        )

    @staticmethod
    def _attributes_of(point_format: laspy.PointFormat) -> tuple[str, ...]:
        """Return the names :meth:`~pointclouds.records.PointRecords.from_laspy` gives what a format declares."""
        declared = {str(name).lower() for name in point_format.dimension_names}
        extra = dict.fromkeys(str(name).lower() for name in point_format.extra_dimension_names)
        standard = [name for name in STANDARD if name in declared and name not in ("x", "y", "z")]
        return (*standard, *(name for name in extra if name not in STANDARD))


def _resolve(path: str | Path) -> Path:
    """Return `path` as a :class:`~pathlib.Path`, rejecting what this engine cannot read.

    Args:
        path: the LAS/LAZ file to open.

    Returns:
        The resolved path.

    Raises:
        FileNotFoundError: when the path does not exist, naming the path rather than surfacing laspy's error.
        UnsupportedFormatError: when the suffix is neither `.las` nor `.laz`.
    """
    resolved = Path(path)
    if resolved.suffix.lower() not in _SUFFIXES:
        raise UnsupportedFormatError(f"{resolved.name!r} is not a LAS/LAZ file; expected one of {sorted(_SUFFIXES)}")
    if not resolved.is_file():
        raise FileNotFoundError(f"no such point cloud file: {resolved}")
    return resolved


@dataclass(frozen=True)
class LasEncoding(Encoding):
    """The grid a LAS file stores its coordinates on.

    A coordinate is a whole number of steps from an offset. Written with the scales and offsets it was read with, it is
    the same number again.

    Attributes:
        scales: the step of each axis.
        offsets: what is subtracted from each axis; `None` lets the writer choose.

    Examples:
        - Two files in one: the finer step of the two, and an offset only when both have the same:
            ```python
            >>> survey = LasEncoding((0.001, 0.001, 0.001), (155000.0, 463000.0, 0.0))
            >>> survey.merged_with(LasEncoding((0.01, 0.01, 0.0001), (155000.0, 463000.0, 0.0)))
            LasEncoding(scales=(0.001, 0.001, 0.0001), offsets=(155000.0, 463000.0, 0.0))

            ```
    """

    #: The step a file gets when nothing says otherwise: a centimetre, in degrees where the axis is one.
    DEFAULT: ClassVar[tuple[float, float, float]] = (0.01, 0.01, 0.01)
    DEGREES: ClassVar[tuple[float, float, float]] = (1e-7, 1e-7, 0.01)

    scales: tuple[float, ...]
    offsets: tuple[float, ...] | None = None

    @classmethod
    def default_for(cls, crs: CRS | None) -> LasEncoding:
        """Return the encoding for points no file says anything about.

        Args:
            crs: their CRS.

        Returns:
            Steps of a centimetre. One of 0.01 degrees would be a kilometre.
        """
        return cls(cls.DEGREES if crs is not None and crs.is_geographic else cls.DEFAULT)

    def after_moving(self, crs: CRS | None = None) -> LasEncoding:
        """Keep a step that is finer than the default one, but in another CRS only that of z.

        The points may have come closer together, so a coarser step is not kept. In another CRS x and y are in other
        units.

        Args:
            crs: the CRS they are in now, when it is another one than before.

        Returns:
            What is left, without the offsets.

        Examples:
            - Millimetres that became degrees:
                ```python
                >>> LasEncoding((0.001, 0.001, 0.001)).after_moving(CRS.from_epsg(4326)).scales
                (1e-07, 1e-07, 0.001)

                ```
        """
        if crs is None:
            return LasEncoding(tuple(map(min, self.scales, self.DEFAULT)))
        x, y, z = self.default_for(crs).scales
        return LasEncoding((x, y, min(z, self.scales[2])))

    def merged_with(self, other: Encoding | None) -> Encoding | None:
        """Take the finer step of the two on each axis; points no file says anything about have the default one.

        Args:
            other: the encoding of the other cloud, or `None`.

        Returns:
            The encoding for both; `None` when the other is of another format.

        Examples:
            - With points from arrays:
                ```python
                >>> LasEncoding((0.001, 0.1, 0.01), (5.0, 5.0, 0.0)).merged_with(None)
                LasEncoding(scales=(0.001, 0.01, 0.01), offsets=None)

                ```
        """
        if not isinstance(other, LasEncoding):
            return self.after_moving() if other is None else None
        offsets = self.offsets if self.offsets == other.offsets else None
        return LasEncoding(tuple(map(min, self.scales, other.scales)), offsets)


class LasReader(ChunkedReader):
    """Reads a `.las` or `.laz` file.

    Examples:
        - The header answers before a point is read:
            ```python
            >>> import tempfile
            >>> from pathlib import Path
            >>> import numpy as np
            >>> path = Path(tempfile.mkdtemp()) / "five.laz"
            >>> write(path, np.arange(5.0), np.zeros(5), np.zeros(5))
            >>> reader = LasReader(path)
            >>> reader.header.count, reader.header.bounds
            (5, (0.0, 0.0, 4.0, 0.0))
            >>> [len(chunk) for chunk in reader.iter_chunks(2)]
            [2, 2, 1]

            ```
    """

    def _read_header(self) -> LasHeaderInfo:
        """Read the header, touching no point record.

        Raises:
            FileNotFoundError: when the file does not exist.
            UnsupportedFormatError: when its suffix is neither `.las` nor `.laz`.
        """
        with laspy.open(_resolve(self.source)) as reader:
            return LasHeaderInfo.from_laspy(reader.header)

    @property
    def encoding(self) -> LasEncoding:
        """The scales and offsets of the file, which written back give the same coordinates to the last digit."""
        header = self.header
        assert isinstance(header, LasHeaderInfo)  # noqa: S101 - a LAS file always has one
        return LasEncoding(header.scales, header.offsets)

    def read(self, dimensions: Iterable[str] | None = None) -> PointRecords:
        """Read every point.

        Args:
            dimensions: the standard dimensions to read, in any case. `None` reads all of them and every extra
                (`ExtraBytes`) dimension the file carries.

        Returns:
            The points in the file's CRS, with only the dimensions its point format declares.

        Raises:
            FileNotFoundError: when the file does not exist.
            UnsupportedFormatError: when its suffix is neither `.las` nor `.laz`.
            UnknownDimensionError: when a dimension is not one this package knows.
        """
        path, requested = _resolve(self.source), STANDARD.resolve(None if dimensions is None else tuple(dimensions))
        return PointRecords.from_laspy(laspy.read(path), requested, extras=dimensions is None, crs=self._crs)

    def iter_chunks(self, size: int, dimensions: Iterable[str] | None = None) -> Iterator[PointRecords]:
        """Read the points a number at a time, never holding the whole file.

        Args:
            size: how many points each table holds; the last holds what remains.
            dimensions: see :meth:`read`.

        Yields:
            One table per chunk, in file order.

        Raises:
            FileNotFoundError: when the file does not exist.
            UnsupportedFormatError: when its suffix is neither `.las` nor `.laz`.
            UnknownDimensionError: when a dimension is not one this package knows.
            ValueError: when `size` is not positive.
        """
        path = _resolve(self.source)
        if size <= 0:
            raise ValueError(f"points_per_iteration must be positive; got {size!r}")
        requested, crs = STANDARD.resolve(None if dimensions is None else tuple(dimensions)), self._crs
        with laspy.open(path) as reader:
            for chunk in reader.chunk_iterator(size):
                yield PointRecords.from_laspy(chunk, requested, extras=dimensions is None, crs=crs)

    @property
    def _crs(self) -> CRS | None:
        """The CRS in the header, which is read once and kept."""
        return None if self.header is None else self.header.crs


class LasPacker:
    """Turns point tables into the records of one LAS file.

    It decides what the header says - the point format, the extra dimensions, and the grid the coordinates are stored
    on - and packs every table to match. That is the same whether the records are then written one after another or by
    the node of an octree.

    Attributes:
        header: the header, complete but for the point count and the extent.
        attributes: the names of the attributes the file has.
    """

    #: How many steps from the offset a coordinate can lie, either way: it is stored in 32 bits.
    _REACH: ClassVar[int] = 2**31 - 1

    def __init__(
        self,
        template: PointRecords,
        encoding: Encoding | None = None,
        *,
        scales: Sequence[float] | None = None,
        offsets: Sequence[float] | None = None,
    ) -> None:
        """Build the header.

        Args:
            template: a table with the attributes and the CRS of the file, and where its points lie.
            encoding: see :meth:`LasWriter.open`.
            scales: see :meth:`LasWriter.open`.
            offsets: see :meth:`LasWriter.open`.

        Raises:
            ValueError: when an extra dimension has more than two axes.
        """
        self.attributes = tuple(template.attributes)
        self.header = header = laspy.LasHeader(version="1.4", point_format=self._point_format_for(template))
        stored = encoding if isinstance(encoding, LasEncoding) else LasEncoding.default_for(template.crs)
        steps = self._scales_for(template, stored.scales) if scales is None else scales
        header.scales = np.asarray(steps, dtype=np.float64)
        starts = self._offsets_for(template, steps, stored.offsets) if offsets is None else offsets
        header.offsets = np.asarray(starts, dtype=np.float64)
        if template.crs is not None:
            header.add_crs(template.crs)
        self._declare_extras(header, template)

    def pack(self, records: PointRecords) -> laspy.ScaleAwarePointRecord:
        """Turn a table into records.

        Args:
            records: the points, with the attributes the file has.

        Returns:
            The records, one per point and in the same order.

        Raises:
            MissingDimensionError: when an attribute of the file is missing, or there is one the file does not have. It
                is also a `ValueError`.
            ValueError: when a point has no place: LAS cannot store a coordinate that is NaN or infinite. Also when a
                standard dimension of whole numbers has fractions, such as an intensity between 0 and 1.
            OverflowError: when a value does not fit the stored representation.

        Examples:
            - A coordinate becomes a whole number of steps:
                ```python
                >>> records = PointRecords([10.25], [0.0], [0.0])
                >>> LasPacker(records).pack(records).X.tolist()
                [25]

                ```
        """
        if set(records.attributes) != set(self.attributes):
            raise MissingDimensionError(
                f"every table written to one file needs the attributes {sorted(self.attributes)}; this one has "
                f"{sorted(records.attributes)}"
            )
        records.require_finite()
        points = laspy.ScaleAwarePointRecord.zeros(len(records), header=self.header)
        points.x, points.y, points.z = records.x, records.y, records.z
        for name, values in records.attributes.items():
            points[name] = self._stored(name, values)
        return points

    @staticmethod
    def _stored(name: str, values: np.ndarray) -> np.ndarray:
        """Return an attribute as LAS stores it, instead of letting NumPy cut it off or wrap it around.

        Args:
            name: its name.
            values: its values.

        Returns:
            The values, in the type of a standard dimension, or their own.

        Raises:
            ValueError: when a standard dimension of whole numbers has fractions.
            OverflowError: when it has values beyond its type.
        """
        stored = STANDARD.fit(name, values)
        if name in STANDARD and stored.dtype != STANDARD[name].dtype:
            whole = stored.dtype.kind != "f" or np.array_equal(stored, np.trunc(stored))
            raise (OverflowError if whole else ValueError)(
                f"LAS stores {name!r} as {STANDARD[name].dtype}, which does not hold every value of it; scale it first"
            )
        return stored

    @staticmethod
    def _point_format_for(records: PointRecords) -> int:
        """Pick the smallest LAS 1.4 point format that carries the attributes present.

        Args:
            records: the points to be written.

        Returns:
            A point format id: `8` when `nir` is present, `7` when RGB is present, else `6`. All three are the LAS 1.4
            formats with `gps_time` and the wide (16-bit) class/return fields, so the canonical attribute table
            round-trips without truncation.
        """
        if "nir" in records:
            return 8
        if any(channel in records for channel in ("red", "green", "blue")):
            return 7
        return 6

    @staticmethod
    def _extent(values: np.ndarray) -> tuple[float, float]:
        """Return the lowest and the highest coordinate of an axis; one that is NaN or infinite cannot be written."""
        placed = values[np.isfinite(values)]
        return (float(placed.min()), float(placed.max())) if len(placed) else (0.0, 0.0)

    @classmethod
    def _scales_for(cls, records: PointRecords, scales: Sequence[float]) -> tuple[float, ...]:
        """Make the steps larger where the points lie too far apart to be numbered in them.

        Args:
            records: the points to be written.
            scales: the steps of the file they came from, or the default ones.

        Returns:
            The step of each axis, ten times as large as often as it takes.
        """
        chosen = []
        for values, scale in zip((records.x, records.y, records.z), scales, strict=True):
            low, high = cls._extent(values)
            while (high - low) / scale >= 2 * cls._REACH:
                scale *= 10
            chosen.append(scale)
        return tuple(chosen)

    @staticmethod
    def _whole(value: float, step: float) -> float:
        """Return the whole number at or below a value, or the multiple of the step when that divides no whole number.

        Files that start there share one grid, `k * step`, so they can be merged and a round coordinate stays round.
        """
        per_unit = 1.0 / step
        unit = 1.0 if per_unit >= 1 and abs(per_unit - round(per_unit)) < 1e-6 * per_unit else step
        return math.floor(value / unit) * unit

    @classmethod
    def _offsets_for(
        cls, records: PointRecords, scales: Sequence[float], stored: Sequence[float] | None
    ) -> tuple[float, ...]:
        """Choose the offset of each axis.

        Args:
            records: the points to be written.
            scales: the step of each axis.
            stored: the offsets of the file the points came from, or `None`.

        Returns:
            The stored offset where the points still fit around it. Else the whole number at or below the lowest
            coordinate, z included, or the middle one when they do not fit above that. For a table with no points the
            stored one, or zero.
        """
        if not len(records) and stored is not None:
            return tuple(stored)
        chosen = []
        for axis, (values, scale) in enumerate(zip((records.x, records.y, records.z), scales, strict=True)):
            low, high = cls._extent(values)
            if stored is not None and max(abs(low - stored[axis]), abs(high - stored[axis])) / scale < cls._REACH:
                chosen.append(stored[axis])
            else:
                start = cls._whole(low, scale)
                fits = (high - start) / scale < cls._REACH
                chosen.append(start if fits else cls._whole((low + high) / 2, scale))
        return tuple(chosen)

    @staticmethod
    def _declare_extras(header: laspy.LasHeader, records: PointRecords) -> None:
        """Declare every attribute that is no standard dimension as an `ExtraBytes` dimension.

        Args:
            header: the header to add them to.
            records: the points to be written.

        Raises:
            ValueError: when one has more than two axes (a scalar or a vector per point can be stored, no more).
        """
        for name, values in records.attributes.items():
            if name in STANDARD:
                continue
            if values.ndim > 2:
                raise ValueError(
                    f"{name!r} extra dimension has {values.ndim} axes; write supports a scalar (N,) or vector "
                    f"(N, k) ExtraBytes dimension only"
                )
            # A vector (N, k) extra is declared as a k-element field; a scalar (N,) extra as its plain dtype.
            extra_type = np.dtype((values.dtype, values.shape[1])) if values.ndim > 1 else values.dtype
            header.add_extra_dim(laspy.ExtraBytesParams(name=name, type=extra_type))


class LasSink(Sink):
    """Writes point tables to one `.las` or `.laz` file, one after another.

    Built by :meth:`LasWriter.open`. The file has the attributes of the table it was opened with, and every table
    written has to carry the same ones. It is an :class:`~pointclouds.io.base.Unfinished` file until it is closed.
    """

    def __init__(self, path: Path, packer: LasPacker) -> None:
        """Create the file.

        Args:
            path: the file to write.
            packer: what turns the tables into its records.
        """
        self.path = path
        self._packer = packer
        self._unfinished = Unfinished(path)
        compress = path.suffix.lower() == ".laz"
        self._file = laspy.open(str(self._unfinished.part), mode="w", header=packer.header, do_compress=compress)

    def write(self, records: PointRecords) -> None:
        """Add points to the file.

        Args:
            records: the points, with the attributes the file was opened for.

        Raises:
            ValueError: when the attributes are other ones, or a point has no place; see :meth:`LasPacker.pack`.
            OverflowError: when a value does not fit the stored representation; see :meth:`LasWriter.open`.

        Examples:
            - The three points twice:
                ```python
                >>> import tempfile
                >>> records = PointRecords(np.arange(3.0), np.zeros(3), np.zeros(3))
                >>> path = Path(tempfile.mkdtemp()) / "three.las"
                >>> sink = LasWriter().open(path, records)
                >>> sink.write(records)
                >>> sink.write(records)
                >>> LasReader(sink.close()).header.count
                6

                ```
        """
        self._file.write_points(self._packer.pack(records))

    def close(self) -> Path:
        """Finish the file: the header gets the point count and the extent.

        Returns:
            The path written.

        Examples:
            - Until then it has another name:
                ```python
                >>> import tempfile
                >>> records = PointRecords(np.arange(3.0), np.zeros(3), np.zeros(3))
                >>> path = Path(tempfile.mkdtemp()) / "three.las"
                >>> sink = LasWriter().open(path, records)
                >>> [file.name for file in path.parent.iterdir()], sink.close().name
                (['three.las.part'], 'three.las')

                ```
        """
        self._file.close()
        return self._unfinished.finish()

    def abandon(self) -> None:
        """Remove the unfinished file.

        Examples:
            - Nothing is left behind:
                ```python
                >>> import tempfile
                >>> records = PointRecords(np.arange(3.0), np.zeros(3), np.zeros(3))
                >>> path = Path(tempfile.mkdtemp()) / "three.las"
                >>> sink = LasWriter().open(path, records)
                >>> sink.abandon()
                >>> list(path.parent.iterdir())
                []

                ```
        """
        self._file.close()
        self._unfinished.discard()


class LasWriter(ChunkedWriter):
    """Writes a `.las` or `.laz` file, whole or in parts.

    The suffix picks the container: `.laz` is LAZ-compressed (via the core `lazrs` backend), `.las` is not. The output
    is always LAS 1.4, in the smallest point format that holds the attributes present, so a cloud with RGB or NIR keeps
    it. A standard dimension goes to its LAS field; any other attribute is written as an `ExtraBytes` dimension of its
    own dtype.

    **A written file carries every dimension its point format declares.** All of 6, 7 and 8 mandate `gps_time` (7 and 8
    add RGB, 8 adds NIR). One the cloud does not carry is written zero-filled, so reading the file back shows it as
    present.

    Examples:
        - A file written in parts, none of which knows of the others:
            ```python
            >>> import tempfile
            >>> from pathlib import Path
            >>> import numpy as np
            >>> records = PointRecords(np.arange(5.0), np.zeros(5), np.zeros(5), {"intensity": np.arange(5)})
            >>> path = Path(tempfile.mkdtemp()) / "parts.laz"
            >>> with LasWriter().open(path, records) as sink:
            ...     for chunk in records.chunks(2):
            ...         sink.write(chunk)
            >>> LasReader(path).read().column("intensity").tolist()
            [0, 1, 2, 3, 4]

            ```
    """

    options: ClassVar[frozenset[str]] = frozenset({"scales", "offsets"})

    def open(
        self,
        path: str | Path,
        template: PointRecords,
        encoding: Encoding | None = None,
        *,
        scales: tuple[float, float, float] | None = None,
        offsets: tuple[float, float, float] | None = None,
        **options: Any,
    ) -> LasSink:
        """Start a file.

        Args:
            path: the file to write; its suffix decides whether it is compressed.
            template: a table with the attributes and the CRS the file will have. Its points are not written, but where
                they lie decides the offsets when none are given.
            encoding: the scales and offsets of the LAS file the points came from. With the same ones every coordinate
                is stored as the whole number it was. An offset the points have moved too far away from is not used.
            scales: the step coordinates are rounded to, per axis; `None` means those of `encoding`, or else a
                centimetre (1e-7 degrees for longitude and latitude). Points too far apart for the step get a larger
                one, unless it is given here.
            offsets: the number subtracted from each axis before it is stored; `None` means those of `encoding`, or the
                whole number below the lowest coordinate of `template`, which keeps the stored integers in range.
            **options: none are known.

        Returns:
            The sink to write to.

        Raises:
            UnsupportedFormatError: when the suffix is neither `.las` nor `.laz`.
            ValueError: when an extra dimension has more than two axes.
            TypeError: when an option is not known.
        """
        self._refuse(options)
        resolved = Path(path)
        if resolved.suffix.lower() not in _SUFFIXES:
            raise UnsupportedFormatError(
                f"{resolved.name!r} is not a LAS/LAZ file; expected one of {sorted(_SUFFIXES)}"
            )
        return LasSink(resolved, LasPacker(template, encoding, scales=scales, offsets=offsets))


#: LAS and LAZ, as the registry knows them.
FORMAT = Format("las", frozenset(_SUFFIXES), LasReader, LasWriter)


def read_header(path: str | Path) -> LasHeaderInfo:
    """Read the header of a LAS/LAZ file, touching no point records.

    Args:
        path: the file to open.

    Returns:
        A :class:`LasHeaderInfo` with count, bounds, CRS, dimensions and format metadata.

    Raises:
        FileNotFoundError: when the path does not exist.
        ValueError: when the suffix is neither `.las` nor `.laz`.

    Examples:
        - Without reading a point:
            ```python
            >>> import tempfile
            >>> path = Path(tempfile.mkdtemp()) / "three.laz"
            >>> _ = LasWriter().write(PointRecords(np.arange(3.0), np.zeros(3), np.zeros(3)), path)
            >>> read_header(path).count, read_header(path).bounds
            (3, (0.0, 0.0, 2.0, 0.0))

            ```
    """
    header = LasReader(path).header
    assert isinstance(header, LasHeaderInfo)  # noqa: S101 - a LAS file always has one
    return header


def read_points(path: str | Path, dimensions: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    """Read the point records of a LAS/LAZ file.

    Args:
        path: the file to open.
        dimensions: dimension names to read, case-insensitive. `None` reads every standard dimension this
            engine maps (the canonical attribute table) **plus** every extra/`ExtraBytes` dimension the file
            carries. A given list reads exactly those standard dimensions.

    Returns:
        A mapping of lower-case dimension name to array. A standard dimension the file's point format does not
        declare comes back as a zero-length array of the right dtype, never as a missing key; extra dimensions
        (only included when `dimensions` is `None`) keep their own native dtype.

    Raises:
        FileNotFoundError: when the path does not exist.
        ValueError: when the suffix is neither `.las` nor `.laz`.
        KeyError: when a requested dimension is not one this engine knows.

    Examples:
        - Read one dimension, and see that one the file does not declare comes back empty:
            ```python
            >>> import tempfile
            >>> from pathlib import Path
            >>> import numpy as np
            >>> path = Path(tempfile.mkdtemp()) / "three.las"
            >>> write(path, np.arange(3.0), np.zeros(3), np.zeros(3))
            >>> arrays = read_points(path, dimensions=("X", "red"))
            >>> arrays["x"].tolist(), arrays["red"].size
            ([0.0, 1.0, 2.0], 0)

            ```
    """
    records = LasReader(path).read(dimensions)
    return records.as_dict(None if dimensions is None else STANDARD.resolve(dimensions))


def read_points_chunked(
    path: str | Path,
    points_per_iteration: int = 1_000_000,
    dimensions: tuple[str, ...] | None = None,
) -> Iterator[dict[str, np.ndarray]]:
    """Stream a LAS/LAZ file's records in fixed-size chunks, without materialising the whole cloud.

    This is the linear-streaming counterpart to :func:`read_points`, for a plain `.laz` tile of 10^7-10^8
    points that is *not* COPC/EPT-indexed: COPC/EPT windowing gives spatial access, but a non-indexed tile still
    needs a way to be read a slice at a time. Built on `laspy.open(...).chunk_iterator`.

    Args:
        path: the file to open.
        points_per_iteration: how many points each yielded chunk holds (the last is whatever remains).
        dimensions: dimension names to read, case-insensitive. `None` reads every standard dimension this
            engine maps **plus** every extra/`ExtraBytes` dimension the file carries, as :func:`read_points`
            does. A given list reads exactly those standard dimensions.

    Yields:
        One record mapping per chunk, under the same contract as :func:`read_points`: lower-case dimension name
        to array, a dimension the format omits present as a zero-length array.

    Raises:
        FileNotFoundError: when the path does not exist.
        ValueError: when the suffix is neither `.las` nor `.laz`, or `points_per_iteration` is not positive.
        KeyError: when a requested dimension is not one this engine knows.

    Examples:
        - Five points, two at a time:
            ```python
            >>> import tempfile
            >>> from pathlib import Path
            >>> import numpy as np
            >>> path = Path(tempfile.mkdtemp()) / "five.las"
            >>> write(path, np.arange(5.0), np.zeros(5), np.zeros(5))
            >>> [arrays["x"].tolist() for arrays in read_points_chunked(path, 2)]
            [[0.0, 1.0], [2.0, 3.0], [4.0]]

            ```
    """
    for records in LasReader(path).iter_chunks(points_per_iteration, dimensions):
        yield records.as_dict(None if dimensions is None else STANDARD.resolve(dimensions))


def write(
    path: str | Path,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    attributes: dict[str, np.ndarray] | None = None,
    crs: CRS | None = None,
    scales: tuple[float, float, float] = (0.01, 0.01, 0.01),
    offsets: tuple[float, float, float] | None = None,
) -> None:
    """Write a point cloud to `path` as `.las` / `.laz`, round-tripping its attributes and CRS.

    The suffix picks the container: `.laz` is LAZ-compressed (via the core `lazrs` backend), `.las` is
    uncompressed. The point format is chosen from the attributes present, so a
    cloud carrying RGB or NIR is written to a format that can hold it. Standard canonical dimensions go to their
    LAS fields; any other attribute is written as an `ExtraBytes` dimension of its own dtype.

    **A written file carries every dimension its point format declares.** The output is always a LAS 1.4 format
    (6, 7 or 8), all of which mandate `gps_time` (7/8 add RGB, 8 adds NIR). A dimension the cloud does not
    carry is written **zero-filled**, so reading the file back shows that dimension present (length `N`) rather
    than absent - the "empty means absent" convention describes a *fresh* read, not a round-trip, since the file
    on disk genuinely has the field. Only the dimensions the cloud populated carry meaningful values.

    Args:
        path: destination file; the suffix (`.las` / `.laz`) decides compression.
        x: `(N,)` x-coordinates.
        y: `(N,)` y-coordinates.
        z: `(N,)` z-coordinates.
        attributes: a mapping of lower-case dimension name to `(N,)` array for every non-coordinate dimension
            to write; `None` or an empty array for an absent one.
        crs: the CRS to record, as a :class:`pyproj.CRS`, or `None` to write no SRS.
        scales: the per-axis quantisation step stored in the header (default centimetre precision).
        offsets: the per-axis offset stored in the header; `None` uses the whole number at or below each axis's
            minimum, which keeps the scaled integer coordinates in range for a large extent.

    Raises:
        ValueError: when the suffix is neither `.las` nor `.laz`, an attribute's length is neither 0 nor `len(x)`, or a
            field of whole numbers would get a fraction, such as an intensity of 0.5.
        OverflowError: propagated from laspy when a value does not fit the stored representation - a coordinate
            outside the scaled `int32` range for the given `scales` / `offsets`, or a field beyond its LAS
            bit width (e.g. `return_number` above 15 on a point format with a 4-bit return field). The write
            path does no range clamping; pick `scales` / `offsets` (or values) that fit.

    Examples:
        - Write two points and read them back:
            ```python
            >>> import tempfile
            >>> from pathlib import Path
            >>> import numpy as np
            >>> path = Path(tempfile.mkdtemp()) / "two.laz"
            >>> write(path, np.array([1.0, 2.0]), np.zeros(2), np.zeros(2), attributes={"intensity": np.array([7, 8])})
            >>> arrays = read_points(path)
            >>> arrays["x"].tolist(), arrays["intensity"].tolist()
            ([1.0, 2.0], [7, 8])

            ```
    """
    # cast=False: the values go to the file as given. laspy range-checks the bit-packed fields and raises
    # OverflowError; casting to the canonical uint8 first would wrap 257 to a valid-looking 1 and hide it.
    records = PointRecords(x, y, z, attributes, crs=crs, cast=False)
    LasWriter().write(records, path, scales=scales, offsets=offsets)
