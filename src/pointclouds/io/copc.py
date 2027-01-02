"""COPC spatially-indexed windowed reads: pull back a bounding box, or a coarser level of detail. (T-16).

A COPC file is a LAZ 1.4 whose chunks are laid out as an octree, with the tree's index stored in the file. That
layout is what makes a *windowed* read possible: given a bounding box, only the chunks whose octree voxels
overlap it are fetched and decompressed, and given a target resolution, only the octree levels coarse enough to
satisfy it are visited. The alternative - :func:`pointclouds.io.las.read_points` followed by a mask - reads and
decompresses every record first, which is the cost COPC exists to avoid.

:class:`CopcReader` reads one, and two functions do the same with plain arrays, mirroring :mod:`pointclouds.io.las`:

- :func:`read_header` answers `count` / `bounds` / `crs` plus the octree's root `spacing`, touching no
  point record - the same header-first contract the LAS engine keeps.
- :func:`read_window` runs the query and returns record arrays, taken from the point table every reader builds
  (:class:`pointclouds.records.PointRecords`), so a window maps onto :class:`~pointclouds.points.PointCloud`
  exactly as a full read does.

`laspy` provides the octree traversal (:class:`laspy.CopcReader`) and `lazrs` the per-chunk decompression;
both are already core dependencies, so nothing here needs an extra. Everything imports with the core set
(numpy, laspy, pyproj) and never touches GDAL.

A COPC source may be a local path, a URL, or a file object exposing `read` / `seek` / `tell` (the
:class:`~pointclouds.io.base.FileObject` protocol). A URL is opened with `fsspec` (the `[cloud]` extra) for each read,
and only the parts needed are fetched. A caller who reads many windows opens the file and passes the handle, which keeps
what was fetched. The handle must be seekable - COPC is a random-access format - and it stays the caller's to close.

**EPT lives in its sibling** :mod:`pointclouds.io.ept`. An Entwine tileset is a directory of files behind an
`ept.json` rather than a single indexed file, so it needs its own traversal and fetch path; both engines hand
back the same windowed-read surface and build the same point table.

**A corrupt octree reads short, silently.** laspy skips hierarchy entries it cannot parse, so a truncated or
partially-transferred COPC - one whose hierarchy EVLR is damaged but whose header still parses - reads back as a
smaller, plausible-looking cloud rather than raising. There is no integrity check here that compares the summed
hierarchy point counts against the header's count; a caller that needs that guarantee should verify the
transfer out of band.
"""

from __future__ import annotations

import os
import struct
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, ClassVar

import laspy
import lazrs
import numpy as np
from laspy.copc import Bounds
from laspy.errors import LaspyException, LazError
from laspy.vlrs.known import LasZipVlr
from laspy.vlrs.vlrlist import VLRList

from pointclouds.errors import UnsupportedFormatError
from pointclouds.geometry import BBox
from pointclouds.io.base import Encoding, FileObject, Format, Unfinished, Window, WindowedReader, Writer
from pointclouds.io.las import LasEncoding, LasHeaderInfo, LasPacker, LasWriter
from pointclouds.io.octree import Octree
from pointclouds.io.remote import Url
from pointclouds.records import PointRecords

__all__ = [
    "FORMAT",
    "CopcHeaderInfo",
    "CopcReader",
    "CopcWriter",
    "FileObject",
    "Source",
    "is_copc",
    "read_header",
    "read_window",
]

#: A COPC file is LAZ-compressed by definition (the octree is a chunk layout, and chunks only exist in LAZ), so
#: an uncompressed `.las` can never be one.
_SUFFIXES = {".laz"}


#: What a source may be: a path, or an already-open file object (an `fsspec` handle, a `BytesIO`, ...).
Source = str | os.PathLike[str] | FileObject


def _is_file_object(source: Source) -> bool:
    """Whether `source` is an open file rather than a path."""
    return isinstance(source, FileObject)


@dataclass(frozen=True)
class CopcHeaderInfo(LasHeaderInfo):
    """A COPC file's header, plus the one octree property a caller needs to choose a `resolution`.

    Everything :class:`~pointclouds.io.las.LasHeaderInfo` carries is answered the same way here, from the
    header alone. This subclass adds:

    Attributes:
        spacing: the root node's point spacing, in the data's own units (metres for a projected CRS). The octree
            halves it at every level, so a level `n` node has spacing `spacing / 2**n`. This is the number
            `resolution=` is measured against - ask for `resolution=spacing` and only the root is read.

    Examples:
        `spacing` is what turns a target resolution into an octree depth, so a caller can work out how deep a
        view will have to go before paying for the read:

        >>> info = CopcHeaderInfo(
        ...     count=1600,
        ...     bounds=(155000.0, 463000.0, 155078.0, 463078.0),
        ...     crs=None,
        ...     dimensions=("X", "Y", "Z"),
        ...     version="1.4",
        ...     point_format=6,
        ...     spacing=7.8,
        ... )
        >>> info.spacing / 2**2  # the spacing two levels down
        1.95

        Everything the LAS header answers is here too, so the file's extent and size are known before any
        record is read:

        >>> info.count, info.bounds[:2]
        (1600, (155000.0, 463000.0))
    """

    spacing: float


def _resolve(source: Source) -> Path | FileObject:
    """Validate `source` if it is a path, and pass a file object through untouched.

    Args:
        source: the COPC file to open, as a path or an open file object.

    Returns:
        The resolved :class:`~pathlib.Path`, or `source` itself when it is a file object.

    Raises:
        FileNotFoundError: when a path does not exist, naming the path rather than surfacing laspy's error.
        UnsupportedFormatError: when a path's suffix is not `.laz`.
        TypeError: when `source` is neither a path nor a read/seek/tell file object.
    """
    if not isinstance(source, (str, os.PathLike)) and _is_file_object(source):
        return source
    if not isinstance(source, (str, os.PathLike)):
        raise TypeError(f"source must be a path or a file object with read/seek/tell; got {type(source).__name__}")
    resolved = _named(source)
    if not resolved.is_file():
        raise FileNotFoundError(f"no such point cloud file: {resolved}")
    return resolved


def _named(path: str | os.PathLike[str]) -> Path:
    """Return a path whose name can be that of a COPC file, and refuse any other.

    Args:
        path: the path.

    Returns:
        It, as a :class:`~pathlib.Path`.

    Raises:
        UnsupportedFormatError: when it does not end in `.laz`.
    """
    named = Path(path)
    if named.suffix.lower() not in _SUFFIXES:
        raise UnsupportedFormatError(
            f"{named.name!r} is not a COPC file; COPC is always LAZ-compressed, so the suffix must be "
            f"'.laz' (conventionally '.copc.laz')"
        )
    return named


class CopcReader(WindowedReader):
    """Reads a COPC file, or a part of it, through its octree.

    A window opens the source once. A file object given as the source is rewound before every read and left open:
    whoever opened it closes it.

    Examples:
        - A coarse view of a file costs its root node:
            ```python
            >>> reader = CopcReader("examples/data/sample.copc.laz")  # doctest: +SKIP
            >>> reader.header.count, reader.header.spacing  # doctest: +SKIP
            (1600, 7.8)
            >>> len(reader.window(Window(resolution=reader.header.spacing)))  # doctest: +SKIP
            100

            ```
    """

    remote: ClassVar[bool] = True

    @classmethod
    def reads(cls, source: Source) -> bool:
        """Whether a file has an octree. One on a server is taken to: nothing else can read it there.

        Args:
            source: a path, a URL or a file object.

        Returns:
            `True` when it has.

        Raises:
            FileNotFoundError: when there is no such file.

        Examples:
            - Two `.laz` files:
                ```python
                >>> CopcReader.reads("examples/data/sample.copc.laz")  # doctest: +SKIP
                True
                >>> CopcReader.reads("examples/data/sample.laz")  # doctest: +SKIP
                False

                ```
        """
        return Url.of(source) is not None or is_copc(source)

    def _read_header(self) -> CopcHeaderInfo:
        """Read the header and the octree's root properties, touching no point record."""
        with self._open() as reader:
            return self._describe(reader)

    @staticmethod
    def _describe(reader: laspy.CopcReader) -> CopcHeaderInfo:
        """Take the metadata out of an open reader."""
        return CopcHeaderInfo.from_laspy(reader.header, spacing=float(reader.copc_info.spacing))

    @property
    def encoding(self) -> LasEncoding:
        """The scales and offsets of the file, which written back give the same coordinates to the last digit."""
        header = self.header
        assert isinstance(header, CopcHeaderInfo)  # noqa: S101 - a COPC file always has one
        return LasEncoding(header.scales, header.offsets)

    def _fetch(self, window: Window) -> PointRecords:
        """Run one octree query.

        laspy rounds the edges of the box to the file's coordinate scale, so its answer can hold a point a fraction of a
        step outside.
        """
        with self._open() as reader:
            # The source is open and its header parsed, so keep it: asking for it later costs nothing more.
            self.__dict__.setdefault("header", self._describe(reader))
            # An empty file has no extent to clamp a box to, and nothing to look for in it.
            box = window.bbox if reader.header.point_count else None
            bounds = None if box is None else self._bounds(box, reader.header)
            points = reader.query(bounds=bounds, resolution=window.resolution, level=window.level)
            crs = self.header.crs if self.header is not None else None
            return PointRecords.from_laspy(points, window.standard, extras=window.dimensions is None, crs=crs)

    @contextmanager
    def _open(self) -> Iterator[laspy.CopcReader]:
        """Open the source as a COPC reader, translating laspy's "not a COPC" error into a `ValueError`.

        Yields:
            An open :class:`laspy.CopcReader`.

        Raises:
            FileNotFoundError: when a path does not exist.
            UnsupportedFormatError: when the file carries no COPC octree - a plain LAS/LAZ, which has no windows and
                which :class:`~pointclouds.io.las.LasReader` should read instead.
            laspy.errors.LazError: when the `lazrs` backend is missing. Re-raised unchanged rather than relabelled
                "no octree", because the file is COPC - the environment cannot decompress it, and the whole-file
                read the "no octree" message points at would fail for the same reason.
            laspy.errors.LaspyException: for any other structural read failure (a truncated or corrupt file). Also
                re-raised unchanged, for the same reason.
            ValueError: when the source is a non-seekable file object - COPC needs random access.
        """
        url = Url.of(self.source)
        if url is None:
            resolved = _resolve(self.source)
            by_path = isinstance(resolved, Path)
            advice = (
                "read it whole with PointCloud.read_file() instead" if by_path else "give its path to read it whole"
            )
            with self._open_file(resolved, advice) as reader:
                yield reader
        else:
            with url.open() as handle, self._open_file(handle, "download it to read it whole") as reader:
                yield reader

    @staticmethod
    @contextmanager
    def _open_file(resolved: Path | FileObject, advice: str) -> Iterator[laspy.CopcReader]:
        """Open a file that is known to be there; `advice` is what to do when it has no octree.

        Args:
            resolved: the file, which exists.
            advice: what to do instead, for the message.

        Yields:
            An open :class:`laspy.CopcReader`.

        Raises:
            UnsupportedFormatError: when the file has no octree.
            ValueError: when a file object cannot seek.
        """
        try:
            if isinstance(resolved, Path):
                reader = laspy.CopcReader.open(resolved)
            else:
                # COPC is random-access: laspy seeks all over the file. A non-seekable handle (an uncached remote
                # stream) cannot serve a window - say so rather than let seek() raise an opaque
                # UnsupportedOperation. seekable() is optional on the FileObject protocol (laspy's own
                # HttpRangeStream lacks it), so a missing one is taken as "seekable".
                seekable = getattr(resolved, "seekable", None)
                if seekable is not None and not seekable():
                    raise ValueError(
                        "a COPC window needs a seekable file object (laspy seeks across the octree); open the "
                        "handle with caching enabled, or pass a path"
                    )
                # Rewind: laspy reads the header from wherever the handle happens to sit, so a second read of the
                # same handle - a header read followed by a window read - would otherwise start mid-file.
                resolved.seek(0)
                # close_fd=False: the caller opened this handle, so the caller closes it. laspy's own default would
                # close it on exit, which would break a caller reading several windows out of one fsspec handle.
                reader = laspy.CopcReader(resolved, close_fd=False)
        except LazError:
            # A missing lazrs backend is not "no octree" - the file is COPC, the environment just cannot read LAZ.
            raise
        except LaspyException as exc:
            # Only laspy's "not a valid COPC" means the file genuinely has no octree. Any other LaspyException is a
            # structural read failure (e.g. a truncated file) and must not be relabelled into a misdirecting
            # "read it whole instead" - that path would fail too.
            #
            # This matches an unversioned laspy-internal string (observed on laspy 2.7.0:
            # "This file is not a valid COPC, it does not have a COPC VLR"). The coupling is deliberate and
            # test-guarded: test_a_plain_laz_is_not / test_a_genuine_non_copc_still_says_so run against a real
            # plain LAZ, so a laspy rewording fails the suite loudly rather than silently leaking a raw exception.
            if "not a valid COPC" not in str(exc):
                raise
            label = resolved.name if isinstance(resolved, Path) else "the given file object"
            raise UnsupportedFormatError(
                f"{label} carries no COPC octree, so it cannot be read through a window; {advice} ({exc})"
            ) from exc
        with reader:
            yield reader

    @staticmethod
    def _bounds(bbox: BBox, header: laspy.LasHeader) -> Bounds:
        """Turn a validated 2-D bounding box into the laspy `Bounds` the octree query takes, clamped to the file.

        The box stays 2-D on purpose: laspy extends it over the file's full z range before querying, so no point is
        ever dropped for its elevation. Filtering in z is a cloud operation, not a read window.

        The box is clamped to the file's own x/y extent. laspy clips in scaled `int32` space
        (`np.round((mins - offset) / scale)`), which overflows for coordinates past roughly `±2.1e7` at a
        centimetre scale and silently returns zero points. Clamping first means a generously large or sentinel box
        reads the whole cloud, which is what "give me everything in this area" has to mean.

        Args:
            bbox: the box, in the file's CRS.
            header: the open file's header, read for its `x_min` / `y_min` / `x_max` / `y_max` extent.

        Returns:
            The equivalent :class:`laspy.copc.Bounds`, clamped to the file's extent.
        """
        xmin, ymin, xmax, ymax = bbox
        return Bounds(
            mins=np.array([max(xmin, header.x_min), max(ymin, header.y_min)]),
            maxs=np.array([min(xmax, header.x_max), min(ymax, header.y_max)]),
        )


class CopcWriter(Writer):
    """Writes a `.copc.laz` file: a LAZ file whose points are ordered by the nodes of an octree, with an index.

    Any LAZ reader reads it whole. One that knows the index reads a box or a coarse view of it alone, which
    :class:`CopcReader` does. The points are written in another order than they had; which of them the first levels hold
    is up to :class:`~pointclouds.io.octree.Octree`.

    The points have to be in memory together. The index is one page, which a reader fetches whole: 32 bytes a node.

    Examples:
        - A coarse view of what was written, and all of it:
            ```python
            >>> import tempfile
            >>> import numpy as np
            >>> x, y = (axis.ravel() for axis in np.mgrid[0:200, 0:200] * 0.5)
            >>> path = Path(tempfile.mkdtemp()) / "plane.copc.laz"
            >>> reader = CopcReader(CopcWriter().write(PointRecords(x, y, x + y), path))
            >>> reader.header.count, reader.header.spacing
            (40000, 2.56)
            >>> len(reader.window(Window(level=0))), len(reader.window(Window((10, 10, 12, 12))))
            (3042, 25)

            ```
    """

    options: ClassVar[frozenset[str]] = LasWriter.options

    #: The start of the file's first VLR is fixed by the format, and so is its content: the info below, padded.
    _INFO_SIZE: ClassVar[int] = 160

    def write(
        self,
        records: PointRecords,
        path: str | Path,
        encoding: Encoding | None = None,
        *,
        scales: tuple[float, float, float] | None = None,
        offsets: tuple[float, float, float] | None = None,
        **options: Any,
    ) -> Path:
        """Write points to a file, replacing it by a whole one or not at all.

        Args:
            records: the points, with their CRS.
            path: the file to write, by custom ending in `.copc.laz`.
            encoding: how the file the points came from stored them; see :meth:`~pointclouds.io.las.LasWriter.open`.
            scales: the step coordinates are rounded to, per axis; see :meth:`~pointclouds.io.las.LasWriter.open`.
            offsets: what is subtracted from each axis; see :meth:`~pointclouds.io.las.LasWriter.open`.
            **options: none are known.

        Returns:
            The path written.

        Raises:
            UnsupportedFormatError: when the suffix is not `.laz`.
            ValueError: when a point has no place, or an extra dimension has more than two axes.
            OverflowError: when a value does not fit the stored representation.
            TypeError: when an option is not known.
        """
        self._refuse(options)
        packer = LasPacker(records, encoding, scales=scales, offsets=offsets)
        points = packer.pack(records)
        # The octree is built on the coordinates as they are stored: rounding can take a point across a plane.
        places = np.column_stack([np.asarray(axis) for axis in (points.x, points.y, points.z)])
        octree = Octree.around(places, step=float(min(packer.header.scales[:2])))
        header = packer.header
        header.update(points)
        header.are_points_compressed = True
        header.number_of_evlrs = 1
        with Unfinished(_named(path)) as part, open(part, "wb") as handle:
            self._write(handle, header, points.array, octree, places, records.get("gps_time"))
        return Path(path)

    def _write(
        self,
        handle: BinaryIO,
        header: laspy.LasHeader,
        points: np.ndarray,
        octree: Octree,
        places: np.ndarray,
        times: np.ndarray,
    ) -> None:
        """Write the header, a compressed chunk per node, and the index; then the header again, now it is known.

        Args:
            handle: the file, empty.
            header: the header, with the count and the extent of the points.
            points: the packed records.
            octree: the octree to spread them over.
            places: the coordinates as they are stored.
            times: the GPS time of each point, or an empty array.
        """
        info = laspy.VLR("copc", 1, "COPC info", bytes(self._INFO_SIZE))
        header.vlrs.insert(0, info)
        # Both the header and the compressor describe the chunks, so they are given the same object.
        chunks = lazrs.LazVlr.new_for_compression(header.point_format.id, header.point_format.num_extra_bytes, True)
        header.vlrs.append(LasZipVlr(chunks.record_data()))
        header.write_to(handle)

        compressor = lazrs.LasZipCompressor(handle, chunks)
        compressor.reserve_offset_to_chunk_table()
        entries = bytearray()
        for node in octree.nodes(places):
            start = handle.tell()
            compressor.compress_many(points[node.points].tobytes())
            compressor.finish_current_chunk()
            entries += struct.pack("<4iQ2i", *node.key, start, handle.tell() - start, len(node.points))
        compressor.done()

        header.start_of_first_evlr = handle.tell()
        index = laspy.VLR("copc", 1000, "COPC hierarchy", bytes(entries))
        VLRList([index]).write_to(handle, as_extended=True)
        first, last = (float(times.min()), float(times.max())) if len(times) else (0.0, 0.0)
        info.record_data = struct.pack(
            "<5d2Q2d", *octree.middle, octree.halfsize, octree.spacing, handle.tell() - len(entries), len(entries),
            first, last,
        ).ljust(self._INFO_SIZE, b"\0")  # fmt: skip
        handle.seek(0)
        header.write_to(handle, ensure_same_size=True)


#: COPC, as the registry knows it. It shares `.laz` with plain LAZ: a file is taken for COPC when a window is asked
#: for, and written as COPC when its name says so.
FORMAT = Format("copc", frozenset({*_SUFFIXES, ".copc.laz"}), CopcReader, CopcWriter, claims=_is_file_object)


def is_copc(source: Source) -> bool:
    """Report whether `source` carries a COPC octree.

    This is the cheap question: it reads the header, the VLRs and the octree's root hierarchy page, never a
    point record. On a remote source that is two range requests, not one - the root page sits past the point
    data.

    Args:
        source: the file to inspect, as a path or an open file object.

    Returns:
        `True` when the file is a valid COPC, `False` when it is a plain LAS/LAZ with no octree.

    Raises:
        FileNotFoundError: when a path does not exist.
        ValueError: when a path's suffix is not `.laz` - an uncompressed `.las` is never COPC.
        laspy.errors.LazError: when the `lazrs` backend is missing. A predicate must not answer `False` to a
            question it could not evaluate, so a backend failure surfaces rather than being swallowed.
        laspy.errors.LaspyException: when the file is structurally broken (truncated or corrupt) - distinct from
            "a valid file with no octree", which is the only case that returns `False`.

    Examples:
        An indexed cloud answers yes, and a plain LAZ answers no rather than raising - that is the question:

        >>> is_copc("examples/data/sample.copc.laz")  # doctest: +SKIP
        True
        >>> is_copc("examples/data/sample.laz")  # doctest: +SKIP
        False

        Which makes it the way to choose a read path for a file of unknown provenance:

        >>> path = "examples/data/sample.laz"  # doctest: +SKIP
        >>> read_window(path, bbox=(0, 0, 1, 1)) if is_copc(path) else "read it whole instead"  # doctest: +SKIP
        'read it whole instead'
    """
    # Resolve FIRST, outside the try: a bad suffix or a missing file is an error, not a "no" answer, and both
    # raise ValueError - which the `except ValueError` below would otherwise swallow into a wrong False. This
    # call is load-bearing, not redundant with the one inside `_open`; do not remove it.
    resolved = source if Url.of(source) is not None else _resolve(source)
    try:
        with CopcReader(resolved)._open():
            return True
    except ValueError:
        return False


def read_header(source: Source) -> CopcHeaderInfo:
    """Read a COPC file's header and octree root properties, touching no point records.

    Args:
        source: the COPC file to open, as a path or an open file object.

    Returns:
        A :class:`CopcHeaderInfo` with count, bounds, CRS, dimensions, format metadata and the root `spacing`.

    Raises:
        FileNotFoundError: when a path does not exist.
        ValueError: when a path's suffix is not `.laz`, or the file carries no COPC octree.

    Examples:
        The size and extent of a cloud are answerable before deciding whether to read any of it:

        >>> info = read_header("examples/data/sample.copc.laz")  # doctest: +SKIP
        >>> info.count, info.spacing  # header only - no records touched  # doctest: +SKIP
        (1600, 7.8)

        `spacing` says what a coarse read will cost: asking for it reads the root node alone:

        >>> info = read_header("examples/data/sample.copc.laz")  # doctest: +SKIP
        >>> read_window("examples/data/sample.copc.laz", resolution=info.spacing)["x"].size  # doctest: +SKIP
        100
    """
    header = CopcReader(source).header
    assert isinstance(header, CopcHeaderInfo)  # noqa: S101 - a COPC file always has one
    return header


def read_window(
    source: Source,
    *,
    bbox: tuple[float, float, float, float] | None = None,
    resolution: float | None = None,
    level: int | range | None = None,
    dimensions: tuple[str, ...] | None = None,
) -> dict[str, np.ndarray]:
    """Read only the points a window selects, using the file's octree rather than scanning every record.

    With no argument at all this reads the whole cloud, which is the honest default but also the expensive one -
    the point of the function is to pass a window.

    Args:
        source: the COPC file to open, as a path or an open file object.
        bbox: `(xmin, ymin, xmax, ymax)` in the file's CRS. Only chunks whose octree voxel overlaps the box are
            fetched, and the points are then clipped exactly to the box, to the float edge. 2-D: the full z
            range is always kept. A box larger than the file is clamped to the file's extent; a non-finite
            corner is rejected.
        resolution: target point spacing in the data's units. The octree is visited only down to the level that
            satisfies it, measured against :attr:`CopcHeaderInfo.spacing`, so a wide view stays cheap. Mutually
            exclusive with `level`.
        level: an exact octree level, or a `range` of them, when a caller would rather name levels than a
            spacing. Mutually exclusive with `resolution`.
        dimensions: dimension names to return, case-insensitive. `None` returns every dimension the package
            maps onto a :class:`~pointclouds.points.PointCloud` field, plus every extra/`ExtraBytes` dimension
            the file carries. This selects what comes back, not what is
            decompressed: laspy decompresses every selected point in full, and the dimensions not asked for are
            dropped afterwards. It trims the result, not the read.

    Returns:
        A mapping of lower-case dimension name to array, under the same contract as
        :func:`pointclouds.io.las.read_points`: a dimension the point format does not declare comes back as a
        zero-length array, never as a missing key. A window that selects nothing gives zero-length arrays
        throughout.

    Raises:
        FileNotFoundError: when a path does not exist.
        ValueError: when a path's suffix is not `.laz`; when the file carries no COPC octree; when `bbox` is
            malformed, non-finite or inverted; when `resolution` is not a positive finite number; when
            `level` is not a non-negative `int` or `range` of octree levels (a `bool`, a float, a
            negative level, or an empty range are all rejected); or when `resolution` and `level` are both
            given.
        KeyError: when a requested dimension is not one this package reads.

    Examples:
        A bounding box reads a corner of the cloud, fetching only the chunks that reach into it:

        >>> arrays = read_window(  # doctest: +SKIP
        ...     "examples/data/sample.copc.laz", bbox=(155000, 463000, 155020, 463020)
        ... )
        >>> arrays["x"].size  # 121 of the file's 1600 points  # doctest: +SKIP
        121

        A resolution reads the whole extent sparsely instead, which is what a zoomed-out view wants:

        >>> coarse = read_window("examples/data/sample.copc.laz", resolution=7.8)  # doctest: +SKIP
        >>> coarse["x"].size, coarse["classification"].size  # doctest: +SKIP
        (100, 100)

        The two compose, and a dimension list selects which arrays come back:

        >>> corner = read_window(  # doctest: +SKIP
        ...     "examples/data/sample.copc.laz",
        ...     bbox=(155000, 463000, 155020, 463020),
        ...     resolution=7.8,
        ...     dimensions=("X", "Y"),
        ... )
        >>> sorted(corner)  # doctest: +SKIP
        ['x', 'y']
    """
    window = Window(bbox, resolution, level, dimensions)  # checked here, before anything is opened
    return CopcReader(source).window(window).as_dict(None if dimensions is None else window.dimensions)
