"""What every file format fills in, and the registry that finds the right one.

A format is described by a :class:`Format`: its name, its suffixes, and the classes that read and write it. What those
classes can do is told by the interface they are built on, so a format never has to fake an ability it lacks:

- :class:`Reader` reads a source whole. Its :attr:`~Reader.header` answers questions without reading a point.
- :class:`ChunkedReader` also goes through it a number of points at a time.
- :class:`WindowedReader` also reads only a part: a box, a resolution, an octree level (a :class:`Window`).
- :class:`Writer` writes a table, and :class:`ChunkedWriter` also takes it in parts, through a :class:`Sink`.

:data:`FORMATS` holds the formats this package reads and writes, and those other packages advertise in the entry-point
group `pointclouds.formats`. Two formats may share a suffix, as LAS and COPC do: the registry picks by what is needed.
"""

from __future__ import annotations

import math
import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property, reduce
from importlib.metadata import entry_points
from pathlib import Path
from types import TracebackType
from typing import Any, ClassVar, Protocol, Self, TypeVar, overload, runtime_checkable

import numpy as np
from pyproj import CRS
from pyproj.exceptions import CRSError

from pointclouds.errors import MissingDimensionError, UnsupportedFormatError
from pointclouds.geometry import BBox
from pointclouds.io.remote import Url
from pointclouds.records import PointRecords
from pointclouds.schema import STANDARD

__all__ = [
    "FORMATS",
    "ChunkedReader",
    "ChunkedWriter",
    "Encoding",
    "FileObject",
    "Format",
    "FormatRegistry",
    "Header",
    "Reader",
    "Sink",
    "Unfinished",
    "Window",
    "WholeReader",
    "WindowedReader",
    "Writer",
]


@runtime_checkable
class Header(Protocol):
    """What a source says about itself without giving a single point.

    Each format has a class of its own with these attributes and more of its own; nothing has to be inherited.

    Attributes:
        count: how many points the source holds.
        bounds: `(xmin, ymin, xmax, ymax)` of them.
        crs: their CRS, or `None` when the source names none.
        dimensions: the dimension names as the format spells them.
        attributes: the names a read gives them, in this package's vocabulary and without the coordinates. A dimension
            this package does not read is left out. A format that learns of some of its dimensions only from the points
            may leave those out too.
        version: the version of the format.
    """

    @property
    def count(self) -> int:
        """How many points the source holds."""

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """The extent of the points, `(xmin, ymin, xmax, ymax)`."""

    @property
    def crs(self) -> CRS | None:
        """The CRS the source names, or `None`."""

    @property
    def dimensions(self) -> tuple[str, ...]:
        """The dimension names as the format spells them."""

    @property
    def attributes(self) -> tuple[str, ...]:
        """The names a read gives the dimensions, without the coordinates."""

    @property
    def version(self) -> str:
        """The version of the format."""


@runtime_checkable
class FileObject(Protocol):
    """What an open file has to offer to be read from: `read`, `seek` and `tell`.

    Structural and not `io.IOBase`, which neither laspy's own remote stream nor an `fsspec` handle inherits.
    """

    def read(self, size: int = -1) -> bytes:
        """Read up to `size` bytes, all that remain when it is negative.

        Args:
            size: how many bytes at most.

        Returns:
            The bytes; fewer than asked for at the end.

        Examples:
            - As any file does:
                ```python
                >>> import io
                >>> io.BytesIO(b"LASF").read(2)
                b'LA'

                ```
        """

    def seek(self, offset: int, whence: int = 0) -> int:
        """Move to an offset and return the new position.

        Args:
            offset: how far.
            whence: from where: `0` the start, `1` the position, `2` the end.

        Returns:
            The new position, from the start.

        Examples:
            - To the end:
                ```python
                >>> import io
                >>> io.BytesIO(b"LASF").seek(0, 2)
                4

                ```
        """

    def tell(self) -> int:
        """Return the position.

        Returns:
            The position, from the start.

        Examples:
            - After reading three bytes:
                ```python
                >>> import io
                >>> handle = io.BytesIO(b"LASF")
                >>> _ = handle.read(3)
                >>> handle.tell()
                3

                ```
        """


class Encoding:
    """How a file stored its points, so that they can be written back the same way.

    A format with a choice has a frozen dataclass on this one, which its reader fills in and its writer follows. A
    writer ignores that of another format. A cloud carries the encoding of its file through every operation, and asks it
    here what is left of it when the points are not those of the file any more.
    """

    def after_moving(self, crs: CRS | None = None) -> Encoding | None:
        """Return what still suits the points after their coordinates have been computed anew.

        Args:
            crs: the CRS they are in now, when it is another one than before.

        Returns:
            `None`, for a format that does not say otherwise: the writer chooses.

        Examples:
            - A LAS file keeps a step that is finer than a centimetre:
                ```python
                >>> from pointclouds.io.las import LasEncoding
                >>> LasEncoding((0.001, 0.001, 1.0), (5.0, 5.0, 0.0)).after_moving()
                LasEncoding(scales=(0.001, 0.001, 0.01), offsets=None)

                ```
        """

    def merged_with(self, other: Encoding | None) -> Encoding | None:
        """Return what suits the points of two clouds in one file.

        Args:
            other: the encoding of the other cloud; `None` for one that has none, such as one built from arrays.

        Returns:
            This one when both are equal, and otherwise `None` for a format that does not say otherwise.

        Examples:
            - A finer step wins, and an encoding nobody can compare it with leaves the choice to the writer:
                ```python
                >>> from pointclouds.io.las import LasEncoding
                >>> survey = LasEncoding((0.001, 0.001, 0.001))
                >>> survey.merged_with(LasEncoding((0.01, 0.01, 0.01))) == survey, survey.merged_with(Encoding())
                (True, None)

                ```
        """
        return self if self == other else None

    @staticmethod
    def common(encodings: Iterable[Encoding | None]) -> Encoding | None:
        """Return what suits the points of any number of clouds in one file.

        Args:
            encodings: that of each cloud.

        Returns:
            The encodings merged one after the other; `None` when no cloud has one.

        Examples:
            - The finest step of three files:
                ```python
                >>> from pointclouds.io.las import LasEncoding
                >>> Encoding.common(LasEncoding((step, step, step)) for step in (0.01, 0.001, 0.1)).scales
                (0.001, 0.001, 0.001)

                ```
        """
        parts = list(encodings)
        known = [part for part in parts if part is not None]
        # Those without one count once, and are merged into the others: they have no class to ask.
        return reduce(
            lambda one, other: None if one is None else one.merged_with(other),
            known[1:] + [None] * (len(known) < len(parts)),
            known[0] if known else None,
        )


@dataclass(frozen=True)
class Window:
    """The part of a source to read.

    It is checked when it is built, so a malformed one is refused before anything is opened, which on a remote source
    is worth having.

    Attributes:
        bbox: `(xmin, ymin, xmax, ymax)` in the source's CRS, edges included; `None` for the whole extent. All of z is
            kept.
        resolution: the point spacing to aim for, in the units of the coordinates; `None` for every point.
        level: an octree level or a `range` of them, for a caller who would rather name it than a spacing. What a level
            means is up to the format.
        dimensions: the attributes to return, in any case; `None` for all there are.

    Examples:
        - The parts are brought to one form:
            ```python
            >>> window = Window((0, 0, 10, 10), dimensions=("Intensity", "intensity"))
            >>> window.bbox.width, window.dimensions
            (10.0, ('intensity',))

            ```
        - A resolution and a level say the same thing, so only one may be given:
            ```python
            >>> Window(resolution=0.5, level=3)
            Traceback (most recent call last):
                ...
            ValueError: pass either resolution= or level=, not both; they are two ways to say the same thing

            ```
    """

    bbox: BBox | None
    resolution: float | None
    level: int | range | None
    dimensions: tuple[str, ...] | None

    def __init__(
        self,
        bbox: BBox | Sequence[float] | None = None,
        resolution: float | None = None,
        level: int | range | None = None,
        dimensions: Iterable[str] | None = None,
    ) -> None:
        """Check every part and bring it to one form.

        Args:
            bbox: the box, as a :class:`~pointclouds.geometry.BBox` or four numbers.
            resolution: the point spacing to aim for.
            level: an octree level or a `range` of them.
            dimensions: the attributes to return, in any case.

        Raises:
            ValueError: when the box is malformed or not finite, the resolution is not a positive, finite number, the
                level is not a whole number or a range of them from zero up, or both of the last two are given.
            UnknownDimensionError: when a dimension is not one this package knows. It is also a `KeyError`.
        """
        if resolution is not None and level is not None:
            raise ValueError("pass either resolution= or level=, not both; they are two ways to say the same thing")
        if resolution is not None and (not math.isfinite(resolution) or resolution <= 0):
            raise ValueError(f"resolution must be a positive, finite number; got {resolution!r}")
        self._check_level(level)
        # The class is frozen, so the fields are set through object.__setattr__ - once, here.
        object.__setattr__(self, "bbox", None if bbox is None else BBox.of(bbox, finite=True))
        object.__setattr__(self, "resolution", None if resolution is None else float(resolution))
        object.__setattr__(self, "level", level)
        object.__setattr__(self, "dimensions", None if dimensions is None else STANDARD.resolve(tuple(dimensions)))

    @property
    def standard(self) -> tuple[str, ...]:
        """The standard dimensions to read: those asked for, or all.

        Examples:
            - Named or not:
                ```python
                >>> Window(dimensions=("Z", "Intensity")).standard
                ('z', 'intensity')
                >>> "classification" in Window().standard
                True

                ```
        """
        return STANDARD.resolve(self.dimensions)

    @staticmethod
    def _check_level(level: int | range | None) -> None:
        """Refuse a level no octree has.

        Args:
            level: the level given.

        Raises:
            ValueError: when it is a `bool` (which Python counts as a number), a fraction, negative, or an empty range.
        """
        if isinstance(level, range):
            if level.start < 0:
                raise ValueError(f"level range must start at a non-negative octree level; got {level!r}")
            if not level:
                raise ValueError(f"level range is empty, so it selects nothing; got {level!r}")
        elif level is not None and (isinstance(level, bool) or not isinstance(level, int)):
            raise ValueError(f"level must be a non-negative int or a range of octree levels; got {level!r}")
        elif level is not None and level < 0:
            raise ValueError(f"level must be a non-negative octree level; got {level!r}")


class Reader(ABC):
    """Reads one source. It holds no file open: every call opens what it needs and closes it again.

    A subclass answers :meth:`read`, and `_read_header` when the format has a header.

    Attributes:
        source: what it reads, as it was given.
    """

    #: Whether it reads from a URL as well as from this machine.
    remote: ClassVar[bool] = False

    #: How a source is read, for messages: "it cannot be read whole / in chunks / in windows".
    _way: ClassVar[str] = "whole"

    def __init__(self, source: Any) -> None:
        """Remember the source; nothing is opened yet.

        Args:
            source: a path, a URL or a file object, as far as the format takes them.
        """
        self.source = source

    @classmethod
    def reads(cls, source: Any) -> bool:
        """Whether a source of the right kind holds what this reader needs.

        Args:
            source: a path, a URL or a file object the format recognises.

        Returns:
            `True`, unless the format has to look inside: a `.laz` file may or may not have the octree of COPC.

        Examples:
            - Both are `.laz` files:
                ```python
                >>> from pointclouds.io.copc import CopcReader
                >>> CopcReader.reads("examples/data/sample.copc.laz")  # doctest: +SKIP
                True
                >>> CopcReader.reads("examples/data/sample.laz")  # doctest: +SKIP
                False

                ```
        """
        return True

    def __repr__(self) -> str:
        """Name the class and the source."""
        return f"{type(self).__name__}({self.source!r})"

    @cached_property
    def header(self) -> Header | None:
        """What the source says about itself, read on first use and kept; `None` for a format without a header.

        Returns:
            The header, whose class is the format's own.

        Examples:
            - The points stay where they are:
                ```python
                >>> from pointclouds.io.las import LasReader
                >>> LasReader("examples/data/sample.laz").header.count  # doctest: +SKIP
                400

                ```
        """
        return self._read_header()

    @property
    def encoding(self) -> Encoding | None:
        """How the points are stored, when the format can store them in more ways than one."""
        return None

    def _read_header(self) -> Header | None:
        """Read the header. A format that has one overrides this."""
        return None

    @abstractmethod
    def read(self, dimensions: Iterable[str] | None = None) -> PointRecords:
        """Read every point.

        Args:
            dimensions: the attributes to read, in any case; `None` for all there are.

        Returns:
            The points, in the source's CRS.

        Examples:
            - The coordinates always come along:
                ```python
                >>> from pointclouds.io.las import LasReader
                >>> LasReader("examples/data/sample.laz").read(("Classification",)).names  # doctest: +SKIP
                ('x', 'y', 'z', 'classification')

                ```
        """


class WholeReader(Reader):
    """A reader of a format that can only be read whole, and says nothing about its points before that."""

    def read(self, dimensions: Iterable[str] | None = None) -> PointRecords:
        """Read every point.

        Args:
            dimensions: the attributes to keep, in any case; `None` for all there are.

        Returns:
            The points.

        Raises:
            MissingDimensionError: when the file has no such attribute. It is also a `ValueError`. A standard one that
                the file lacks is left out, as for any other format.

        Examples:
            - One attribute of two:
                ```python
                >>> import tempfile
                >>> from pointclouds.io.text import TextReader, TextWriter
                >>> records = PointRecords([1.0], [2.0], [3.0], {"intensity": [40], "speed": np.array([0.5])})
                >>> path = TextWriter().write(records, Path(tempfile.mkdtemp()) / "one.xyz")
                >>> TextReader(path).read(("Speed",)).names
                ('x', 'y', 'z', 'speed')

                ```
        """
        records = self._decode()
        if dimensions is None:
            return records
        names = tuple(name.lower() for name in dimensions)
        if unknown := [name for name in names if name not in records and name not in STANDARD]:
            raise MissingDimensionError(f"{self.source!s} has no {unknown}; it has {list(records.names)}")
        return records.select(names)

    @abstractmethod
    def _decode(self) -> PointRecords:
        """Read the file with every attribute."""


class ChunkedReader(Reader):
    """A reader that can go through a source without holding all of it in memory."""

    _way: ClassVar[str] = "in chunks"

    @abstractmethod
    def iter_chunks(self, size: int, dimensions: Iterable[str] | None = None) -> Iterator[PointRecords]:
        """Read the points a number at a time.

        Args:
            size: how many points each table holds; the last holds what remains.
            dimensions: the attributes to read, in any case; `None` for all there are.

        Returns:
            An iterator over the tables, in the order of the source.

        Examples:
            - Two at a time:
                ```python
                >>> import tempfile
                >>> from pointclouds.io.las import LasReader, LasWriter
                >>> records = PointRecords(np.arange(5.0), np.zeros(5), np.zeros(5))
                >>> path = LasWriter().write(records, Path(tempfile.mkdtemp()) / "five.laz")
                >>> [chunk.x.tolist() for chunk in LasReader(path).iter_chunks(2)]
                [[0.0, 1.0], [2.0, 3.0], [4.0]]

                ```
        """


class WindowedReader(Reader):
    """A reader that can read a part of a source without reading the rest.

    The steps are the same for every such format and are written here. A subclass says how to fetch.
    """

    _way: ClassVar[str] = "in windows"

    def window(self, window: Window) -> PointRecords:
        """Read the points in a window.

        Args:
            window: which part to read.

        Returns:
            The points, clipped exactly to the box, in the source's CRS. A window with nothing in it gives a table with
            no points.

        Raises:
            ValueError: when the format has no such level.

        Examples:
            - Both edges are in it:
                ```python
                >>> import tempfile
                >>> from pointclouds.io.copc import CopcReader, CopcWriter
                >>> records = PointRecords(np.arange(5.0), np.zeros(5), np.zeros(5))
                >>> path = CopcWriter().write(records, Path(tempfile.mkdtemp()) / "five.copc.laz")
                >>> sorted(CopcReader(path).window(Window((1, -1, 3, 1))).x.tolist())
                [1.0, 2.0, 3.0]

                ```
        """
        self._check_level(window.level)
        records = self._fetch(window)
        if window.bbox is not None:
            records = records.take(window.bbox.contains(records.x, records.y))
        return records

    def read(self, dimensions: Iterable[str] | None = None) -> PointRecords:
        """Read every point: a window without limits.

        Args:
            dimensions: the attributes to read, in any case; `None` for all there are.

        Returns:
            The points, in the source's CRS.

        Examples:
            - In the order of the octree, which is not that of the points:
                ```python
                >>> import tempfile
                >>> from pointclouds.io.copc import CopcReader, CopcWriter
                >>> records = PointRecords(np.arange(5.0), np.zeros(5), np.zeros(5))
                >>> path = CopcWriter().write(records, Path(tempfile.mkdtemp()) / "five.copc.laz")
                >>> sorted(CopcReader(path).read().x.tolist())
                [0.0, 1.0, 2.0, 3.0, 4.0]

                ```
        """
        return self.window(Window(dimensions=dimensions))

    def _check_level(self, level: int | range | None) -> None:
        """Refuse a level this format cannot serve. Any that a :class:`Window` allows is accepted unless overridden."""

    @abstractmethod
    def _fetch(self, window: Window) -> PointRecords:
        """Fetch at least the points of a window, opening the source once.

        Args:
            window: which part to read.

        Returns:
            The points, with only the attributes asked for. Points outside the box are allowed; they are clipped after.
        """


#: The types a column of whole numbers can be written in, in the order they are tried, and what each holds exactly. The
#: narrow ones are left out but for `bool`, so that the type does not depend on the values more than it has to.
_WHOLE = {"i4": (-(2**31), 2**31 - 1), "u4": (0, 2**32 - 1), "f8": (-(2**53), 2**53)}


def storable(label: str, values: np.ndarray, kinds: Iterable[str]) -> np.ndarray:
    """Return a column in a number type a format has.

    Args:
        label: the name of the column, for the message.
        values: the column.
        kinds: the type codes the format has, such as `"u1"` or `"f8"`.

    Returns:
        The column as it is when the format has its type, and otherwise in one that holds every value exactly.

    Raises:
        ValueError: when there is none.

    Examples:
        - PLY has no 64-bit whole numbers. These fit in 32 bits:
            ```python
            >>> storable("id", np.array([1, 70_000]), ("i4", "f8")).dtype
            dtype('int32')

            ```
    """
    known = set(kinds)
    if values.dtype.str[1:] in known:
        return values
    if values.dtype.kind == "b":
        return values.astype(np.uint8)
    fitting: Iterator[str]
    if values.dtype.kind == "f":
        fitting = (code for code in ("f4", "f8") if code in known and _survives(values, code))
    else:
        # Compared as Python numbers: NumPy would turn both sides into fractions first, and find them equal.
        low, high = (int(values.min()), int(values.max())) if len(values) else (0, 0)
        fitting = (code for code, (least, most) in _WHOLE.items() if code in known and least <= low <= high <= most)
    chosen = next(fitting, None)
    if chosen is None:
        raise ValueError(f"the format has no number type that holds every value of {label!r} ({values.dtype})")
    return values.astype(chosen)


def _survives(values: np.ndarray, precision: str) -> bool:
    """Whether every fraction is the same number in a precision, NaN included."""
    with np.errstate(over="ignore"):
        return np.array_equal(values.astype(precision), values, equal_nan=True)


def single_words(labels: Iterable[str]) -> list[str]:
    """Return labels without spaces, for a header that separates its words with them.

    Args:
        labels: the labels, all different.

    Returns:
        The labels in the same order, with an underscore for every space.

    Raises:
        ValueError: when two of them would become the same.

    Examples:
        - LAS allows a space in the name of an extra dimension:
            ```python
            >>> single_words(["x", "Pulse width"])
            ['x', 'Pulse_width']

            ```
    """
    given: dict[str, str] = {}
    for label in labels:
        word = "_".join(label.split())
        if word in given:
            raise ValueError(f"{given[word]!r} and {label!r} would both be called {word!r} in the file; rename one")
        given[word] = label
    return list(given)


def crs_to_text(crs: CRS) -> str:
    """Return a CRS on one line: by its code when it has one, else in full.

    Args:
        crs: the CRS.

    Returns:
        Text that :func:`crs_from_text` understands.

    Examples:
        - By its code:
            ```python
            >>> crs_to_text(CRS.from_epsg(28992))
            'EPSG:28992'

            ```
    """
    authority = crs.to_authority(min_confidence=100)
    return ":".join(authority) if authority else crs.to_wkt()


def crs_from_text(comments: Iterable[str]) -> CRS | None:
    """Return the CRS a file names in a comment `crs ...`, as the writers of this package leave it.

    Args:
        comments: the comments of the file.

    Returns:
        The CRS; `None` when no comment names one.

    Examples:
        - Any other comment is left alone, also one that happens to start with the word:
            ```python
            >>> crs_from_text(["made by a scanner", "crs EPSG:28992"]).to_epsg()
            28992
            >>> crs_from_text(["crs of the site is unknown"]) is None
            True

            ```
    """
    for comment in comments:
        word, _, text = comment.strip().partition(" ")
        if word == "crs":
            try:
                return CRS.from_user_input(text)
            except CRSError:
                continue
    return None


class Unfinished:
    """A file that takes its place when it is whole.

    It grows beside its destination, under the same name with `.part` added. A file that is there already is therefore
    replaced by a whole one or not at all, and it can be the one being read. As a context manager it is finished at the
    end of the block, and discarded when the block fails.

    Attributes:
        path: the destination.
        part: where to write until then.

    Examples:
        - A failure leaves what was there:
            ```python
            >>> import tempfile
            >>> path = Path(tempfile.mkdtemp()) / "notes.txt"
            >>> _ = path.write_text("old")
            >>> with Unfinished(path) as part:
            ...     _ = part.write_text("new")
            ...     raise OSError("disk full")
            Traceback (most recent call last):
                ...
            OSError: disk full
            >>> path.read_text(), len(list(path.parent.iterdir()))
            ('old', 1)

            ```
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        """Choose where to write; nothing is created yet.

        Args:
            path: the destination.
        """
        self.path = Path(path)
        self.part = self.path.with_name(self.path.name + ".part")

    def finish(self) -> Path:
        """Move the file to its destination.

        Returns:
            The destination.

        Raises:
            OSError: when what is there cannot be replaced, such as a file that is open on Windows. What was written is
                removed then.
        """
        try:
            return self.part.replace(self.path)
        except OSError:
            self.discard()
            raise

    def discard(self) -> None:
        """Remove what was written."""
        self.part.unlink(missing_ok=True)

    def __enter__(self) -> Path:
        """Return where to write."""
        return self.part

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        """Finish the file, or discard it when the block raised."""
        if error is None:
            self.finish()
        else:
            self.discard()


class Sink(ABC):
    """Takes a table at a time and writes them to one file.

    Used in a `with` block it finishes the file at the end, or gives it up when the block fails.

    Attributes:
        path: where it writes.
    """

    path: Any

    @abstractmethod
    def write(self, records: PointRecords) -> None:
        """Add points to the file.

        Args:
            records: the points; the first table decides which attributes the file has.

        Examples:
            - The same table twice:
                ```python
                >>> import tempfile
                >>> from pointclouds.io.las import LasReader, LasWriter
                >>> records = PointRecords(np.arange(5.0), np.zeros(5), np.zeros(5))
                >>> path = Path(tempfile.mkdtemp()) / "five.laz"
                >>> sink = LasWriter().open(path, records)
                >>> sink.write(records)
                >>> sink.write(records)
                >>> len(LasReader(sink.close()).read())
                10

                ```
        """

    @abstractmethod
    def close(self) -> Any:
        """Finish the file.

        Returns:
            The path written.

        Examples:
            - The file is there from then on:
                ```python
                >>> import tempfile
                >>> from pointclouds.io.las import LasReader, LasWriter
                >>> records = PointRecords(np.arange(5.0), np.zeros(5), np.zeros(5))
                >>> path = Path(tempfile.mkdtemp()) / "five.laz"
                >>> sink = LasWriter().open(path, records)
                >>> path.exists(), sink.close().exists()
                (False, True)

                ```
        """

    @abstractmethod
    def abandon(self) -> None:
        """Give the file up after an error, leaving nothing behind that looks complete.

        Examples:
            - Nothing is left of it:
                ```python
                >>> import tempfile
                >>> from pointclouds.io.las import LasReader, LasWriter
                >>> records = PointRecords(np.arange(5.0), np.zeros(5), np.zeros(5))
                >>> path = Path(tempfile.mkdtemp()) / "five.laz"
                >>> sink = LasWriter().open(path, records)
                >>> sink.write(records)
                >>> sink.abandon()
                >>> list(path.parent.iterdir())
                []

                ```
        """

    def __enter__(self) -> Self:
        """Start writing."""
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        """Finish the file, or give it up when the block raised."""
        if error is None:
            self.close()
        else:
            self.abandon()


class Writer(ABC):
    """Writes a table to a file. It has no state, so one can write any number of files.

    Attributes:
        options: the names of the options the format has. Anything else is refused.
    """

    options: ClassVar[frozenset[str]] = frozenset()

    @classmethod
    def writes(cls, records: PointRecords) -> bool:
        """Whether this format is meant for a table, when another one with the same suffix may be.

        Args:
            records: what is to be written.

        Returns:
            `True`, unless the format is for one kind of table: a `.ply` file holds splats or plain points.

        Examples:
            - A table with an attribute of a splat is not a plain point set:
                ```python
                >>> from pointclouds.io.splat import GaussianPlyWriter
                >>> plain = PointRecords([0.0], [0.0], [0.0])
                >>> GaussianPlyWriter.writes(plain), GaussianPlyWriter.writes(plain.with_columns(opacity=[1.0]))
                (False, True)

                ```
        """
        return True

    def _refuse(self, options: Mapping[str, Any]) -> None:
        """Refuse options the format does not have, since a typo would otherwise change nothing without a word.

        Args:
            options: what the caller passed and no parameter took.

        Raises:
            TypeError: when there is one, naming those the format has.
        """
        unknown = sorted(set(options) - self.options)
        if unknown:
            has = f"it takes {sorted(self.options)}" if self.options else "it takes none"
            raise TypeError(f"{type(self).__name__} has no option(s) {unknown}; {has}")

    @abstractmethod
    def write(self, records: PointRecords, path: Any, encoding: Encoding | None = None, **options: Any) -> Any:
        """Write points to a file, replacing it when it exists.

        Args:
            records: the points, with their CRS.
            path: the file to write.
            encoding: how the file the points came from stored them; followed as far as it is this format's own.
            **options: the format's own options, which win over `encoding`.

        Returns:
            The path written.

        Examples:
            - As a table for a spreadsheet:
                ```python
                >>> import tempfile
                >>> from pointclouds.io.text import TextWriter
                >>> records = PointRecords([1.5], [2.0], [3.0])
                >>> TextWriter().write(records, Path(tempfile.mkdtemp()) / "one.csv").read_text().split()
                ['x,y,z', '1.5,2.0,3.0']

                ```
        """


class ChunkedWriter(Writer):
    """A writer that also takes the points in parts, so that they never have to be in memory together."""

    @abstractmethod
    def open(self, path: Any, template: PointRecords, encoding: Encoding | None = None, **options: Any) -> Sink:
        """Start a file.

        Args:
            path: the file to write.
            template: a table with the attributes and the CRS the file will have; its points are not written.
            encoding: see :meth:`Writer.write`.
            **options: see :meth:`Writer.write`.

        Returns:
            The sink to write to. Use it in a `with` block, or close it.

        Examples:
            - The template says which attributes there are, and is not written:
                ```python
                >>> import tempfile
                >>> from pointclouds.io.las import LasReader, LasWriter
                >>> records = PointRecords(np.arange(5.0), np.zeros(5), np.zeros(5))
                >>> path = Path(tempfile.mkdtemp()) / "five.laz"
                >>> with LasWriter().open(path, records) as sink:
                ...     sink.write(records.take(slice(2)))
                >>> len(LasReader(path).read())
                2

                ```
        """

    def write(self, records: PointRecords, path: Any, encoding: Encoding | None = None, **options: Any) -> Any:
        """Write points to a file: a sink that is given one table.

        Args:
            records: the points, with their CRS.
            path: the file to write.
            encoding: how the file the points came from stored them.
            **options: the format's own options.

        Returns:
            The path written.

        Examples:
            - Read back:
                ```python
                >>> import tempfile
                >>> from pointclouds.io.las import LasReader, LasWriter
                >>> records = PointRecords(np.arange(5.0), np.zeros(5), np.zeros(5))
                >>> path = LasWriter().write(records, Path(tempfile.mkdtemp()) / "five.laz")
                >>> LasReader(path).read().x.tolist()
                [0.0, 1.0, 2.0, 3.0, 4.0]

                ```
        """
        with self.open(path, records, encoding, **options) as sink:
            sink.write(records)
        return sink.path


def _name_of(source: Any) -> str:
    """Return the name of a source for a message, and for its suffix."""
    if (url := Url.of(source)) is not None:
        return url.name
    return Path(source).name if isinstance(source, str | os.PathLike) else "the given file object"


@dataclass(frozen=True)
class Format:
    """A file format: how to recognise it, and the classes that read and write it.

    Attributes:
        name: what it is called, such as `"las"`.
        suffixes: the file suffixes it uses, in lower case with the dot.
        reader: the class that reads it, or `None` when it can only be written.
        writer: the class that writes it, or `None` when it can only be read.
        claims: tells whether a source is of this format when the suffix does not, such as a directory or an open file.
            It must answer `False` and not raise for a source it cannot judge.
    """

    name: str
    suffixes: frozenset[str]
    reader: type[Reader] | None = None
    writer: type[Writer] | None = None
    claims: Callable[[Any], bool] | None = None

    def suffix_of(self, source: str | os.PathLike[str]) -> str:
        """Return the suffix by which a path or URL is one of this format.

        Args:
            source: the path or the URL.

        Returns:
            The longest suffix of the format that the name ends in, in any case; empty when there is none.

        Examples:
            - The more of the name a format accounts for, the better it fits:
                ```python
                >>> indexed = Format("indexed", frozenset({".laz", ".copc.laz"}))
                >>> indexed.suffix_of("tile.copc.LAZ"), indexed.suffix_of("tile.laz"), indexed.suffix_of("tile.las")
                ('.copc.laz', '.laz', '')

                ```
        """
        name = _name_of(source).lower()
        return max(
            (suffix for suffix in self.suffixes if name.endswith(suffix) and name != suffix), key=len, default=""
        )

    def recognises(self, source: Any) -> bool:
        """Whether a source is, or may be, of this format.

        Args:
            source: a path, a URL or a file object.

        Returns:
            `True` when its suffix is one of the format's, or the format claims it.

        Examples:
            - By suffix, in any case:
                ```python
                >>> plain = Format("plain", frozenset({".xyz"}))
                >>> plain.recognises("cloud.XYZ"), plain.recognises("cloud.las")
                (True, False)

                ```
        """
        if isinstance(source, str | os.PathLike) and self.suffix_of(source):
            return True
        return self.claims is not None and self.claims(source)


R = TypeVar("R", bound=Reader)
W = TypeVar("W", bound=Writer)


class FormatRegistry:
    """The formats there are, asked in the order they were registered.

    Examples:
        - A registry names what it knows when it is asked for something else:
            ```python
            >>> class PlainWriter(Writer):
            ...     def write(self, records, path, encoding=None, **options):
            ...         return path
            >>> formats = FormatRegistry([Format("plain", frozenset({".xyz"}), writer=PlainWriter)], plugins=None)
            >>> formats.writer_for("out.xyz").write(None, "out.xyz")
            'out.xyz'
            >>> formats.writer_for("out.las")
            Traceback (most recent call last):
                ...
            pointclouds.errors.UnsupportedFormatError: cannot write 'out.las'; expected one of ['.xyz']

            ```
    """

    def __init__(self, formats: Iterable[Format] = (), *, plugins: str | None = "pointclouds.formats") -> None:
        """Start with some formats.

        Args:
            formats: the formats, in the order to ask them.
            plugins: the entry-point group other packages advertise a :class:`Format` in, or `None` for none. It is
                read the first time no registered format will do.
        """
        self._formats: dict[str, Format] = {}
        self._plugins = plugins
        for fmt in formats:
            self.register(fmt)

    def __iter__(self) -> Iterator[Format]:
        """Go through the registered formats, in the order they are asked."""
        return iter(tuple(self._formats.values()))

    def register(self, fmt: Format) -> None:
        """Add a format, after the ones there are.

        Args:
            fmt: the format.

        Raises:
            ValueError: when a different format has its name.
        """
        if self._formats.setdefault(fmt.name, fmt) != fmt:
            raise ValueError(f"the format name {fmt.name!r} is already taken by {self._formats[fmt.name]}")

    def load_plugins(self) -> None:
        """Register the formats installed packages advertise. Asking again does nothing."""
        group, self._plugins = self._plugins, None
        if group is not None:
            for plugin in entry_points(group=group):
                self.register(plugin.load())

    @overload
    def reader_for(self, source: Any) -> Reader: ...

    # A type checker refuses an abstract class where `type[R]` is asked for, but takes one for a callable giving an R.
    @overload
    def reader_for(self, source: Any, needs: Callable[..., R]) -> R: ...

    def reader_for(self, source: Any, needs: Any = Reader) -> Any:
        """Return a reader for a source.

        Args:
            source: a path, a URL or a file object.
            needs: what the reader has to be able to do: :class:`Reader`, :class:`ChunkedReader` or
                :class:`WindowedReader`.

        Returns:
            A reader of the format that recognises the source and can do it. The source is looked into only when there
            is more than one.

        Raises:
            UnsupportedFormatError: when no format recognises the source, or none of those that do can do what is
                needed. It is also a `ValueError`.
            TypeError: when the source is neither a path nor an open file.
        """
        if not isinstance(source, str | os.PathLike | FileObject):
            raise TypeError(f"source must be a path or a file object with read/seek/tell; got {type(source).__name__}")
        for _ in range(2):
            known = list(self._readers(source, needs))
            if len(known) == 1:
                return known[0](source)
            if known:
                # The name fits several formats, so the content decides. The first one explains it when none will do.
                return next((reader for reader in known if reader.reads(source)), known[0])(source)
            self.load_plugins()
        raise UnsupportedFormatError(self._why_not(source, needs))

    def open(self, source: Any) -> Reader:
        """Return the reader that can do the most with a source.

        For a caller who has a source and no plan yet: one that reads in windows when the source has an index, else one
        that reads in chunks, else one that reads it whole. What it can do is a question of its class.

        Args:
            source: a path, a URL or an open file. A file is taken for COPC, which is the only format read from one.

        Returns:
            The reader. The source has been looked into where the name alone does not tell.

        Raises:
            FileNotFoundError: when there is no such file and its name fits several formats, so it has to be looked
                into. For any other name it comes up when the reader is used.
            UnsupportedFormatError: when no format recognises the source. It is also a `ValueError`.
            TypeError: when the source is neither a path nor an open file.

        Examples:
            - A file with an index is read in windows:
                ```python
                >>> from pointclouds.io import FORMATS, Window
                >>> reader = FORMATS.open("examples/data/sample.copc.laz")  # doctest: +SKIP
                >>> reader.header.count, reader.header.crs.to_epsg()  # doctest: +SKIP
                (1600, 28992)
                >>> len(reader.window(Window((155000, 463000, 155020, 463020))))  # doctest: +SKIP
                121

                ```
            - One without an index, in chunks:
                ```python
                >>> import tempfile
                >>> from pointclouds.io import FORMATS
                >>> from pointclouds.io.las import LasWriter
                >>> records = PointRecords(np.arange(5.0), np.zeros(5), np.zeros(5))
                >>> path = LasWriter().write(records, Path(tempfile.mkdtemp()) / "five.laz")
                >>> [len(chunk) for chunk in FORMATS.open(path).iter_chunks(3)]
                [3, 2]

                ```
        """
        for needs in (WindowedReader, ChunkedReader):
            for reader in self._readers(source, needs):
                if reader.reads(source):
                    return reader(source)
        return self.reader_for(source)

    def _readers(self, source: Any, needs: type) -> Iterator[type[Reader]]:
        """Go through the readers that recognise a source, can do what is needed and reach the source."""
        for fmt in self:
            reader = fmt.reader
            if reader is None or not issubclass(reader, needs) or not (reader.remote or Url.of(source) is None):
                continue
            if fmt.recognises(source):
                yield reader

    def _why_not(self, source: Any, needs: Any) -> str:
        """Say why no reader will do: the format is unknown, cannot do it, or cannot do it from a server."""
        name = _name_of(source)
        able = [fmt.name for fmt in self._able("reader", needs)]
        known = [fmt.name for fmt in self if fmt.reader is not None and fmt.recognises(source)]
        if known and Url.of(source) is not None:
            there = [fmt.name for fmt in self._able("reader", needs) if fmt.reader is not None and fmt.reader.remote]
            return f"{name!r} is on a server, from which these formats are read: {', '.join(there)}; download it first"
        if known:
            return (
                f"{name!r} has the format {known[0]!r}, which cannot be read {needs._way}; formats that can: "
                f"{', '.join(able)}"
            )
        return f"no format reads {name!r}; expected one of {self._suffixes('reader', needs)}"

    @overload
    def writer_for(self, path: Any, *, records: PointRecords | None = None) -> Writer: ...

    @overload
    def writer_for(self, path: Any, needs: Callable[..., W], *, records: PointRecords | None = None) -> W: ...

    def writer_for(self, path: Any, needs: Any = Writer, *, records: PointRecords | None = None) -> Any:
        """Return a writer for a path.

        Args:
            path: the file to write; its suffix decides.
            needs: what the writer has to be able to do: :class:`Writer` or :class:`ChunkedWriter`.
            records: what is to be written, for a suffix that several formats share, such as `.ply`.

        Returns:
            A writer of the format with the longest suffix the name ends in, and of the first one of those: `.copc.laz`
            is written as COPC, and `.laz` as LAZ although COPC reads it too.

        Raises:
            UnsupportedFormatError: when there is none, listing the suffixes that can be written. It is also a
                `ValueError`.
        """
        for _ in range(2):
            fitting = [fmt for fmt in self._able("writer", Writer) if fmt.suffix_of(path)]
            longest = max((len(fmt.suffix_of(path)) for fmt in fitting), default=0)
            for fmt in fitting:
                writer = fmt.writer
                if writer is None or not issubclass(writer, needs) or len(fmt.suffix_of(path)) < longest:
                    continue
                if records is None or writer.writes(records):
                    return writer()
            self.load_plugins()
        raise UnsupportedFormatError(
            f"cannot write {Path(path).name!r}; expected one of {self._suffixes('writer', needs)}"
        )

    def _able(self, side: str, needs: type) -> list[Format]:
        """Return the formats that have a reader, or a writer, of some kind."""
        return [fmt for fmt in self if (cls := getattr(fmt, side)) is not None and issubclass(cls, needs)]

    def _suffixes(self, side: str, needs: type) -> list[str]:
        """Return the suffixes of the formats that have a reader, or a writer, of some kind."""
        return sorted({suffix for fmt in self._able(side, needs) for suffix in fmt.suffixes})


#: The formats this package reads and writes. The modules of `pointclouds.io` register theirs when it is imported.
FORMATS = FormatRegistry()
