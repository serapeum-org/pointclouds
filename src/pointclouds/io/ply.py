"""PLY files: the container, and the plain points most of them hold.

PLY says which properties a vertex has and leaves their meaning open, so several kinds of point set are kept in it.
:class:`PlyFile` knows the container only. :class:`PlyReader` and :class:`PlyWriter` take every property for a dimension
of the same name; :mod:`pointclouds.io.splat` has those for a Gaussian splat set, whose properties are encoded.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, ClassVar

import numpy as np

from pointclouds.errors import UnsupportedFormatError
from pointclouds.io.base import (
    Encoding,
    Format,
    Unfinished,
    WholeReader,
    Writer,
    crs_from_text,
    crs_to_text,
    single_words,
    storable,
)
from pointclouds.records import PointRecords

__all__ = ["FORMAT", "PlyElement", "PlyFile", "PlyReader", "PlyWriter"]

#: PLY's names for the number types, the old ones and the sized ones, as NumPy type codes without a byte order.
_TYPES = {
    "char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
    "float": "f4", "double": "f8",
    "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2", "int32": "i4", "uint32": "u4",
    "float32": "f4", "float64": "f8",
}  # fmt: skip


@dataclass(frozen=True)
class PlyElement:
    """One kind of thing a PLY file lists, such as its vertices.

    Attributes:
        count: how many there are.
        properties: the name and the PLY type of each property, in the order they are stored. A list property has the
            type `"list"`.
    """

    count: int
    properties: tuple[tuple[str, str], ...]

    @property
    def names(self) -> tuple[str, ...]:
        """The names of the properties, in the order they are stored.

        Examples:
            - The types are left out:
                ```python
                >>> PlyElement(2, (("x", "float"), ("red", "uchar"))).names
                ('x', 'red')

                ```
        """
        return tuple(name for name, _ in self.properties)

    def dtype(self, order: str) -> np.dtype:
        """Return the dtype of one record.

        Args:
            order: the byte order, `"<"` or `">"`.

        Returns:
            A structured dtype with a field per property.

        Raises:
            KeyError: with the type, when a property has one that is not a number type of PLY.

        Examples:
            - A vertex with a colour:
                ```python
                >>> PlyElement(2, (("x", "float"), ("red", "uchar"))).dtype("<").itemsize
                5

                ```
        """
        return np.dtype([(name, order + _TYPES[kind]) for name, kind in self.properties])


class PlyFile:
    """A PLY file. Its header is read when it is opened, its vertices when they are asked for.

    Attributes:
        path: the file.
        encoding: how the numbers are written: `"binary_little_endian"`, `"binary_big_endian"` or `"ascii"`.
        elements: what the file lists, by name and in the order it is stored.
        comments: the comments in the header, without the word `comment`.

    Examples:
        - A table is written as the vertices, and read back as it was:
            ```python
            >>> import tempfile
            >>> points = np.array([(1.0, 7), (2.0, 9)], dtype=[("x", "<f4"), ("label", "u1")])
            >>> ply = PlyFile(PlyFile.write(Path(tempfile.mkdtemp()) / "two.ply", points))
            >>> ply.elements["vertex"].properties
            (('x', 'float'), ('label', 'uchar'))
            >>> ply.vertices()["label"].tolist()
            [7, 9]

            ```
    """

    #: The byte order of the binary encodings.
    _ORDERS: ClassVar[Mapping[str, str]] = {"binary_little_endian": "<", "binary_big_endian": ">"}

    def __init__(self, path: str | os.PathLike[str]) -> None:
        """Read the header.

        Args:
            path: the file.

        Raises:
            FileNotFoundError: when there is no such file.
            UnsupportedFormatError: when it does not start with the `ply` line, or its header has no `format` line or no
                end.
        """
        self.path = Path(path)
        with open(self.path, "rb") as handle:
            lines = self._header_lines(handle)
            self._body = handle.tell()
        self.comments = tuple(line.partition(" ")[2] for line in lines if line.startswith("comment "))
        self.encoding, self.elements = self._parse(lines)

    @staticmethod
    def _header_lines(handle: BinaryIO) -> list[str]:
        """Read up to the end of the header and return its lines.

        Args:
            handle: the open file, at its start.

        Returns:
            The lines between the first and the last.

        Raises:
            UnsupportedFormatError: when it does not start with `ply`, or the header has no end.
        """
        if handle.read(3) != b"ply":
            raise UnsupportedFormatError("not a PLY file: it does not start with the 'ply' magic line")
        lines: list[str] = []
        for raw in handle:
            line = raw.decode("utf-8", errors="replace").strip()
            if line == "end_header":
                return lines
            lines.append(line)
        raise UnsupportedFormatError("not a valid PLY file: no 'end_header' line")

    @staticmethod
    def _parse(lines: list[str]) -> tuple[str, dict[str, PlyElement]]:
        """Return the encoding and the elements the header lines declare.

        Args:
            lines: the lines of the header.

        Returns:
            The encoding, and the elements by name.

        Raises:
            UnsupportedFormatError: when no line says how the numbers are written.
        """
        encoding, current = "", ""
        counts: dict[str, int] = {}
        properties: dict[str, list[tuple[str, str]]] = {}
        for line in lines:
            match line.split():
                case ["format", value, *_]:
                    encoding = value
                case ["element", current, count, *_]:
                    counts[current], properties[current] = int(count), []
                case ["property", kind, *_, name] if current:
                    properties[current].append((name, kind))
        if not encoding:
            raise UnsupportedFormatError("not a valid PLY file: the header has no 'format' line")
        return encoding, {name: PlyElement(counts[name], tuple(properties[name])) for name in counts}

    def vertices(self) -> np.ndarray:
        """Read the vertices.

        Returns:
            A structured array with a field per property, in the file's own number types.

        Raises:
            UnsupportedFormatError: when the file lists no vertices, a property up to the last of a vertex is not a
                plain number, or the file ends before the last vertex.
        """
        name = self.path.name
        if "vertex" not in self.elements:
            raise UnsupportedFormatError(f"{name!r} has no 'vertex' element, so there are no points in it")
        if self.encoding == "ascii":
            return self._read_text()
        offset = self._body
        for element, listed in self.elements.items():
            record = self._record(element)
            if element == "vertex":
                break
            offset += listed.count * record.itemsize
        points = np.fromfile(self.path, record, listed.count, offset=offset)
        if len(points) < listed.count:
            raise UnsupportedFormatError(f"{name!r} ends after {len(points)} of its {listed.count} vertices")
        return points

    def _read_text(self) -> np.ndarray:
        """Read vertices that are written as text, one to a line, after a line for everything listed before them.

        Returns:
            A structured array with a field per property.

        Raises:
            UnsupportedFormatError: when there are fewer lines than vertices.
        """
        record, vertex = self._record("vertex"), self.elements["vertex"]
        before = itertools.takewhile(lambda element: element != "vertex", self.elements)
        with open(self.path, "rb") as handle:
            handle.seek(self._body)
            rows = itertools.islice(handle, sum(self.elements[element].count for element in before), None)
            lines = list(itertools.islice(rows, vertex.count))
        if len(lines) < vertex.count:
            raise UnsupportedFormatError(f"{self.path.name!r} ends after {len(lines)} of its {vertex.count} vertices")
        return np.loadtxt(lines, dtype=record, ndmin=1) if lines else np.empty(0, record)

    def _record(self, element: str) -> np.dtype:
        """Return the dtype of an element's records, or say which property is in the way.

        Args:
            element: the name of the element.

        Returns:
            The dtype of one record.

        Raises:
            UnsupportedFormatError: when a property is not a plain number.
        """
        try:
            return self.elements[element].dtype(self._ORDERS.get(self.encoding, "<"))
        except KeyError as exc:
            raise UnsupportedFormatError(
                f"{self.path.name!r} declares an unsupported {element} property type {exc.args[0]!r}"
            ) from None

    @staticmethod
    def write(path: str | os.PathLike[str], points: np.ndarray, comments: Iterable[str] = ()) -> Path:
        """Write a file with nothing but vertices, binary and little-endian.

        Args:
            path: the file to write, replaced when it exists.
            points: a structured array of numbers, one field per property.
            comments: lines to put in the header.

        Returns:
            The path written.
        """
        names: dict[str, str] = {}
        for name, code in _TYPES.items():
            names.setdefault(code, name)
        dtype = np.dtype([(field, points.dtype[field].newbyteorder("<")) for field in points.dtype.names or ()])
        header = ["ply", "format binary_little_endian 1.0", *(f"comment {text}" for text in comments)]
        header += [f"element vertex {len(points)}"]
        header += [f"property {names[dtype[field].str[1:]]} {field}" for field in dtype.names or ()]
        header += ["end_header", ""]
        with Unfinished(path) as part, open(part, "wb") as handle:
            handle.write("\n".join(header).encode("utf-8"))
            handle.write(points.astype(dtype).tobytes())
        return Path(path)


class PlyReader(WholeReader):
    """Reads the points of a `.ply` file, one dimension per property.

    The names are understood as :meth:`~pointclouds.records.PointRecords.from_columns` does. The two spellings in common
    use for what this package calls otherwise are known as well: `nx`, `ny`, `nz` for a normal, and the `scalar_` that
    CloudCompare puts before its fields. Values are taken as they are: a colour of 0 to 255 stays one.

    A mesh is refused, since its vertices are the corners of its faces and not points that were measured.
    """

    _NAMES: ClassVar[Mapping[str, str]] = {"nx": "normal_x", "ny": "normal_y", "nz": "normal_z"}

    def _decode(self) -> PointRecords:
        """Read the vertices.

        Returns:
            The points.

        Raises:
            UnsupportedFormatError: when the file lists faces.
        """
        ply = PlyFile(self.source)
        if "face" in ply.elements and ply.elements["face"].count:
            raise UnsupportedFormatError(f"{ply.path.name!r} is a mesh .ply: it lists faces, and not only points")
        points = ply.vertices()
        names = [self._NAMES.get(name, name.removeprefix("scalar_")) for name in points.dtype.names or ()]
        columns = zip(names, (points[name] for name in points.dtype.names or ()), strict=True)
        return PointRecords.from_columns(columns, crs=crs_from_text(ply.comments))


class PlyWriter(Writer):
    """Writes points to a binary `.ply` file, one property per column, in full precision.

    PLY has no 64-bit whole numbers. A column of them is written in 32 bits when its values fit, and refused otherwise.
    A space in a name becomes an underscore, since it separates the words of the header.
    The CRS is written as a comment, which :class:`PlyReader` reads and other programs skip.

    Examples:
        - An attribute of its own, and the CRS:
            ```python
            >>> import tempfile
            >>> records = PointRecords([1.5], [2.0], [3.0], {"speed": np.array([7.25])}, crs="EPSG:28992")
            >>> back = PlyReader(PlyWriter().write(records, Path(tempfile.mkdtemp()) / "one.ply")).read()
            >>> back.column("speed").tolist(), back.crs.to_epsg()
            ([7.25], 28992)

            ```
    """

    def write(self, records: PointRecords, path: str | Path, encoding: Encoding | None = None, **options: Any) -> Path:
        """Write points to a file, replacing it by a whole one or not at all.

        Args:
            records: the points, with their CRS.
            path: the file to write.
            encoding: not used.
            **options: none are known.

        Returns:
            The path written.

        Raises:
            ValueError: when a column has values PLY has no number type for, or two would get the same name.
            TypeError: when an option is given.
        """
        self._refuse(options)
        kinds = set(_TYPES.values())
        given = records.to_columns()
        stored = [storable(label, values, kinds) for label, values in given.items()]
        columns = dict(zip(single_words(given), stored, strict=True))
        points = np.empty(len(records), dtype=[(label, values.dtype) for label, values in columns.items()])
        for label, values in columns.items():
            points[label] = values
        return PlyFile.write(path, points, () if records.crs is None else [f"crs {crs_to_text(records.crs)}"])


#: Plain points in a `.ply` file, as the registry knows them.
FORMAT = Format("ply", frozenset({".ply"}), PlyReader, PlyWriter)
