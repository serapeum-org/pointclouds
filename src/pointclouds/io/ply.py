"""The PLY container: what the text at the top of a file declares, and the vertices behind it.

PLY says which properties a vertex has and leaves their meaning open, so several kinds of point set are kept in it. This
module knows the container only. :mod:`pointclouds.io.splat` reads one of the kinds, a Gaussian splat set.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, ClassVar

import numpy as np

from pointclouds.errors import UnsupportedFormatError

__all__ = ["PlyElement", "PlyFile"]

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
        self.encoding, self.elements = self._parse(lines)

    @staticmethod
    def _header_lines(handle: BinaryIO) -> list[list[str]]:
        """Read up to the end of the header and return the words of each line."""
        if handle.read(3) != b"ply":
            raise UnsupportedFormatError("not a PLY file: it does not start with the 'ply' magic line")
        lines: list[list[str]] = []
        for line in handle:
            words = line.decode("ascii", errors="replace").split()
            if words[:1] == ["end_header"]:
                return lines
            lines.append(words)
        raise UnsupportedFormatError("not a valid PLY file: no 'end_header' line")

    @staticmethod
    def _parse(lines: list[list[str]]) -> tuple[str, dict[str, PlyElement]]:
        """Return the encoding and the elements the header lines declare."""
        encoding, current = "", ""
        counts: dict[str, int] = {}
        properties: dict[str, list[tuple[str, str]]] = {}
        for words in lines:
            match words:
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
            UnsupportedFormatError: when the file lists no vertices, the numbers are written as text, a property up to
                the last of a vertex is not a plain number, or the file ends before the last vertex.
        """
        name = self.path.name
        if "vertex" not in self.elements:
            raise UnsupportedFormatError(f"{name!r} has no 'vertex' element, so there are no points in it")
        if self.encoding not in self._ORDERS:
            raise UnsupportedFormatError(f"{name!r} is an ASCII PLY; only binary ones are read")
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

    def _record(self, element: str) -> np.dtype:
        """Return the dtype of an element's records, or say which property is in the way."""
        try:
            return self.elements[element].dtype(self._ORDERS[self.encoding])
        except KeyError as exc:
            raise UnsupportedFormatError(
                f"{self.path.name!r} declares an unsupported {element} property type {exc.args[0]!r}"
            ) from None

    @staticmethod
    def write(path: str | os.PathLike[str], points: np.ndarray) -> Path:
        """Write a file with nothing but vertices, binary and little-endian.

        Args:
            path: the file to write, replaced when it exists.
            points: a structured array of numbers, one field per property.

        Returns:
            The path written.
        """
        names: dict[str, str] = {}
        for name, code in _TYPES.items():
            names.setdefault(code, name)
        dtype = np.dtype([(field, points.dtype[field].newbyteorder("<")) for field in points.dtype.names or ()])
        header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}"]
        header += [f"property {names[dtype[field].str[1:]]} {field}" for field in dtype.names or ()]
        header += ["end_header", ""]
        with open(path, "wb") as handle:
            handle.write("\n".join(header).encode("ascii"))
            handle.write(points.astype(dtype).tobytes())
        return Path(path)
