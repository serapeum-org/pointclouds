"""PCD files, the format of the Point Cloud Library (PCL)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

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

__all__ = ["FORMAT", "PcdReader", "PcdWriter"]


class PcdReader(WholeReader):
    """Reads a `.pcd` file, text or binary.

    A field with several values per point becomes one dimension. The `rgb` field, in which PCL packs a colour into the
    bits of one number, becomes `red`, `green` and `blue` of 0 to 255. A point the sensor saw nothing at is in the file
    with `NaN` coordinates, and is kept. The viewpoint is not applied.

    Files compressed by PCL are refused; `pcl_convert_pcd_ascii_binary in.pcd out.pcd 1` unpacks them.
    """

    def _decode(self) -> PointRecords:
        """Read the header and the points behind it.

        Returns:
            The points.

        Raises:
            UnsupportedFormatError: when the header is not whole, the data is compressed, or the file ends early.
        """
        path = Path(self.source)
        with open(path, "rb") as handle:
            header, comments = self._header(handle, path.name)
            record = self._record(header, path.name)
            size = header.get("POINTS") or [*header.get("WIDTH", "0"), *header.get("HEIGHT", "1")]
            count = math.prod(map(int, size))
            encoding = header["DATA"][0].lower()
            if encoding == "binary":
                data = handle.read(count * record.itemsize)
                points = np.frombuffer(data, record, len(data) // record.itemsize)
            elif encoding == "ascii":
                points = self._from_text(handle.read().split(), record)
            else:
                raise UnsupportedFormatError(f"{path.name!r} holds {encoding} data; only ascii and binary are read")
        if len(points) < count:
            raise UnsupportedFormatError(f"{path.name!r} ends after {len(points)} of its {count} points")
        columns = {name: points[name] for name in record.names or () if not name.startswith(" ")}
        for packed in {"rgb", "rgba"} & columns.keys():
            bits = np.ascontiguousarray(columns.pop(packed)).view("<u4")
            columns.update({"red": bits >> 16 & 255, "green": bits >> 8 & 255, "blue": bits & 255})
        array = np.empty(
            len(points), dtype=[(name, values.dtype, values.shape[1:]) for name, values in columns.items()]
        )
        for name, values in columns.items():
            array[name] = values
        return PointRecords.from_structured(array, crs=crs_from_text(comments))

    @staticmethod
    def _header(handle: Any, name: str) -> tuple[dict[str, list[str]], list[str]]:
        """Read up to the `DATA` line; return the values of each entry, and the comments.

        Args:
            handle: the open file, at its start.
            name: its name, for a message.

        Returns:
            The values of each entry by its name, and the comments without their mark.

        Raises:
            UnsupportedFormatError: when an entry that is needed is missing.
        """
        header: dict[str, list[str]] = {}
        comments = []
        for raw in handle:
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("#"):
                comments.append(line[1:])
            elif line:
                entry, *values = line.split()
                header[entry.upper()] = values
                if entry.upper() == "DATA":
                    break
        if missing := [entry for entry in ("FIELDS", "SIZE", "TYPE", "DATA") if not header.get(entry)]:
            raise UnsupportedFormatError(f"{name!r} is not a valid PCD file: its header has no {missing}")
        return header, comments

    @staticmethod
    def _record(header: Mapping[str, list[str]], name: str) -> np.dtype:
        """Return the dtype of a point. A field called `_` is padding, and gets a name no other can have.

        Args:
            header: the entries of the header.
            name: the name of the file, for a message.

        Returns:
            A structured dtype with a field per dimension.

        Raises:
            UnsupportedFormatError: when the entries do not describe the same number of fields.
        """
        fields, sizes, kinds = header["FIELDS"], header["SIZE"], header["TYPE"]
        counts = header.get("COUNT", ["1"] * len(fields))
        if not len(fields) == len(sizes) == len(kinds) == len(counts):
            raise UnsupportedFormatError(f"{name!r} is not a valid PCD file: its header does not describe every field")
        parts = []
        for number, (field, size, kind, count) in enumerate(zip(fields, sizes, kinds, counts, strict=True)):
            code = f"<{kind.lower()}{size}"
            parts.append((f" {number}" if field == "_" else field, code, () if count == "1" else (int(count),)))
        return np.dtype(parts)

    @staticmethod
    def _from_text(words: list[bytes], record: np.dtype) -> np.ndarray:
        """Return the points written as text: the values of every field in turn."""
        width = sum(math.prod(record[name].shape) for name in record.names or ())
        points = np.empty(len(words) // width, record)
        start = 0
        for name in record.names or ():
            kind, shape = record[name].base, record[name].shape
            values = [words[start + number :: width][: len(points)] for number in range(math.prod(shape))]
            column = np.array(values, dtype="S").astype(np.float64 if kind.kind == "f" else np.int64)
            points[name] = column.T.reshape(len(points), *shape)
            start += math.prod(shape)
        return points


class PcdWriter(Writer):
    """Writes a binary `.pcd` file, a field per dimension, in full precision.

    PCL's own point types have coordinates of 32 bits, which hold no projected coordinate to the centimetre, so they are
    written in 64. The CRS is written as a comment. A space in a name becomes an underscore, since it separates the
    words of the header.

    Examples:
        - A vector stays one field:
            ```python
            >>> import tempfile
            >>> records = PointRecords([1.5], [2.0], [3.0], {"normal": [[0.0, 0.0, 1.0]]}, crs="EPSG:28992")
            >>> path = PcdWriter().write(records, Path(tempfile.mkdtemp()) / "one.pcd")
            >>> path.read_bytes().splitlines()[3:7]
            [b'FIELDS x y z normal', b'SIZE 8 8 8 8', b'TYPE F F F F', b'COUNT 1 1 1 3']
            >>> PcdReader(path).read().column("normal").tolist()
            [[0.0, 0.0, 1.0]]

            ```
    """

    #: The number types of PCD.
    _KINDS: ClassVar[tuple[str, ...]] = ("i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8")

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
            ValueError: when two columns would get the same name.
            TypeError: when an option is given.
        """
        self._refuse(options)
        stored = [storable(name, records.column(name), self._KINDS) for name in records.names]
        columns = dict(zip(single_words(records.names), stored, strict=True))
        record = np.dtype([(n, v.dtype.newbyteorder("<"), v.shape[1:]) for n, v in columns.items()])
        points = np.empty(len(records), record)
        for name, values in columns.items():
            points[name] = values
        header: dict[str, list[Any]] = {
            "VERSION": ["0.7"],
            "FIELDS": list(columns),
            "SIZE": [values.dtype.itemsize for values in columns.values()],
            "TYPE": [values.dtype.kind.upper() for values in columns.values()],
            "COUNT": [math.prod(values.shape[1:]) for values in columns.values()],
            "WIDTH": [len(records)],
            "HEIGHT": [1],
            "VIEWPOINT": [0, 0, 0, 1, 0, 0, 0],
            "POINTS": [len(records)],
            "DATA": ["binary"],
        }
        lines = ["# .PCD v0.7 - Point Cloud Data file format"]
        lines += [] if records.crs is None else [f"# crs {crs_to_text(records.crs)}"]
        lines += [" ".join(map(str, (entry, *values))) for entry, values in header.items()]
        with Unfinished(path) as part, open(part, "wb") as handle:
            handle.write("\n".join([*lines, ""]).encode("utf-8"))
            handle.write(points.tobytes())
        return Path(path)


#: PCD, as the registry knows it.
FORMAT = Format("pcd", frozenset({".pcd"}), PcdReader, PcdWriter)
