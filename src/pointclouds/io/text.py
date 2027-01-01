"""Points as text, one to a line: `.xyz`, `.txt` and `.csv`."""

from __future__ import annotations

import csv
import re
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from pointclouds.errors import UnsupportedFormatError
from pointclouds.io.base import Encoding, Format, Unfinished, WholeReader, Writer, single_words
from pointclouds.records import PointRecords

__all__ = ["FORMAT", "TextReader", "TextWriter"]


class TextReader(WholeReader):
    """Reads a table of numbers whose first three columns, or those named so, are x, y and z.

    The columns are separated by semicolons, commas, tabs or spaces, whichever the first line of numbers has. A heading
    names them, and has to name `x`, `y` and `z`; it may be a comment, which starts with `#` or `//`, and be separated
    otherwise than the numbers. Without one the first three are the coordinates and the others are called `column_4`,
    `column_5` and so on, since there is no telling what they are.

    Text says nothing about types or a CRS. A dimension this package knows gets the type it always has and any other
    64-bit fractions; :meth:`~pointclouds.points.PointCloud.with_crs` says which CRS the points are in.
    """

    #: What a comment starts with.
    _COMMENTS = ("#", "//")

    def _decode(self) -> PointRecords:
        """Look at the first lines, and then read the numbers.

        Returns:
            The points.

        Raises:
            UnsupportedFormatError: when a line holds something other than numbers, or fewer or more of them.
        """
        path = Path(self.source)
        with open(path, encoding="utf-8-sig", errors="replace") as handle:
            heading, columns, skipped, separator = self._start(handle)
        names = heading or ["x", "y", "z", *(f"column_{number}" for number in range(4, columns + 1))][: columns or 3]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*input contained no data")
            try:
                table = np.loadtxt(
                    path, delimiter=separator, comments=self._COMMENTS, skiprows=skipped, ndmin=2, encoding="utf-8-sig"
                )
            except ValueError as exc:
                raise UnsupportedFormatError(f"{path.name!r} is not a table of numbers: {exc}") from exc
        table = table if table.size else table.reshape(0, len(names))
        if len(names) != table.shape[1]:
            raise UnsupportedFormatError(
                f"{path.name!r} has a heading of {len(names)} names above {table.shape[1]} columns"
            )
        try:
            return PointRecords.from_columns(zip(names, table.T, strict=True))
        except ValueError as exc:
            raise UnsupportedFormatError(f"{path.name!r} has a heading that does not name its points: {exc}") from exc

    def _start(self, lines: Iterable[str]) -> tuple[list[str], int, int, str | None]:
        """Read up to the first line of numbers.

        That line says what separates the columns and how many there are. The heading is the last line before it that
        can be one.

        Args:
            lines: the lines of the file.

        Returns:
            The words of the heading (none when there is none), the number of columns (`0` when there are no numbers),
            how many lines to skip to get past a heading that is no comment, and the separator (`None` for spaces).
        """
        before, first, skipped = self._opening(lines)
        separator = self._separator(first or (before[-1][0] if before else ""))
        columns = len(self._words(first, separator))
        heading: list[str] = []
        for text, comment in before:
            heading = self._heading(text, comment, separator, columns) or heading
        return heading, columns, skipped, separator

    def _heading(self, text: str, comment: bool, separator: str | None, columns: int) -> list[str]:
        """Return the names a line before the numbers gives to the columns, or none when it is no heading.

        The line can be separated otherwise than the numbers are. What makes as many words as there are columns counts,
        first of all when x, y and z are among them. A comment has to have both. Another line that names x, y and z is a
        heading even when the number of words is wrong, so that the file is refused and not read in the wrong order.

        Args:
            text: the line, without the mark of a comment.
            comment: whether it had one.
            separator: what separates the numbers, `None` for spaces.
            columns: how many numbers a line has, `0` when there are none.

        Returns:
            The names.
        """
        readings = [self._words(text, mark) for mark in (separator, self._separator(text))]
        naming = [words for words in readings if {"x", "y", "z"} <= {*map(str.lower, words)}]
        fitting = [words for words in naming + readings if columns in (0, len(words))]
        if comment:
            return next((words for words in fitting if words in naming), [])
        return next(iter(fitting + naming), [])

    def _opening(self, lines: Iterable[str]) -> tuple[list[tuple[str, bool]], str, int]:
        """Return the lines before the first one of numbers, that line, and how many to skip to get past the others.

        Blank lines are left out, and so are the mark of a comment, and a comment behind the numbers. Whether it had a
        mark comes with each line.
        """
        before: list[tuple[str, bool]] = []
        skipped = 0
        for number, line in enumerate(lines, start=1):
            comment = line.strip().startswith(self._COMMENTS)
            text = line.strip().lstrip("#/").strip()
            if not text:
                continue
            numbers = re.split("#|//", text)[0].strip()
            if not comment and self._is_number(re.split(r"[;,\s]", numbers)[0]):
                return before, numbers, skipped
            before.append((text, comment))
            skipped = skipped if comment else number
        return before, "", skipped

    @staticmethod
    def _separator(text: str) -> str | None:
        """Return what separates the words of a line, `None` for spaces."""
        return next((mark for mark in ";,\t" if mark in text), None)

    @staticmethod
    def _words(text: str, separator: str | None) -> list[str]:
        """Return the words of a line, of which one in quotes can hold the separator."""
        if separator is None or not text:
            return text.split()
        return [word.strip() for word in next(csv.reader([text], delimiter=separator))]

    @staticmethod
    def _is_number(word: str) -> bool:
        """Whether a word is one, so that its line is no heading."""
        try:
            float(word)
        except ValueError:
            return False
        return True


class TextWriter(Writer):
    """Writes points as text: `.csv` with commas and a heading, anything else with spaces.

    A number has as many digits as it takes to read the same one again. A file with nothing but coordinates has no
    heading, unless it is `.csv`; otherwise the heading is a comment, in which a space in a name becomes an underscore.
    A CRS has no place in the file.

    Examples:
        - A file for a spreadsheet, and one for a program that wants bare coordinates:
            ```python
            >>> import tempfile
            >>> folder, records = Path(tempfile.mkdtemp()), PointRecords([155000.01], [0.1], [3.0], {"label": [7]})
            >>> TextWriter().write(records, folder / "one.csv").read_text().splitlines()
            ['x,y,z,label', '155000.01,0.1,3.0,7']
            >>> TextWriter().write(records.select(()), folder / "one.xyz").read_text().splitlines()
            ['155000.01 0.1 3.0']

            ```
    """

    #: How many points are turned into text at a time.
    _BLOCK = 100_000

    def write(self, records: PointRecords, path: str | Path, encoding: Encoding | None = None, **options: Any) -> Path:
        """Write points to a file, replacing it by a whole one or not at all.

        Args:
            records: the points.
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
        separator = "," if Path(path).suffix.lower() == ".csv" else " "
        with Unfinished(path) as part, open(part, "w", encoding="utf-8", newline="\n") as handle:
            labels = list(records.to_columns())
            if separator == ",":
                csv.writer(handle, lineterminator="\n").writerow(labels)
            elif len(labels) > 3:
                handle.write(f"# {' '.join(single_words(labels))}\n")
            for block in records.chunks(self._BLOCK):
                columns = [self._to_text(values) for values in block.to_columns().values()]
                handle.writelines(f"{separator.join(row)}\n" for row in zip(*columns, strict=True))
        return Path(path)

    @staticmethod
    def _to_text(values: np.ndarray) -> list[str]:
        """Return each number as the shortest text that gives the same one again."""
        return (values.astype(np.uint8) if values.dtype.kind == "b" else values).astype(str).tolist()


#: Points as text, as the registry knows them.
FORMAT = Format("text", frozenset({".xyz", ".txt", ".csv"}), TextReader, TextWriter)
