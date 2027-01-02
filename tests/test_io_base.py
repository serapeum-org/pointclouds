"""The interfaces every file format fills in, tried on a format that lives in memory."""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
import pytest

from pointclouds import PointCloud
from pointclouds.errors import MissingExtraError, UnknownDimensionError, UnsupportedFormatError
from pointclouds.geometry import BBox
from pointclouds.io import FORMATS, base, copc
from pointclouds.io.base import (
    ChunkedReader,
    ChunkedWriter,
    Encoding,
    Format,
    FormatRegistry,
    Header,
    Reader,
    Sink,
    Unfinished,
    Window,
    WindowedReader,
    Writer,
)
from pointclouds.io.copc import CopcReader, CopcWriter
from pointclouds.io.ept import EptReader
from pointclouds.io.las import LasReader, LasWriter
from pointclouds.io.splat import SplatReader
from pointclouds.records import PointRecords

#: The "files" of the fake format, by name.
DISK: dict[str, PointRecords] = {}


@dataclass(frozen=True)
class MemoryHeader:
    """What the fake format says about a cloud without giving its points."""

    count: int
    bounds: tuple[float, float, float, float]
    crs: object
    dimensions: tuple[str, ...]
    attributes: tuple[str, ...] = ()
    version: str = "1"


class MemoryReader(ChunkedReader, WindowedReader):
    """Reads whole, in chunks and in windows, and counts how often it is asked to fetch."""

    fetched = 0

    def _read_header(self):
        records = DISK[self.source]
        return MemoryHeader(len(records), tuple(records.bounds), records.crs, records.names)

    def iter_chunks(self, size, dimensions=None):
        return DISK[self.source].chunks(size)

    def _check_level(self, level):
        if isinstance(level, range):
            raise ValueError("the memory format takes one level")

    def _fetch(self, window):
        type(self).fetched += 1
        records = DISK[self.source]
        return records if window.dimensions is None else records.select(window.dimensions)


class WholeReader(Reader):
    """Reads whole, and that is all."""

    def read(self, dimensions=None):
        return DISK[self.source]


class MemorySink(Sink):
    """Collects tables until it is closed."""

    def __init__(self, path):
        self.path, self.parts = path, []

    def write(self, records):
        self.parts.append(records)

    def close(self):
        DISK[self.path] = PointRecords.concatenate(self.parts)
        return self.path

    def abandon(self):
        self.parts.clear()


class MemoryWriter(ChunkedWriter):
    """Writes whole through a sink, as a chunked writer can."""

    def open(self, path, template, encoding=None, **options):
        return MemorySink(path)


MEMORY = Format("memory", frozenset({".mem"}), MemoryReader, MemoryWriter)
WHOLE = Format("whole", frozenset({".mem", ".whole"}), WholeReader)
SNIFFED = Format("sniffed", frozenset(), WholeReader, claims=lambda source: str(source).startswith("mem:"))


@pytest.fixture
def table() -> PointRecords:
    """Ten points on a line with a class each, stored in the fake format under two names."""
    records = PointRecords(np.arange(10.0), np.zeros(10), np.zeros(10), {"classification": np.arange(10)}, crs=28992)
    DISK.update({"ten.mem": records, "mem:ten": records, "ten.whole": records})
    MemoryReader.fetched = 0
    return records


@pytest.fixture
def formats() -> FormatRegistry:
    """A registry with the fake formats and no others."""
    return FormatRegistry([WHOLE, MEMORY, SNIFFED], plugins=None)


class TestWindow:
    """What part of a source to read, checked before the source is touched."""

    def test_the_parts_are_normalised(self):
        """The box becomes a `BBox`, the names canonical and listed once."""
        window = Window((0, 0, 1, 2), resolution=3, dimensions=("Z", "Intensity", "z"))

        assert window.bbox == BBox(0, 0, 1, 2)
        assert window.dimensions == ("z", "intensity")
        assert window == Window(BBox(0, 0, 1, 2), 3.0, None, ["z", "intensity"])

    @pytest.mark.parametrize(
        ("options", "error", "message"),
        [
            ({"bbox": (0, 0, 1)}, ValueError, "bbox must be"),
            ({"bbox": (1, 0, 0, 1)}, ValueError, "bbox is inverted"),
            ({"bbox": (0, 0, float("inf"), 1)}, ValueError, "finite"),
            ({"resolution": 0}, ValueError, "resolution must be a positive, finite number"),
            ({"resolution": float("nan")}, ValueError, "resolution must be"),
            ({"resolution": 1.0, "level": 2}, ValueError, "not both"),
            ({"level": -1}, ValueError, "level must be a non-negative"),
            ({"level": True}, ValueError, "level must be a non-negative"),
            ({"level": 1.5}, ValueError, "level must be a non-negative"),
            ({"level": range(-1, 2)}, ValueError, "level range must start at"),
            ({"level": range(2, 2)}, ValueError, "level range is empty"),
            ({"dimensions": ("elevation",)}, UnknownDimensionError, "elevation"),
        ],
        ids=str,
    )
    def test_a_malformed_window_is_refused(self, options, error, message):
        """When it is built, so nothing is opened for it."""
        with pytest.raises(error, match=message):
            Window(**options)


class TestWindowedReader:
    """The skeleton every windowed format shares."""

    def test_a_window_is_fetched_once_and_clipped_to_the_box(self, table):
        """A format may fetch too much, as an octree does; the edge of the box counts as inside."""
        found = MemoryReader("ten.mem").window(Window((2, -1, 4, 1)))

        assert found.x.tolist() == [2.0, 3.0, 4.0]
        assert found.crs == table.crs
        assert MemoryReader.fetched == 1

    def test_the_level_is_checked_before_anything_is_fetched(self, table):
        """Each format has its own idea of a level."""
        reader, window = MemoryReader("ten.mem"), Window(level=range(0, 2))

        with pytest.raises(ValueError, match="takes one level"):
            reader.window(window)
        assert MemoryReader.fetched == 0

    def test_a_whole_read_is_a_window_without_limits(self, table):
        """A windowed format need not write it a second time."""
        everything, some = MemoryReader("ten.mem").read(), MemoryReader("ten.mem").read(("classification",))

        assert len(everything) == len(some) == 10
        assert some.names == ("x", "y", "z", "classification")


def test_the_first_level_is_a_level():
    """It is the root, and the coarsest view there is."""
    assert Window(level=0).level == 0
    assert Window(level=range(0, 1)).level == range(0, 1)


class TestReader:
    """The header, and what a format without one says."""

    def test_the_header_is_read_once(self, table, monkeypatch):
        """Asking for the count and then the bounds costs one look at the file."""
        calls, read = [], MemoryReader._read_header
        monkeypatch.setattr(MemoryReader, "_read_header", lambda reader: calls.append(1) or read(reader))
        reader = MemoryReader("ten.mem")

        assert (reader.header.count, reader.header.bounds) == (10, (0.0, 0.0, 9.0, 0.0))
        assert isinstance(reader.header, Header)
        assert calls == [1]

    def test_a_format_may_have_none(self):
        """Such a cloud cannot be described without reading it."""
        assert WholeReader("ten.whole").header is None
        assert WholeReader("ten.whole").encoding is None

    def test_it_says_what_it_reads(self):
        """In an error message or an interactive session."""
        assert repr(MemoryReader("ten.mem")) == "MemoryReader('ten.mem')"


class TestChunkedWriter:
    """Writing whole and writing in parts are one thing."""

    def test_a_whole_write_goes_through_the_sink(self, table):
        """The format writes the sink; the rest follows."""
        assert MemoryWriter().write(table, "copy.mem") == "copy.mem"
        assert DISK["copy.mem"].x.tolist() == table.x.tolist()

    def test_a_sink_closes_itself(self, table):
        """Leaving the block finishes the file."""
        with MemoryWriter().open("parts.mem", table) as sink:
            for chunk in table.chunks(3):
                sink.write(chunk)

        assert DISK["parts.mem"].x.tolist() == table.x.tolist()

    def test_a_sink_that_failed_is_not_finished(self, table):
        """An error in the block leaves no file that looks complete."""
        sink = MemoryWriter().open("half.mem", table)
        sink.write(table)
        with pytest.raises(RuntimeError, match="half way"), sink:
            raise RuntimeError("half way")

        assert "half.mem" not in DISK


class TestFormatRegistry:
    """Finding who can read or write something."""

    def test_by_suffix_whatever_its_case(self, formats, table):
        """The first format that claims it reads it."""
        assert isinstance(formats.reader_for("ten.whole"), WholeReader)
        assert isinstance(formats.reader_for("TEN.WHOLE"), WholeReader)

    def test_by_what_is_in_it(self, formats, table):
        """A source without a suffix, such as a directory, is recognised by its format."""
        assert formats.reader_for("mem:ten").read().x.size == 10

    def test_by_what_is_needed(self, formats, table):
        """Two formats share a suffix, as LAS and COPC do: the first can only read whole."""
        assert isinstance(formats.reader_for("ten.mem"), WholeReader)
        assert isinstance(formats.reader_for("ten.mem", WindowedReader), MemoryReader)
        assert isinstance(formats.reader_for("ten.mem", ChunkedReader), MemoryReader)

    def test_a_format_that_cannot_do_it_is_told_from_one_that_is_unknown(self, formats):
        """The message says what the format cannot do and which ones can."""
        with pytest.raises(UnsupportedFormatError, match="'ten.whole' has the format 'whole', .*windows.*: memory"):
            formats.reader_for("ten.whole", WindowedReader)
        with pytest.raises(UnsupportedFormatError, match=r"'ten.xyz'.*\['.mem', '.whole'\]"):
            formats.reader_for("ten.xyz")

    def test_a_writer_by_suffix(self, formats):
        """A format that only reads is passed over."""
        assert isinstance(formats.writer_for("out.mem"), MemoryWriter)
        with pytest.raises(UnsupportedFormatError, match=r"cannot write 'out.whole'.*\['.mem'\]"):
            formats.writer_for("out.whole")

    def test_the_format_a_name_says_most_about_writes_it(self):
        """`.copc.laz` ends in `.laz` too, which is LAZ however many formats read it."""
        assert type(FORMATS.writer_for("tile.copc.laz")) is CopcWriter
        assert type(FORMATS.writer_for("tile.laz")) is type(FORMATS.writer_for("a.b.LAZ")) is LasWriter

    def test_a_name_belongs_to_one_format(self, formats):
        """Registering another under it is a mistake; the same one again is not."""
        formats.register(MEMORY)
        other = Format("memory", frozenset({".other"}), WholeReader)
        with pytest.raises(ValueError, match="'memory' is already"):
            formats.register(other)

    def test_the_names_are_listed(self, formats):
        """In the order they were registered, which is the order they are asked in."""
        assert [fmt.name for fmt in formats] == ["whole", "memory", "sniffed"]


class TestPlugins:
    """A format another package brings, advertised as an entry point."""

    @pytest.fixture
    def asked(self, monkeypatch) -> list[str]:
        """Advertise the in-memory format, and keep track of how often the installed packages are gone through."""
        groups = []

        class Advertised:
            """What `importlib.metadata` gives for an entry point."""

            @staticmethod
            def load():
                return MEMORY

        def entry_points(*, group):
            groups.append(group)
            return [Advertised] if group == "pointclouds.formats" else []

        monkeypatch.setattr(base, "entry_points", entry_points)
        return groups

    def test_it_is_found_when_no_other_format_will_do(self, asked, table):
        """Neither side needs to be imported or named by the caller."""
        formats = FormatRegistry([WHOLE])

        assert isinstance(formats.reader_for("ten.whole"), WholeReader)
        assert asked == [], "a format that is there already is enough"
        assert isinstance(formats.reader_for("ten.mem", WindowedReader), MemoryReader)
        assert isinstance(formats.writer_for("out.mem"), MemoryWriter)
        assert asked == ["pointclouds.formats"], "the packages are gone through once"

    def test_a_source_nobody_reads_is_still_refused(self, asked):
        """The message lists the plugin's suffix as well."""
        formats = FormatRegistry([WHOLE])

        for _ in range(2):
            with pytest.raises(UnsupportedFormatError, match=r"'ten.xyz'; expected one of \['.mem', '.whole'\]"):
                formats.reader_for("ten.xyz")
        assert asked == ["pointclouds.formats"]


@dataclass(frozen=True)
class Compressed(Encoding):
    """An encoding that says nothing about merging or moving, as a new format's would to begin with."""

    level: int


class TestEncoding:
    """What a cloud may still say about its file when its points are not those of the file any more."""

    def test_unless_told_otherwise_nothing_is_left(self):
        """Which is safe: the writer then chooses. Two files stored alike are the exception."""
        assert Compressed(3).after_moving() is None
        assert Compressed(3).merged_with(Compressed(5)) is None
        assert Compressed(3).merged_with(Compressed(3)) == Compressed(3)

    @pytest.mark.parametrize(
        ("levels", "expected"), [((), None), ((None, None), None), ((3, 3, 3), 3), ((3, None), None), ((3, 5, 3), None)]
    )
    def test_any_number_is_merged(self, levels, expected):
        """A cloud without one, such as one built from arrays, counts as different from any that has one."""
        common = Encoding.common(None if level is None else Compressed(level) for level in levels)

        assert common == (None if expected is None else Compressed(expected))


@pytest.mark.parametrize("interface", [Reader, ChunkedReader, WindowedReader, Writer, ChunkedWriter, Sink])
def test_an_interface_cannot_be_used_by_itself(interface):
    """Only a format can."""
    source = ["somewhere"] if issubclass(interface, Reader) else []
    with pytest.raises(TypeError, match="abstract"):
        interface(*source)


class TestOpen:
    """`FORMATS.open` gives a reader for a source of which nothing is known."""

    @pytest.mark.parametrize(
        ("sample", "reader", "can"),
        [
            ("sample_las", LasReader, ChunkedReader),
            ("sample_laz", LasReader, ChunkedReader),
            ("sample_copc", CopcReader, WindowedReader),
            ("sample_ept", EptReader, WindowedReader),
        ],
    )
    def test_the_reader_that_can_do_the_most(self, sample, reader, can, request):
        """A LAZ file with an octree is read in windows, one without in chunks; the suffix is the same."""
        opened = FORMATS.open(request.getfixturevalue(sample))

        assert type(opened) is reader
        assert isinstance(opened, can)
        assert opened.header.crs.to_epsg() == 28992

    def test_one_that_can_only_be_read_whole(self, tmp_path):
        """A splat file, which has no header either."""
        opened = FORMATS.open(tmp_path / "scene.splat")

        assert type(opened) is SplatReader
        assert opened.header is None

    def test_an_open_file(self, sample_copc):
        """The caller keeps it."""
        with open(sample_copc, "rb") as handle:
            assert FORMATS.open(handle).header.count == 1600
            assert not handle.closed

    def test_an_open_file_without_an_octree(self, sample_laz):
        """Reading it by its path helps. `read_file`, which is what was called, would not."""
        with open(sample_laz, "rb") as handle, pytest.raises(UnsupportedFormatError, match="give its path to read it"):
            PointCloud.read_file(handle)
        with pytest.raises(UnsupportedFormatError, match="read it whole with PointCloud.read_file"):
            PointCloud.read_window(sample_laz)

    def test_what_cannot_be_opened_is_refused(self, tmp_path):
        """A file that is not there, a format nobody reads, and what is no source at all."""
        with pytest.raises(FileNotFoundError, match="nope.laz"):
            FORMATS.open(tmp_path / "nope.laz")
        with pytest.raises(UnsupportedFormatError, match="no format reads 'survey.e57'"):
            FORMATS.open("survey.e57")
        with pytest.raises(TypeError, match="must be a path or a file object"):
            FORMATS.open(5)


class TestUnfinished:
    """A file takes its place when it is whole."""

    def test_it_replaces_what_was_there(self, tmp_path):
        """At the end, and not before."""
        path = tmp_path / "notes.txt"
        path.write_text("old")

        with Unfinished(path) as part:
            part.write_text("new")
            assert path.read_text() == "old"

        assert [file.name for file in tmp_path.iterdir()] == ["notes.txt"]
        assert path.read_text() == "new"

    def test_a_place_that_cannot_be_taken(self, tmp_path):
        """A directory of that name here; on Windows also a file somebody has open. No copy stays beside it."""
        (tmp_path / "taken").mkdir()

        with pytest.raises(OSError), Unfinished(tmp_path / "taken") as part:
            part.write_text("new")

        assert [file.name for file in tmp_path.iterdir()] == ["taken"]

    def test_a_failure_leaves_it(self, tmp_path):
        """And nothing beside it."""
        path = tmp_path / "notes.txt"
        path.write_text("old")

        with pytest.raises(UnicodeEncodeError), Unfinished(path) as part:
            part.write_text("new \u00e9", encoding="ascii")

        assert [file.name for file in tmp_path.iterdir()] == ["notes.txt"]
        assert path.read_text() == "old"


class TestOnAServer:
    """A URL is a source like any other, for the formats that are read in parts."""

    def test_a_signed_address_is_known_by_its_path(self):
        """And its signature is not part of a message."""
        reader = FORMATS.reader_for("https://host/a.COPC.LAZ?sv=1&sig=secret")

        assert type(reader) is CopcReader
        with pytest.raises(UnsupportedFormatError, match=r"^no format reads 'a.e57'; expected") as refused:
            FORMATS.reader_for("https://host/a.e57?sig=secret")
        assert "secret" not in str(refused.value)

    def test_a_format_read_from_this_machine_only_says_so(self):
        """And which ones are read from a server."""
        with pytest.raises(UnsupportedFormatError, match="'a.las' is on a server, .* copc, ept; download it first"):
            FORMATS.open("https://host/a.las")

    def test_without_the_extra_it_is_named(self, monkeypatch):
        """The same for every format."""
        monkeypatch.setitem(sys.modules, "fsspec", None)

        with pytest.raises(MissingExtraError, match=r"pointclouds\[cloud\]"):
            PointCloud.read_file("https://host/a.copc.laz")

    @pytest.fixture
    def server(self, sample_copc, sample_laz, sample_ept):
        """The samples on `fsspec`'s in-memory filesystem, which is reached by URL like any other."""
        fsspec = pytest.importorskip("fsspec")
        memory = fsspec.filesystem("memory")
        memory.pipe({"/tiles/a.copc.laz": sample_copc.read_bytes(), "/tiles/plain.laz": sample_laz.read_bytes()})
        for path in sample_ept.rglob("*.*"):
            memory.pipe(f"/set/{path.relative_to(sample_ept).as_posix()}", path.read_bytes())
        yield "memory:/"
        memory.store.clear()

    @pytest.mark.cloud
    @pytest.mark.parametrize("name", ["tiles/a.copc.laz", "set", "set/ept.json"])
    def test_it_is_read_like_a_local_one(self, server, name, sample_copc):
        """Header first, a window, and whole."""
        address, box = f"{server}/{name}", (155000, 463000, 155020, 463020)

        cloud, window = PointCloud.read_file(address), PointCloud.read_window(address, bbox=box)

        assert (cloud.loaded, cloud.count, cloud.source) == (False, 1600, address)
        assert np.sort(window.x).tolist() == np.sort(PointCloud.read_window(sample_copc, bbox=box).x).tolist()
        assert np.sort(cloud.x).tolist() == np.sort(PointCloud.read_window(sample_copc).x).tolist()
        assert isinstance(FORMATS.open(address), WindowedReader)

    @pytest.mark.cloud
    def test_a_file_without_an_octree_says_what_to_do(self, server):
        """`read_file` would not help: it is what was called."""
        with pytest.raises(UnsupportedFormatError, match="carries no COPC octree, .*; download it to read it whole"):
            PointCloud.read_file(f"{server}/tiles/plain.laz")
        assert copc.is_copc(f"{server}/tiles/a.copc.laz")
        assert not copc.is_copc(f"{server}/tiles/plain.laz")
