"""EPT (Entwine Point Tile) spatially-indexed windowed reads: a bounding box, or a coarser level of detail.

Where COPC packs an octree into a single LAZ file (:mod:`pointclouds.io.copc`), EPT spreads the same idea across
a **directory tree**: an `ept.json` manifest, a `ept-hierarchy/` of octree index pages, and a `ept-data/`
of one file per node. That shape is what a windowed read exploits - given a bounding box, only the nodes whose
octree cube overlaps it are fetched; given a target resolution, only the shallow octree depths are visited. The
alternative, reading every node and masking, defeats the point of the tiling.

`laspy` has no EPT reader, so :class:`EptReader` walks the tree itself. It is put together from three parts:

- a :class:`Store` fetches a dataset's files by name, from a directory (:class:`LocalStore`) or, behind the `[cloud]`
  extra, from an `http(s)://` / `s3://` URL through `fsspec` (:class:`RemoteStore`);
- the hierarchy says which nodes there are, page by page as the walk reaches them;
- a :class:`NodeCodec` turns the bytes of a node into points. EPT names three encodings: `laszip`, a LAZ file per node
  (:class:`LaszipCodec`); `binary`, the schema's dimensions packed little-endian (:class:`BinaryCodec`); and
  `zstandard`, which is `binary` compressed (:class:`ZstandardCodec`).

:func:`read_header` and :func:`read_window` do the same as functions that return plain arrays. Everything imports with
`numpy` / `laspy` / `pyproj` alone and never touches GDAL.
"""

from __future__ import annotations

import io
import json
import math
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar, Self

import laspy
import numpy as np
from pyproj import CRS

from pointclouds._registry import Registry
from pointclouds.errors import MissingExtraError
from pointclouds.geometry import BBox
from pointclouds.io.base import Format, Window, WindowedReader
from pointclouds.io.las import LasEncoding
from pointclouds.io.remote import Url
from pointclouds.records import PointRecords
from pointclouds.schema import STANDARD

__all__ = [
    "FORMAT",
    "BinaryCodec",
    "EptInfo",
    "EptReader",
    "LaszipCodec",
    "LocalStore",
    "NodeCodec",
    "RemoteStore",
    "Store",
    "ZstandardCodec",
    "is_ept",
    "read_header",
    "read_window",
]

#: The one standard dimension an EPT schema name is never mapped onto. EPT spells a dimension in PascalCase
#: (`ReturnNumber`, `GpsTime`) where this package uses snake_case, and
#: :meth:`pointclouds.schema.Schema.from_external` bridges the two for every standard dimension - so a dimension
#: added to the standard table is read here without a second list to keep in step. `scan_angle` is the exception:
#: EPT's angle dimension is PDAL's `ScanAngleRank`, in whole degrees, while this package's `scan_angle` is the LAS
#: 1.4 field in 0.006-degree increments, and reading one as the other would silently rescale it.
_UNMAPPED = frozenset({"scan_angle"})

#: NumPy dtype for each EPT schema `{type, size}` pair. EPT types are `signed` / `unsigned` / `float`.
_NUMPY_TYPES: dict[tuple[str, int], type] = {
    ("signed", 1): np.int8,
    ("signed", 2): np.int16,
    ("signed", 4): np.int32,
    ("signed", 8): np.int64,
    ("unsigned", 1): np.uint8,
    ("unsigned", 2): np.uint16,
    ("unsigned", 4): np.uint32,
    ("unsigned", 8): np.uint64,
    ("float", 4): np.float32,
    ("float", 8): np.float64,
}

#: The manifest filename at the root of every EPT dataset.
_MANIFEST = "ept.json"

#: A source may be a path or a URL to the manifest or its directory.
Source = str | os.PathLike[str]

#: The `schema` of a manifest: one `{name, type, size}` entry per dimension, some with a `scale` and an `offset`.
_Schema = list[dict[str, Any]]


def _standard_entries(schema: _Schema) -> dict[str, dict[str, Any]]:
    """Return the schema entry that feeds each standard dimension, by its name in this package.

    One with no home here is left out. The first entry wins when two map onto one name.
    """
    found: dict[str, dict[str, Any]] = {}
    for entry in schema:
        name = STANDARD.from_external(str(entry["name"]))
        if name is not None and name not in _UNMAPPED:
            found.setdefault(name, entry)
    return found


class Store(ABC):
    """Read-only access to the files of a dataset, by their path relative to its root.

    The local and the remote way to read a dataset differ in this and in nothing else.
    """

    @staticmethod
    def of(source: Source) -> Store:
        """Return the store for a source.

        Args:
            source: a path or URL to an `ept.json` or to the directory containing it.

        Returns:
            A store whose root is the dataset's directory.

        Raises:
            FileNotFoundError: when a local path has no `ept.json`.
            MissingExtraError: when a URL is given but the `[cloud]` extra is not installed.

        Examples:
            - The directory, or the manifest in it:
                ```python
                >>> import tempfile
                >>> root = Path(tempfile.mkdtemp())
                >>> _ = (root / "ept.json").write_text('{"points": 4}')
                >>> Store.of(root / "ept.json").exists("ept.json")
                True

                ```
        """
        if (url := Url.of(source)) is not None:
            fs, path = Url(url.address.removesuffix(_MANIFEST).rstrip("/")).locate()
            return RemoteStore(path, fs)
        given = Path(source)
        root = given.parent if given.name == _MANIFEST else given
        if not (root / _MANIFEST).is_file():
            raise FileNotFoundError(f"no EPT manifest at {root / _MANIFEST}")
        return LocalStore(root)

    @abstractmethod
    def read_bytes(self, relative: str) -> bytes:
        """Return the content of a file.

        Args:
            relative: its path relative to the dataset root, e.g. `"ept-data/0-0-0-0.laz"`.

        Returns:
            The raw bytes.

        Examples:
            - The manifest as it is stored:
                ```python
                >>> import tempfile
                >>> root = Path(tempfile.mkdtemp())
                >>> _ = (root / "ept.json").write_text('{"points": 4}')
                >>> Store.of(root).read_bytes("ept.json")
                b'{"points": 4}'

                ```
        """

    @abstractmethod
    def exists(self, relative: str) -> bool:
        """Whether there is such a file.

        Args:
            relative: its path relative to the dataset root.

        Returns:
            `True` if there is.

        Examples:
            - There is no hierarchy here:
                ```python
                >>> import tempfile
                >>> root = Path(tempfile.mkdtemp())
                >>> _ = (root / "ept.json").write_text('{"points": 4}')
                >>> Store.of(root).exists("ept-hierarchy/0-0-0-0.json")
                False

                ```
        """

    def read_json(self, relative: str) -> dict[str, Any]:
        """Return the content of a JSON file.

        Args:
            relative: its path relative to the dataset root.

        Returns:
            The parsed object.

        Examples:
            - The manifest, parsed:
                ```python
                >>> import tempfile
                >>> root = Path(tempfile.mkdtemp())
                >>> _ = (root / "ept.json").write_text('{"points": 4}')
                >>> Store.of(root).read_json("ept.json")
                {'points': 4}

                ```
        """
        return json.loads(self.read_bytes(relative).decode("utf-8"))


class LocalStore(Store):
    """A dataset in a directory."""

    def __init__(self, root: str | Path) -> None:
        """Remember where the dataset is.

        Args:
            root: its directory.
        """
        self._root = Path(root)

    def read_bytes(self, relative: str) -> bytes:
        """Read a file of the directory.

        Args:
            relative: its path relative to the dataset root.

        Returns:
            The raw bytes.

        Examples:
            - The start of the manifest:
                ```python
                >>> import tempfile
                >>> root = Path(tempfile.mkdtemp())
                >>> _ = (root / "ept.json").write_text('{"points": 4}')
                >>> LocalStore(root).read_bytes("ept.json")[:9]
                b'{"points"'

                ```
        """
        return (self._root / relative).read_bytes()

    def exists(self, relative: str) -> bool:
        """Look for a file in the directory.

        Args:
            relative: its path relative to the dataset root.

        Returns:
            `True` if it is in the directory.

        Examples:
            - A directory is no file:
                ```python
                >>> import tempfile
                >>> root = Path(tempfile.mkdtemp())
                >>> _ = (root / "ept.json").write_text('{"points": 4}')
                >>> LocalStore(root).exists("ept.json"), LocalStore(root.parent).exists(root.name)
                (True, False)

                ```
        """
        return (self._root / relative).is_file()


class RemoteStore(Store):
    """A dataset behind an `fsspec` filesystem."""

    def __init__(self, root: str, fs: Any) -> None:
        """Remember where the dataset is.

        Args:
            root: its directory, as the filesystem names it.
            fs: the `fsspec` filesystem.
        """
        self._root = root.rstrip("/")
        self._fs = fs

    def read_bytes(self, relative: str) -> bytes:
        """Fetch a file.

        Args:
            relative: its path relative to the dataset root.

        Returns:
            The raw bytes.

        Examples:
            - The manifest of a public dataset:
                ```python
                >>> import fsspec  # doctest: +SKIP
                >>> store = RemoteStore("bucket/survey", fsspec.filesystem("s3", anon=True))  # doctest: +SKIP
                >>> store.read_bytes("ept.json")[:1]  # doctest: +SKIP
                b'{'

                ```
        """
        with self._fs.open(f"{self._root}/{relative}", "rb") as handle:
            return handle.read()

    def exists(self, relative: str) -> bool:
        """Ask the filesystem for a file.

        Args:
            relative: its path relative to the dataset root.

        Returns:
            `True` if it is on the server.

        Examples:
            - Asked of the server:
                ```python
                >>> import fsspec  # doctest: +SKIP
                >>> store = RemoteStore("bucket/survey", fsspec.filesystem("s3", anon=True))  # doctest: +SKIP
                >>> store.exists("ept.json")  # doctest: +SKIP
                True

                ```
        """
        return bool(self._fs.exists(f"{self._root}/{relative}"))


@dataclass(frozen=True)
class EptInfo:
    """Everything an EPT `ept.json` answers without reading a single node.

    Attributes:
        count: the dataset's total point count, from the manifest.
        bounds: `(xmin, ymin, xmax, ymax)` of the *conforming* (tight) bounds, in the dataset's CRS.
        crs: the dataset's CRS as a :class:`pyproj.CRS`, or `None` when the manifest carries no SRS.
        dimensions: every dimension name the schema declares, in schema order.
        version: the EPT version string, e.g. `"1.0.0"`.
        span: the octree's points-per-edge resolution (e.g. `128`); the number `resolution=` is measured
            against. A node at depth `d` has point spacing roughly `cube_side / (span * 2**d)`.
        data_type: the node encoding - `"laszip"`, `"binary"` or `"zstandard"`.
        attributes: the names a read gives the dimensions of the schema it reads, without the coordinates. The nodes of
            a `"laszip"` dataset can hold more, which only reading one tells.
    """

    count: int
    bounds: tuple[float, float, float, float]
    crs: CRS | None
    dimensions: tuple[str, ...]
    version: str
    span: int
    data_type: str
    attributes: tuple[str, ...] = ()

    @classmethod
    def from_manifest(cls, manifest: dict[str, Any]) -> Self:
        """Take the metadata out of a manifest.

        Args:
            manifest: the parsed `ept.json`.

        Returns:
            The metadata.

        Examples:
            - The least a manifest has to say:
                ```python
                >>> manifest = {"bounds": [0, 0, 0, 8, 8, 8], "points": 4, "dataType": "binary"}
                >>> info = EptInfo.from_manifest({**manifest, "schema": [{"name": "Intensity"}]})
                >>> info.count, info.bounds, info.dimensions, info.attributes
                (4, (0.0, 0.0, 8.0, 8.0), ('Intensity',), ('intensity',))

                ```
        """
        tight = manifest.get("boundsConforming") or manifest["bounds"]
        declared = _standard_entries(manifest.get("schema", []))
        return cls(
            count=int(manifest.get("points", 0)),
            bounds=(float(tight[0]), float(tight[1]), float(tight[3]), float(tight[4])),
            crs=cls._crs_of(manifest.get("srs") or {}),
            dimensions=tuple(str(entry["name"]) for entry in manifest.get("schema", [])),
            version=str(manifest.get("version", "")),
            span=int(manifest.get("span", 0)),
            data_type=str(manifest["dataType"]),
            attributes=tuple(name for name in STANDARD if name in declared and name not in ("x", "y", "z")),
        )

    @staticmethod
    def _crs_of(srs: dict[str, Any]) -> CRS | None:
        """Build a CRS from a manifest's `srs` block: from its WKT, else from its authority code, else none."""
        if srs.get("wkt"):
            return CRS.from_wkt(srs["wkt"])
        if srs.get("authority") and srs.get("horizontal"):
            return CRS.from_authority(srs["authority"], srs["horizontal"])
        return None


class NodeCodec(ABC):
    """Turns the bytes of a node into points.

    A new encoding is one subclass; its class line names the manifest's `dataType` it reads.

    Attributes:
        extension: the suffix of the node files, without the dot.
        self_describing: whether a node can hold dimensions the manifest does not list.
    """

    extension: ClassVar[str] = "bin"
    self_describing: ClassVar[bool] = False
    _registry: ClassVar[Registry[NodeCodec]] = Registry("EPT data type")

    def __init_subclass__(cls, *, data_type: str | None = None, **kwargs: Any) -> None:
        """Register the encoding a subclass reads.

        Args:
            data_type: the `dataType` of the manifests it is for.
            **kwargs: passed on to the next class in line.
        """
        super().__init_subclass__(**kwargs)
        if data_type is not None:
            NodeCodec._registry.add(data_type, cls)

    def __init__(self, schema: _Schema) -> None:
        """Remember what a point consists of.

        Args:
            schema: the manifest's `schema`.
        """
        self.schema = schema

    @staticmethod
    def of(data_type: str, schema: _Schema) -> NodeCodec:
        """Return the codec for a dataset.

        Args:
            data_type: the manifest's `dataType`.
            schema: the manifest's `schema`.

        Returns:
            The codec.

        Raises:
            ValueError: when no codec reads that type.

        Examples:
            - By the name in the manifest:
                ```python
                >>> schema = [{"name": name, "type": "signed", "size": 4, "scale": 0.5} for name in "XYZ"]
                >>> NodeCodec.of("binary", schema).extension
                'bin'

                ```
        """
        codec = NodeCodec._registry.find(data_type)
        if codec is None:
            known = ", ".join(repr(name) for name in NodeCodec._registry)
            raise ValueError(f"unknown EPT dataType {data_type!r}; expected one of {known}")
        return codec(schema)

    @abstractmethod
    def decode(self, data: bytes, window: Window, crs: CRS | None) -> PointRecords:
        """Decode a node.

        Args:
            data: the content of the node's file.
            window: which attributes to return; its box is not looked at.
            crs: the dataset's CRS.

        Returns:
            The points of the node.

        Examples:
            - One point, stored in half units:
                ```python
                >>> schema = [{"name": name, "type": "signed", "size": 4, "scale": 0.5} for name in "XYZ"]
                >>> data = np.array([2, 4, 6], "<i4").tobytes()
                >>> NodeCodec.of("binary", schema).decode(data, Window(), None).stack().tolist()
                [[1.0, 2.0, 3.0]]

                ```
        """


class LaszipCodec(NodeCodec, data_type="laszip"):
    """A LAZ file per node. The only encoding whose nodes can hold extra (`ExtraBytes`) dimensions."""

    extension: ClassVar[str] = "laz"
    self_describing: ClassVar[bool] = True

    def decode(self, data: bytes, window: Window, crs: CRS | None) -> PointRecords:
        """Read the node with laspy.

        Args:
            data: the content of the node's file.
            window: which attributes to return.
            crs: the dataset's CRS.

        Returns:
            The points of the node.

        Examples:
            - A node is a file of its own:
                ```python
                >>> import tempfile
                >>> from pointclouds.io.las import LasWriter
                >>> node = PointRecords([1.0], [2.0], [3.0])
                >>> path = LasWriter().write(node, Path(tempfile.mkdtemp()) / "0-0-0-0.laz")
                >>> LaszipCodec([]).decode(path.read_bytes(), Window(dimensions=()), None).stack().tolist()
                [[1.0, 2.0, 3.0]]

                ```
        """
        extras = window.dimensions is None
        return PointRecords.from_laspy(laspy.read(io.BytesIO(data)), window.standard, extras=extras, crs=crs)


class BinaryCodec(NodeCodec, data_type="binary"):
    """The dimensions of the schema packed little-endian, one record per point."""

    @cached_property
    def dtype(self) -> np.dtype:
        """The structured dtype of a record: one field per schema entry, in order.

        Returns:
            The dtype, little-endian.

        Raises:
            ValueError: when an entry's `{type, size}` is not an EPT numeric type.

        Examples:
            - Twelve bytes a point:
                ```python
                >>> schema = [{"name": name, "type": "signed", "size": 4, "scale": 0.5} for name in "XYZ"]
                >>> BinaryCodec(schema).dtype.itemsize
                12

                ```
        """
        fields = []
        for entry in self.schema:
            key = (str(entry["type"]), int(entry["size"]))
            if key not in _NUMPY_TYPES:
                raise ValueError(f"unsupported EPT schema type {key} for dimension {entry.get('name')!r}")
            fields.append((str(entry["name"]), np.dtype(_NUMPY_TYPES[key]).newbyteorder("<")))
        return np.dtype(fields)

    def decode(self, data: bytes, window: Window, crs: CRS | None) -> PointRecords:
        """Unpack the records, applying each dimension's scale and offset.

        Args:
            data: the content of the node's file.
            window: which attributes to return.
            crs: the dataset's CRS.

        Returns:
            The points of the node.

        Examples:
            - Two points, stored without what they have in common:
                ```python
                >>> schema = [{"name": name, "type": "signed", "size": 4, "offset": 100} for name in "XYZ"]
                >>> data = np.arange(6, dtype="<i4").tobytes()
                >>> BinaryCodec(schema).decode(data, Window(), None).x.tolist()
                [100.0, 103.0]

                ```
        """
        records, entries = np.frombuffer(data, dtype=self.dtype), _standard_entries(self.schema)
        # A table needs its coordinates, whatever else is asked for.
        wanted = [name for name in dict.fromkeys(("x", "y", "z", *window.standard)) if name in entries]
        columns = {name: self._column(records, entries[name], name) for name in wanted}
        return PointRecords.from_mapping(columns, crs=crs, cast=False)

    @staticmethod
    def _column(records: np.ndarray, entry: dict[str, Any], name: str) -> np.ndarray:
        """Return one dimension as this package stores it.

        Args:
            records: the packed records.
            entry: the schema entry of the dimension.
            name: its name in this package.

        Returns:
            The column, scaled, and in the type it always has when that holds every value.
        """
        column = records[str(entry["name"])]
        scale, offset = entry.get("scale"), entry.get("offset")
        if scale is not None or offset is not None:
            column = column * (1.0 if scale is None else float(scale)) + (0.0 if offset is None else float(offset))
        return STANDARD.fit(name, np.array(column))


class ZstandardCodec(BinaryCodec, data_type="zstandard"):
    """`binary` records compressed with Zstandard.

    Python decompresses them itself from 3.14 on. Before that it takes the `[zstd]` extra.
    """

    extension: ClassVar[str] = "zst"

    def decode(self, data: bytes, window: Window, crs: CRS | None) -> PointRecords:
        """Decompress the node, and unpack its records.

        Args:
            data: the content of the node's file.
            window: which attributes to return.
            crs: the dataset's CRS.

        Returns:
            The points of the node.

        Raises:
            MissingExtraError: when there is nothing to decompress it with.

        Examples:
            - Compressed by Python itself, from 3.14 on:
                ```python
                >>> schema = [{"name": name, "type": "signed", "size": 4, "offset": 100} for name in "XYZ"]
                >>> from compression.zstd import compress  # doctest: +SKIP
                >>> data = compress(np.arange(3, dtype="<i4").tobytes())  # doctest: +SKIP
                >>> ZstandardCodec(schema).decode(data, Window(), None).x.tolist()  # doctest: +SKIP
                [100.0]

                ```
        """
        return super().decode(self._decompress(data), window, crs)

    @staticmethod
    def _decompress(data: bytes) -> bytes:
        """Decompress a node, whose size need not be written in it.

        Args:
            data: the compressed node.

        Returns:
            Its content.

        Raises:
            MissingExtraError: when there is nothing to decompress it with.
        """
        try:
            from compression.zstd import decompress
        except ModuleNotFoundError:
            try:
                from zstandard import ZstdDecompressor
            except ModuleNotFoundError as exc:
                raise MissingExtraError(
                    "reading an EPT dataset with 'zstandard' nodes needs Python 3.14 or the optional zstandard "
                    "library. Install it with: pip install pointclouds[zstd]"
                ) from exc
            return ZstdDecompressor().decompressobj().decompress(data)
        return decompress(data)


@dataclass(frozen=True)
class _Cube:
    """An octree node's cubic bounds, carried as min/max corners in the dataset's CRS."""

    mins: np.ndarray
    maxs: np.ndarray

    def child(self, dx: int, dy: int, dz: int) -> _Cube:
        """Return the child sub-cube in octant `(dx, dy, dz)` (each 0 or 1).

        Args:
            dx: x octant, 0 (low) or 1 (high).
            dy: y octant.
            dz: z octant.

        Returns:
            The child cube, half the side in every axis.
        """
        mid = (self.mins + self.maxs) / 2.0
        lo = np.where([dx, dy, dz], mid, self.mins)
        hi = np.where([dx, dy, dz], self.maxs, mid)
        return _Cube(lo, hi)

    def overlaps_xy(self, bbox: BBox) -> bool:
        """Whether this cube's x/y footprint overlaps a 2-D bounding box.

        Args:
            bbox: the box.

        Returns:
            `True` if the footprints intersect (touching edges count).
        """
        footprint = BBox(self.mins[0], self.mins[1], self.maxs[0], self.maxs[1])
        return footprint.intersects(bbox)


class _Hierarchy:
    """The EPT octree index, loaded page by page on demand.

    The root page (`ept-hierarchy/0-0-0-0.json`) maps `"d-x-y-z"` keys to point counts; a count of `-1`
    means that node's subtree lives in its own page, fetched lazily the first time the walk reaches it.
    """

    def __init__(self, store: Store) -> None:
        """Build a hierarchy over `store`, loading only the root page.

        Args:
            store: the dataset store.
        """
        self._store = store
        self._counts: dict[str, int] = {}
        self._load_page("0-0-0-0")

    def _load_page(self, key: str) -> None:
        """Merge the hierarchy page named `key` into the known counts.

        Args:
            key: the `"d-x-y-z"` key whose page to load.
        """
        page = self._store.read_json(f"ept-hierarchy/{key}.json")
        self._counts.update({str(k): int(v) for k, v in page.items()})

    def count(self, key: str) -> int:
        """Return the point count for `key`, loading a nested page if the index points to one.

        Args:
            key: the `"d-x-y-z"` node key.

        Returns:
            The node's point count, `0` when the node is absent. A `-1` placeholder is resolved by loading
            the node's own page and re-reading the count.
        """
        value = self._counts.get(key, 0)
        if value == -1:
            self._load_page(key)
            value = self._counts.get(key, 0)
        return value

    def nodes(self, root: _Cube, bbox: BBox | None, max_depth: int | None) -> list[str]:
        """Walk the octree and return the keys of every node to read.

        Args:
            root: the root cube.
            bbox: a box to prune against, or `None` for the whole extent.
            max_depth: the deepest level to descend to, or `None` for no limit.

        Returns:
            The `"d-x-y-z"` keys of the nodes that hold points, overlap `bbox` and are no deeper than `max_depth`.
        """
        selected: list[str] = []
        stack: list[tuple[int, int, int, int, _Cube]] = [(0, 0, 0, 0, root)]
        while stack:
            d, x, y, z, cube = stack.pop()
            if bbox is not None and not cube.overlaps_xy(bbox):
                continue
            if self.count(f"{d}-{x}-{y}-{z}") <= 0:
                continue
            selected.append(f"{d}-{x}-{y}-{z}")
            if max_depth is not None and d >= max_depth:
                continue
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        stack.append((d + 1, 2 * x + dx, 2 * y + dy, 2 * z + dz, cube.child(dx, dy, dz)))
        return selected


class EptReader(WindowedReader):
    """Reads an EPT dataset, or a part of it, through its octree.

    The manifest is fetched once and kept, so the header, the CRS and any number of windows cost one read of it. A level
    is a maximum depth: `0` is the root alone.

    Examples:
        - The header, and a corner of the dataset:
            ```python
            >>> reader = EptReader("examples/data/sample-ept")  # doctest: +SKIP
            >>> reader.header.count, reader.header.span  # doctest: +SKIP
            (1600, 128)
            >>> len(reader.window(Window((155000, 463000, 155020, 463020))))  # doctest: +SKIP
            121

            ```
    """

    remote: ClassVar[bool] = True

    @cached_property
    def _store(self) -> Store:
        """Where the files are."""
        return Store.of(self.source)

    @cached_property
    def _manifest(self) -> dict[str, Any]:
        """The parsed `ept.json`."""
        return self._store.read_json(_MANIFEST)

    def _read_header(self) -> EptInfo:
        """Read the manifest, touching no node.

        Raises:
            FileNotFoundError: when there is no `ept.json` at the source.
            MissingExtraError: for a URL without the `[cloud]` extra.
        """
        return EptInfo.from_manifest(self._manifest)

    @property
    def encoding(self) -> LasEncoding | None:
        """The scale and offset of x, y and z in the schema; `None` when it does not give them all."""
        entries = _standard_entries(self._manifest.get("schema", []))
        axes = [entries.get(axis, {}) for axis in ("x", "y", "z")]
        if not all({"scale", "offset"} <= set(axis) for axis in axes):
            return None
        scales, offsets = (tuple(float(axis[part]) for axis in axes) for part in ("scale", "offset"))
        return LasEncoding(scales, offsets)

    def _check_level(self, level: int | range | None) -> None:
        """Refuse a range of levels: EPT reads down to one depth.

        Raises:
            ValueError: when `level` is a `range`.
        """
        if isinstance(level, range):
            raise ValueError(
                "an EPT source takes a maximum depth, not a level range; pass level=<int> (a max depth) or "
                "resolution=<spacing>"
            )

    def _fetch(self, window: Window) -> PointRecords:
        """Fetch the nodes that reach into the box, whole.

        A window that reaches none has the columns a full one has. Where only a node knows them, that costs the root.
        """
        manifest, crs = self._manifest, self.header.crs if self.header is not None else None
        codec = NodeCodec.of(str(manifest["dataType"]), manifest.get("schema", []))
        hierarchy = _Hierarchy(self._store)
        low, high = np.array(manifest["bounds"][:3], dtype=float), np.array(manifest["bounds"][3:], dtype=float)
        keys = hierarchy.nodes(_Cube(low, high), window.bbox, self._max_depth(window))

        def read(key: str) -> PointRecords:
            return codec.decode(self._store.read_bytes(f"ept-data/{key}.{codec.extension}"), window, crs)

        if keys:
            return PointRecords.concatenate([read(key) for key in keys])
        if codec.self_describing and hierarchy.count("0-0-0-0") > 0:
            return read("0-0-0-0").take(slice(0))
        declared = {name: STANDARD.empty(name) for name in window.standard if name in _standard_entries(codec.schema)}
        return PointRecords.from_mapping({"x": [], "y": [], "z": [], **declared}, crs=crs)

    def _max_depth(self, window: Window) -> int | None:
        """Return the deepest level to visit, or `None` for no limit.

        The points of a node at depth `d` are about `cube_side / (span * 2**d)` apart, so a resolution is reached at the
        first depth where that is small enough.
        """
        if window.resolution is None:
            return window.level if isinstance(window.level, int) else None
        bounds, span = self._manifest["bounds"], int(self._manifest.get("span", 0)) or 1
        ratio = (float(bounds[3]) - float(bounds[0])) / (span * window.resolution)
        return max(0, math.ceil(math.log2(ratio))) if ratio > 1 else 0


def is_ept(source: Source) -> bool:
    """Report whether `source` is an EPT dataset.

    Cheap: it checks for an `ept.json`, reading no node data.

    Args:
        source: a path or URL to inspect.

    Returns:
        `True` when an `ept.json` is present at or under `source`, `False` otherwise.

    Examples:
        >>> is_ept("examples/data/sample-ept")  # doctest: +SKIP
        True
    """
    if Url.of(source) is not None:
        try:
            return Store.of(source).exists(_MANIFEST)
        except (ModuleNotFoundError, FileNotFoundError, ValueError):
            return False
    path = Path(source)
    if path.name == _MANIFEST:
        return path.is_file()
    return (path / _MANIFEST).is_file()


def _claims(source: Any) -> bool:
    """Whether a source is an EPT dataset; an open file never is, nor a file on a server with a suffix of its own."""
    url = Url.of(source)
    if url is not None and url.name.lower().endswith((".las", ".laz")):
        return False  # without asking the server
    return isinstance(source, str | os.PathLike) and is_ept(source)


#: EPT, as the registry knows it: a directory or a URL, recognised by its manifest.
FORMAT = Format("ept", frozenset(), EptReader, claims=_claims)


def read_header(source: Source) -> EptInfo:
    """Read an EPT dataset's manifest, touching no node data.

    Args:
        source: a path or URL to an `ept.json` or its directory.

    Returns:
        An :class:`EptInfo` with count, bounds, CRS, dimensions, version, span and data type.

    Raises:
        FileNotFoundError: when there is no `ept.json` at the source.
        ModuleNotFoundError: for a remote URL without the `[cloud]` extra.

    Examples:
        >>> info = read_header("examples/data/sample-ept")  # doctest: +SKIP
        >>> info.count, info.span  # doctest: +SKIP
        (1600, 128)
    """
    header = EptReader(source).header
    assert isinstance(header, EptInfo)  # noqa: S101 - a dataset always has one
    return header


def read_window(
    source: Source,
    *,
    bbox: tuple[float, float, float, float] | None = None,
    resolution: float | None = None,
    depth: int | None = None,
    dimensions: tuple[str, ...] | None = None,
) -> dict[str, np.ndarray]:
    """Read only the points a window selects from an EPT dataset, using its octree rather than every node.

    With no argument this reads the whole dataset - the honest default, and the expensive one; the point is to
    pass a window.

    Args:
        source: a path or URL to an `ept.json` or its directory.
        bbox: `(xmin, ymin, xmax, ymax)` in the dataset's CRS. Only nodes whose octree cube overlaps the box
            are fetched, and the points are then clipped exactly to the box, to the float edge. 2-D: the full z
            range is kept.
        resolution: target point spacing in CRS units, measured against :attr:`EptInfo.span`. The octree is
            visited only to the depth that satisfies it, so a wide view stays cheap. Mutually exclusive with
            `depth`.
        depth: an explicit maximum octree depth (`0` is the root), inclusive, when a caller would rather name
            a depth than a spacing. Mutually exclusive with `resolution`.
        dimensions: dimension names to return, case-insensitive. `None` returns every dimension the package
            maps onto a :class:`~pointclouds.points.PointCloud` field, plus - for `laszip` nodes - every
            extra/`ExtraBytes` dimension they carry. Selects what comes back, not what is decoded.

    Returns:
        A mapping of lower-case dimension name to array, under the same contract as every other reader: a
        dimension the schema does not carry comes back as a zero-length array, never as a missing key. A window
        that selects nothing gives zero-length arrays throughout.

    Raises:
        FileNotFoundError: when there is no `ept.json` at the source.
        ModuleNotFoundError: for a remote URL without the `[cloud]` extra.
        ValueError: when `bbox` is malformed, non-finite or inverted; when `resolution` is not positive and
            finite; when `depth` is negative; or when `resolution` and `depth` are both given.
        KeyError: when a requested dimension is not one this package reads.
        MissingExtraError: when the dataset's `dataType` is `"zstandard"` and there is nothing to decompress it with.

    Examples:
        >>> arrays = read_window(  # doctest: +SKIP
        ...     "examples/data/sample-ept", bbox=(155000, 463000, 155020, 463020)
        ... )
        >>> arrays["x"].size  # doctest: +SKIP
        121
    """
    if depth is not None and (isinstance(depth, bool) or not isinstance(depth, int) or depth < 0):
        raise ValueError(f"depth must be a non-negative octree depth; got {depth!r}")
    window = Window(bbox, resolution, depth, dimensions)  # checked here, before anything is fetched
    return EptReader(source).window(window).as_dict(None if dimensions is None else window.dimensions)
