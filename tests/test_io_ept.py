"""The EPT engine: manifest reads that touch no node data, and windowed reads that really do prune the octree.

These run against two committed EPT datasets with a known two-level octree (see
`examples/data/make_ept_sample.py`): a root node subsampling the whole extent, then four populated depth-1
octants. The `any_ept` fixture runs every shared assertion against both the `laszip` and `binary` encodings, so
the two decode paths are proven to agree, not just to run. The datasets hold the same 1600 points as the COPC
fixture, so a corner box returns the same 121 points - the windowed contract is identical across formats.
"""

from __future__ import annotations

import json
import shutil
import sys
import types
from pathlib import Path

import laspy
import numpy as np
import pytest
from pyproj import CRS

from pointclouds import PointCloud
from pointclouds.errors import MissingDimensionError, MissingExtraError
from pointclouds.io import ept
from pointclouds.io.base import Window
from pointclouds.io.las import LasEncoding
from pointclouds.schema import STANDARD

EXPECTED_COUNT = 1600
EXPECTED_BOUNDS = (155000.0, 463000.0, 155078.0, 463078.0)
EXPECTED_SPAN = 128
ROOT_COUNT = 100
CORNER_BBOX = (155000.0, 463000.0, 155020.0, 463020.0)
CORNER_COUNT = 121


def _decode(data: bytes, schema: list, requested: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Decode a `binary` node into plain arrays, one for every name asked for."""
    records = ept.BinaryCodec(schema).decode(data, Window(dimensions=requested), None)
    return records.as_dict(requested)


class TestHeader:
    """`read_header` answers from `ept.json` alone."""

    def test_it_reports_count_bounds_crs_span_and_type(self, any_ept):
        """The manifest carries the count, conforming bounds, CRS, span and data type."""
        info = ept.read_header(any_ept)

        assert info.count == EXPECTED_COUNT
        assert info.bounds == pytest.approx(EXPECTED_BOUNDS)
        assert isinstance(info.crs, CRS)
        assert info.crs.to_epsg() == 28992
        assert info.span == EXPECTED_SPAN
        assert info.version == "1.0.0"
        assert info.data_type in {"laszip", "binary"}

    def test_it_accepts_the_manifest_path_or_the_directory(self, sample_ept):
        """A source may name the directory or the ept.json inside it; both resolve to the same dataset."""
        by_dir = ept.read_header(sample_ept)
        by_file = ept.read_header(sample_ept / "ept.json")

        assert by_dir == by_file

    def test_it_touches_no_node_data(self, any_ept, monkeypatch):
        """A header read must not fetch a node - the header-first contract every engine keeps.

        Enforced by making the node read explode: if `read_header` ever reaches for node bytes, this fails.
        """

        def explode(self, relative):
            if relative.startswith("ept-data"):
                raise AssertionError("read_header must not read node data")
            return original(self, relative)

        original = ept.LocalStore.read_bytes
        monkeypatch.setattr(ept.LocalStore, "read_bytes", explode)

        assert ept.read_header(any_ept).count == EXPECTED_COUNT


class TestIsEpt:
    """`is_ept` recognises a dataset without reading node data."""

    def test_a_directory_with_a_manifest_is_ept(self, sample_ept):
        """A directory holding an ept.json is an EPT dataset."""
        assert ept.is_ept(sample_ept) is True

    def test_the_manifest_path_is_ept(self, sample_ept):
        """Naming the ept.json itself also counts."""
        assert ept.is_ept(sample_ept / "ept.json") is True

    def test_a_plain_directory_is_not(self, tmp_path):
        """A directory with no ept.json is not EPT, and the answer is False, not an error."""
        assert ept.is_ept(tmp_path) is False

    def test_a_laz_file_is_not_ept(self, sample_copc):
        """A COPC/LAZ file is not an EPT dataset - so the container can dispatch on this."""
        assert ept.is_ept(sample_copc) is False


class TestBoundingBoxWindow:
    """`bbox=` reads a sub-box by pruning the octree to the nodes that overlap it."""

    def test_no_window_reads_the_whole_dataset(self, any_ept):
        """With no argument the window spans the dataset."""
        assert ept.read_window(any_ept)["x"].size == EXPECTED_COUNT

    def test_only_points_inside_the_box_come_back(self, any_ept):
        """Points are clipped exactly to the box, and both encodings return the same count as COPC (121)."""
        arrays = ept.read_window(any_ept, bbox=CORNER_BBOX)

        xmin, ymin, xmax, ymax = CORNER_BBOX
        assert arrays["x"].size == CORNER_COUNT
        assert arrays["x"].min() >= xmin and arrays["x"].max() <= xmax
        assert arrays["y"].min() >= ymin and arrays["y"].max() <= ymax

    def test_it_fetches_fewer_nodes_than_the_whole_dataset(self, sample_ept, monkeypatch):
        """The point of the feature: a corner box must fetch fewer node files, not just return fewer points."""
        fetched: list[str] = []
        original = ept.LocalStore.read_bytes

        def spy(self, relative):
            if relative.startswith("ept-data"):
                fetched.append(relative)
            return original(self, relative)

        monkeypatch.setattr(ept.LocalStore, "read_bytes", spy)

        ept.read_window(sample_ept)
        whole = len(fetched)
        fetched.clear()
        ept.read_window(sample_ept, bbox=CORNER_BBOX)
        windowed = len(fetched)

        assert 0 < windowed < whole, f"a corner box fetched {windowed} nodes vs {whole} for the whole dataset"

    def test_a_box_outside_the_data_reads_nothing(self, any_ept):
        """An empty window is empty arrays, not an error or a missing key."""
        arrays = ept.read_window(any_ept, bbox=(0.0, 0.0, 1.0, 1.0))

        assert arrays["x"].size == 0
        assert arrays["classification"].size == 0

    def test_every_canonical_dimension_comes_back(self, any_ept):
        """A window returns the same dimension set, dtypes and alignment as every other reader."""
        arrays = ept.read_window(any_ept, bbox=CORNER_BBOX)

        assert set(arrays) == set(STANDARD), "a window is keyed by every canonical dimension"
        for name in ("x", "y", "z", "intensity", "classification", "return_number"):
            assert arrays[name].shape == (CORNER_COUNT,), f"{name} should be full length"
        assert arrays["x"].dtype == np.float64
        assert arrays["intensity"].dtype == np.uint16
        assert arrays["classification"].dtype == np.uint8

    def test_a_dimension_subset_is_honoured(self, any_ept):
        """Only the requested dimensions are returned, case-insensitively."""
        arrays = ept.read_window(any_ept, bbox=CORNER_BBOX, dimensions=("X", "Z"))

        assert set(arrays) == {"x", "z"}
        assert arrays["z"].shape == (CORNER_COUNT,)


class TestResolutionAndDepth:
    """`resolution=` and `depth=` are the level-of-detail half of a window."""

    def test_depth_zero_reads_the_root_alone(self, any_ept):
        """`depth=0` reads only the root node - a thinned view over the whole extent."""
        assert ept.read_window(any_ept, depth=0)["x"].size == ROOT_COUNT

    def test_a_coarse_resolution_reads_the_root_alone(self, any_ept):
        """A resolution coarser than the root spacing stops at depth 0."""
        assert ept.read_window(any_ept, resolution=1e6)["x"].size == ROOT_COUNT

    def test_a_fine_resolution_reads_everything(self, any_ept):
        """A resolution finer than the deepest node cannot prune, so the whole dataset comes back."""
        assert ept.read_window(any_ept, resolution=0.01)["x"].size == EXPECTED_COUNT

    def test_a_coarse_read_spans_the_full_extent(self, any_ept):
        """The root is a subsample over the whole area, not a corner of it - the LOD claim."""
        arrays = ept.read_window(any_ept, depth=0)

        xmin, ymin, xmax, ymax = EXPECTED_BOUNDS
        covered_x = (arrays["x"].max() - arrays["x"].min()) / (xmax - xmin)
        assert covered_x > 0.8, f"the coarse read spans only {covered_x:.0%} of the x extent"

    def test_a_coarse_read_fetches_one_node(self, sample_ept, monkeypatch):
        """depth=0 fetches exactly the root data file."""
        fetched: list[str] = []
        original = ept.LocalStore.read_bytes

        def spy(self, relative):
            if relative.startswith("ept-data"):
                fetched.append(relative)
            return original(self, relative)

        monkeypatch.setattr(ept.LocalStore, "read_bytes", spy)
        ept.read_window(sample_ept, depth=0)

        assert fetched == ["ept-data/0-0-0-0.laz"]


class TestEncodingsAgree:
    """The laszip and binary datasets must decode to identical arrays - that is the binary path's proof."""

    def test_full_reads_match_point_for_point(self, sample_ept, sample_ept_binary):
        """Same points, same attributes, whichever encoding - sorted to ignore node/order differences."""
        laz = ept.read_window(sample_ept)
        binary = ept.read_window(sample_ept_binary)

        order_laz = np.lexsort((laz["y"], laz["x"]))
        order_bin = np.lexsort((binary["y"], binary["x"]))
        for name in ("x", "y", "z"):
            assert laz[name][order_laz] == pytest.approx(binary[name][order_bin], abs=0.01), name
        for name in ("classification", "intensity", "return_number"):
            assert np.array_equal(laz[name][order_laz], binary[name][order_bin]), name


class TestRejections:
    """What the engine refuses, and whether the message helps."""

    def test_a_missing_manifest_names_the_path(self, tmp_path):
        """A directory with no ept.json raises FileNotFoundError naming the manifest."""
        with pytest.raises(FileNotFoundError, match="ept.json"):
            ept.read_window(tmp_path)

    @pytest.mark.parametrize("bbox", [(0.0, 0.0, float("inf"), 1.0), (-float("inf"), 0.0, 1.0, 1.0)])
    def test_an_infinite_bbox_is_refused(self, sample_ept, bbox):
        """The box is compared with octree cubes, so a reader needs real corners; `filter` takes open sides."""
        with pytest.raises(ValueError, match="corners must be finite"):
            ept.read_window(sample_ept, bbox=bbox)

    def test_a_non_finite_bbox_is_refused(self, sample_ept):
        """`nan`/`inf` corners are rejected before any node is fetched."""
        with pytest.raises(ValueError, match="finite"):
            ept.read_window(sample_ept, bbox=(float("nan"), 0.0, 1.0, 1.0))

    def test_an_inverted_bbox_is_refused(self, sample_ept):
        """Swapped corners are an error, not a silent empty result."""
        with pytest.raises(ValueError, match="inverted"):
            ept.read_window(sample_ept, bbox=(10.0, 10.0, 0.0, 20.0))

    @pytest.mark.parametrize("resolution", [0.0, -1.0, float("nan"), float("inf")])
    def test_a_bad_resolution_is_refused(self, sample_ept, resolution):
        """Resolution must be positive and finite."""
        with pytest.raises(ValueError, match="resolution must be"):
            ept.read_window(sample_ept, resolution=resolution)

    def test_a_negative_depth_is_refused(self, sample_ept):
        """Octree depth starts at 0 at the root."""
        with pytest.raises(ValueError, match="depth must be"):
            ept.read_window(sample_ept, depth=-1)

    def test_resolution_and_depth_are_mutually_exclusive(self, sample_ept):
        """They are two spellings of the same limit; accepting both would hide which won."""
        with pytest.raises(ValueError, match="not both"):
            ept.read_window(sample_ept, resolution=1.0, depth=1)

    def test_an_unknown_dimension_is_refused(self, sample_ept):
        """An unknown dimension fails loudly, listing what the engine reads."""
        with pytest.raises(KeyError, match="unknown standard dimension"):
            ept.read_window(sample_ept, dimensions=("nosuchdim",))


class TestZstandard:
    """`zstandard` nodes are `binary` nodes, compressed."""

    @pytest.fixture
    def dataset(self, tmp_path, sample_ept_binary) -> Path:
        """A `zstandard` copy of the binary sample. As Entwine's, its frames do not say how large they are."""
        if sys.version_info >= (3, 14):
            from compression.zstd import ZstdCompressor
        else:
            ZstdCompressor = pytest.importorskip("zstandard").ZstdCompressor
        root = tmp_path / "zst"
        shutil.copytree(sample_ept_binary, root)
        for node in (root / "ept-data").glob("*.bin"):
            compressor = ZstdCompressor()
            compressor = compressor if sys.version_info >= (3, 14) else compressor.compressobj()
            node.with_suffix(".zst").write_bytes(compressor.compress(node.read_bytes()) + compressor.flush())
            node.unlink()
        manifest = json.loads((root / "ept.json").read_text())
        (root / "ept.json").write_text(json.dumps({**manifest, "dataType": "zstandard"}))
        return root

    def test_it_holds_the_points_of_the_binary_one(self, dataset, sample_ept_binary):
        """All of them, and the same ones in a window."""
        compressed, plain = ept.EptReader(dataset), ept.EptReader(sample_ept_binary)

        for window in (Window(), Window(CORNER_BBOX), Window(level=0, dimensions=("intensity",))):
            np.testing.assert_array_equal(
                compressed.window(window).to_structured(), plain.window(window).to_structured()
            )

    def test_python_decompresses_it_itself_when_it_can(self, dataset, monkeypatch):
        """From 3.14 on the library is not asked; here a stand-in for the module of that version is."""
        if sys.version_info >= (3, 14):
            monkeypatch.setitem(sys.modules, "zstandard", None)
        else:
            library = pytest.importorskip("zstandard")
            module = types.ModuleType("compression.zstd")
            module.decompress = lambda data: library.ZstdDecompressor().decompressobj().decompress(data)
            monkeypatch.setitem(sys.modules, "compression", types.ModuleType("compression"))
            monkeypatch.setitem(sys.modules, "compression.zstd", module)

        assert len(ept.EptReader(dataset).read()) == EXPECTED_COUNT

    def test_without_either_the_extra_is_named(self, sample_ept_binary, monkeypatch):
        """And the version of Python that needs none."""
        monkeypatch.setitem(sys.modules, "compression.zstd", None)
        monkeypatch.setitem(sys.modules, "zstandard", None)
        codec = ept.NodeCodec.of("zstandard", [])

        with pytest.raises(MissingExtraError, match=r"Python 3.14 .* pointclouds\[zstd\]"):
            codec.decode(b"", Window(), None)


class TestRemoteNeedsCloud:
    """A remote URL needs the [cloud] extra; without it the error names the extra (not an ImportError)."""

    def test_a_url_without_fsspec_names_the_extra(self, monkeypatch):
        """When fsspec is absent, a URL source raises a ModuleNotFoundError naming pointclouds[cloud]."""
        import builtins

        real_import = builtins.__import__

        def blocked(name, *args, **kwargs):
            if name == "fsspec":
                raise ModuleNotFoundError("No module named 'fsspec'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", blocked)

        with pytest.raises(ModuleNotFoundError, match=r"pointclouds\[cloud\]"):
            ept.read_header("s3://bucket/dataset/ept.json")


class TestPointCloudWindow:
    """The container surface: `PointCloud.read_window` / `read_file` dispatch to the EPT engine."""

    def test_a_window_is_a_cloud_of_only_those_points(self, any_ept):
        """The returned cloud holds the window, eager, with the dataset's CRS."""
        cloud = PointCloud.read_window(any_ept, bbox=CORNER_BBOX)

        assert cloud.count == CORNER_COUNT
        assert len(cloud) == CORNER_COUNT
        assert cloud.loaded is True
        assert cloud.crs.to_epsg() == 28992

    def test_count_and_bounds_describe_the_window(self, any_ept):
        """A windowed cloud carries no header, so it reports the window, not the dataset's 1600 points."""
        cloud = PointCloud.read_window(any_ept, bbox=CORNER_BBOX)

        assert cloud.count != EXPECTED_COUNT
        assert cloud.bounds == pytest.approx(CORNER_BBOX)

    def test_read_file_dispatches_to_ept(self, sample_ept):
        """`read_file(bbox=)` on an EPT directory reaches the EPT engine, same as read_window."""
        via_read_file = PointCloud.read_file(sample_ept, bbox=CORNER_BBOX)
        direct = PointCloud.read_window(sample_ept, bbox=CORNER_BBOX)

        assert via_read_file.count == direct.count == CORNER_COUNT

    def test_level_maps_to_depth(self, sample_ept):
        """An int `level` on an EPT source is read as a maximum depth."""
        assert PointCloud.read_window(sample_ept, level=0).count == ROOT_COUNT

    def test_a_range_level_is_refused_for_ept(self, sample_ept):
        """EPT has no exact-level read, so a range level is refused rather than guessed."""
        with pytest.raises(ValueError, match="maximum depth"):
            PointCloud.read_window(sample_ept, level=range(0, 2))

    def test_a_dimension_subset_builds_a_cloud(self, any_ept):
        """x/y/z are forced in, so a subset request still yields a usable cloud."""
        cloud = PointCloud.read_window(any_ept, bbox=CORNER_BBOX, dimensions=("classification",))

        assert len(cloud) == CORNER_COUNT
        assert cloud.classification.shape == (CORNER_COUNT,)


class TestBinaryDecoderUnits:
    """Direct unit tests for the binary decoder's edges, which the committed schema does not exercise."""

    XYZ = [{"name": name, "type": "signed", "size": 4, "scale": 1.0, "offset": 0.0} for name in "XYZ"]

    def test_an_unsupported_schema_type_is_refused(self):
        """A {type, size} the EPT spec does not define is rejected, naming the dimension."""
        with pytest.raises(ValueError, match="unsupported EPT schema type"):
            _ = ept.BinaryCodec([{"name": "X", "type": "signed", "size": 3}]).dtype

    def test_a_canonical_dimension_absent_from_the_schema_comes_back_empty(self):
        """A binary node whose schema omits a requested dimension yields a zero-length array, not a KeyError."""
        data = np.array([5, 6, 7], dtype="<i4").tobytes()

        arrays = _decode(data, self.XYZ, ("x", "intensity"))

        assert arrays["x"].tolist() == [5.0]
        assert arrays["intensity"].size == 0
        assert arrays["intensity"].dtype == np.uint16

    def test_a_schema_dimension_this_package_does_not_map_is_ignored(self):
        """An EPT dimension with no canonical home (OriginId) is simply not returned, not an error."""
        schema = [*self.XYZ, {"name": "OriginId", "type": "float", "size": 8}]
        record = np.array([(3, 4, 5, 123.5)], dtype="<i4,<i4,<i4,<f8")

        arrays = _decode(record.tobytes(), schema, ("x",))

        assert set(arrays) == {"x"}
        assert arrays["x"].tolist() == [3.0]


class TestBinaryDecoderMapsEveryStandardDimension:
    """A binary node carries whatever its schema declares, exactly as a laszip node does."""

    SCHEMA = [
        {"name": "X", "type": "float", "size": 8},
        {"name": "Y", "type": "float", "size": 8},
        {"name": "Z", "type": "float", "size": 8},
        {"name": "Intensity", "type": "unsigned", "size": 2},
        {"name": "ReturnNumber", "type": "unsigned", "size": 1},
        {"name": "NumberOfReturns", "type": "unsigned", "size": 1},
        {"name": "Classification", "type": "unsigned", "size": 1},
        {"name": "UserData", "type": "unsigned", "size": 1},
        {"name": "PointSourceId", "type": "unsigned", "size": 2},
        {"name": "GpsTime", "type": "float", "size": 8},
        {"name": "Red", "type": "unsigned", "size": 2},
        {"name": "Green", "type": "unsigned", "size": 2},
        {"name": "Blue", "type": "unsigned", "size": 2},
        {"name": "Nir", "type": "unsigned", "size": 2},
    ]

    def _node(self) -> bytes:
        """Two records with a distinct value in every field, packed the way the schema says."""
        records = np.zeros(2, dtype=ept.BinaryCodec(self.SCHEMA).dtype)
        for offset, entry in enumerate(self.SCHEMA):
            records[entry["name"]] = [offset + 1, offset + 2]
        return records.tobytes()

    def test_every_declared_standard_dimension_is_read(self):
        """No standard dimension the schema declares comes back empty."""
        requested = STANDARD.resolve(None)

        arrays = _decode(self._node(), self.SCHEMA, requested)

        declared = {"x", "y", "z", "intensity", "return_number", "number_of_returns", "classification",
                    "user_data", "point_source_id", "gps_time", "red", "green", "blue", "nir"}  # fmt: skip
        assert {name for name in requested if arrays[name].size} == declared
        assert arrays["gps_time"].tolist() == [10.0, 11.0]
        assert arrays["point_source_id"].tolist() == [9, 10]
        assert arrays["nir"].dtype == np.uint16

    def test_infrared_is_read_as_nir(self):
        """Entwine writes PDAL's names, and PDAL's near-infrared dimension is `Infrared`."""
        schema = [*self.SCHEMA[:3], {"name": "Infrared", "type": "unsigned", "size": 2}]
        records = np.zeros(2, dtype=ept.BinaryCodec(schema).dtype)
        records["Infrared"] = [500, 600]

        arrays = _decode(records.tobytes(), schema, ("x", "nir"))

        assert arrays["nir"].tolist() == [500, 600]

    def test_the_legacy_scan_angle_rank_is_not_mapped_onto_scan_angle(self):
        """`ScanAngleRank` is in whole degrees; mapping it onto the 0.006-degree `scan_angle` would rescale it."""
        schema = [*self.SCHEMA[:3], {"name": "ScanAngleRank", "type": "float", "size": 4}]
        records = np.zeros(1, dtype=ept.BinaryCodec(schema).dtype)
        records["ScanAngleRank"] = 12.0

        arrays = _decode(records.tobytes(), schema, ("x", "scan_angle"))

        assert arrays["scan_angle"].size == 0


class TestUnknownDataType:
    """An unrecognised dataType is an error, not a wrong decode."""

    def test_decode_refuses_an_unknown_type(self):
        """The message names the types that are known."""
        with pytest.raises(ValueError, match="unknown EPT dataType"):
            ept.NodeCodec.of("parquet", [])


class _FakeFs:
    """A minimal fsspec-like filesystem backed by a local directory, for exercising the remote path."""

    def open(self, path, mode="rb"):
        return open(path, mode)

    def exists(self, path):
        from pathlib import Path as _P

        return _P(path).exists()


class TestRemotePathViaFakeFsspec:
    """The remote branch, exercised by injecting a fake `fsspec` that reads from the local fixture."""

    @pytest.fixture
    def fake_fsspec(self, sample_ept, monkeypatch):
        """Install a fake `fsspec` whose get_fs_token_paths maps any URL to the local sample-ept directory."""
        import sys
        import types

        module = types.ModuleType("fsspec")
        module.get_fs_token_paths = lambda url: (_FakeFs(), None, [str(sample_ept)])
        monkeypatch.setitem(sys.modules, "fsspec", module)
        return module

    def test_read_header_over_a_url(self, fake_fsspec):
        """A URL source parses the manifest through the fake filesystem."""
        info = ept.read_header("s3://bucket/sample-ept")

        assert info.count == EXPECTED_COUNT
        assert info.data_type == "laszip"

    def test_read_window_over_a_url(self, fake_fsspec):
        """A windowed read fetches and decodes nodes through the fake filesystem."""
        arrays = ept.read_window("s3://bucket/sample-ept/ept.json", bbox=CORNER_BBOX)

        assert arrays["x"].size == CORNER_COUNT

    def test_is_ept_over_a_url(self, fake_fsspec):
        """`is_ept` checks for the manifest through the fake filesystem."""
        assert ept.is_ept("s3://bucket/sample-ept") is True


def _write_binary_ept(root, hierarchy_pages, nodes, *, srs=None):
    """Write a minimal binary EPT under `root` from explicit hierarchy pages and node point lists.

    Args:
        root: the dataset directory (created).
        hierarchy_pages: mapping of page key -> {node key: count} to write under ept-hierarchy/.
        nodes: mapping of node key -> list of (x, y, z) tuples to pack into ept-data/<key>.bin.
        srs: the manifest srs block, or None.
    """
    (root / "ept-data").mkdir(parents=True)
    (root / "ept-hierarchy").mkdir()
    schema = [
        {"name": "X", "type": "signed", "size": 4, "scale": 1.0, "offset": 0.0},
        {"name": "Y", "type": "signed", "size": 4, "scale": 1.0, "offset": 0.0},
        {"name": "Z", "type": "signed", "size": 4, "scale": 1.0, "offset": 0.0},
    ]
    dtype = np.dtype([("X", "<i4"), ("Y", "<i4"), ("Z", "<i4")])
    for key, points in nodes.items():
        rec = np.array([tuple(int(v) for v in p) for p in points], dtype=dtype)
        (root / "ept-data" / f"{key}.bin").write_bytes(rec.tobytes())
    for page_key, page in hierarchy_pages.items():
        (root / "ept-hierarchy" / f"{page_key}.json").write_text(json.dumps(page))
    manifest = {
        "bounds": [0, 0, 0, 8, 8, 8],
        "boundsConforming": [0, 0, 0, 8, 8, 8],
        "dataType": "binary",
        "hierarchyType": "json",
        "points": sum(len(p) for p in nodes.values()),
        "schema": schema,
        "span": 2,
    }
    if srs is not None:
        manifest["srs"] = srs
    (root / "ept.json").write_text(json.dumps(manifest))


class TestNestedHierarchy:
    """A real EPT pages its hierarchy; a `-1` entry defers a subtree to its own page, loaded on demand."""

    def test_a_deferred_subtree_page_is_loaded_and_its_points_returned(self, tmp_path):
        """The root page marks 1-0-0-0 as -1 (its info is in 1-0-0-0.json); the walk must load that page."""
        root = tmp_path / "nested"
        _write_binary_ept(
            root,
            hierarchy_pages={
                "0-0-0-0": {"0-0-0-0": 1, "1-0-0-0": -1},
                "1-0-0-0": {"1-0-0-0": 2},
            },
            nodes={"0-0-0-0": [(1, 1, 1)], "1-0-0-0": [(2, 2, 2), (3, 3, 3)]},
        )

        arrays = ept.read_window(root)

        assert arrays["x"].size == 3, "the deferred node's 2 points plus the root's 1 should all be read"
        assert sorted(arrays["x"].tolist()) == [1.0, 2.0, 3.0]


class TestSrsVariants:
    """The manifest's srs block may give WKT, an authority code, or nothing."""

    def test_a_wkt_srs_is_parsed(self, tmp_path):
        """A WKT srs is read into a pyproj CRS."""
        root = tmp_path / "wkt"
        _write_binary_ept(
            root, {"0-0-0-0": {"0-0-0-0": 1}}, {"0-0-0-0": [(1, 1, 1)]}, srs={"wkt": CRS.from_epsg(28992).to_wkt()}
        )

        assert ept.read_header(root).crs.to_epsg() == 28992

    def test_a_missing_srs_is_none(self, tmp_path):
        """No srs block means a CRS of None, not an error."""
        root = tmp_path / "nosrs"
        _write_binary_ept(root, {"0-0-0-0": {"0-0-0-0": 1}}, {"0-0-0-0": [(1, 1, 1)]}, srs=None)

        assert ept.read_header(root).crs is None


class TestMoreRejections:
    """Remaining input guards."""

    def test_a_bbox_needs_four_values(self, sample_ept):
        """Three values is caught before any node is read."""
        with pytest.raises(ValueError, match="bbox must be"):
            ept.read_window(sample_ept, bbox=(1.0, 2.0, 3.0))

    def test_a_local_store_exists_check(self, sample_ept):
        """The store's own existence check works on the local filesystem."""
        store = ept.Store.of(sample_ept)

        assert store.exists("ept.json") is True
        assert store.exists("ept-data/nope.bin") is False

    def test_is_ept_on_a_url_without_fsspec_is_false(self, monkeypatch):
        """Without the cloud extra, is_ept on a URL answers False rather than raising."""
        import builtins

        real_import = builtins.__import__

        def blocked(name, *args, **kwargs):
            if name == "fsspec":
                raise ModuleNotFoundError("No module named 'fsspec'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", blocked)

        assert ept.is_ept("s3://bucket/dataset") is False


class TestTableShape:
    """What an EPT window hands `PointCloud`: extras carried, columns kept when empty, nodes that agree."""

    def _laszip_dataset(self, root, *formats):
        """Write a laszip EPT of one root node plus one child per extra format, each with two points.

        Args:
            root: the directory to create.
            *formats: the LAS point format of each node, root first.
        """
        (root / "ept-data").mkdir(parents=True)
        (root / "ept-hierarchy").mkdir()
        keys = ["0-0-0-0", "1-0-0-0", "1-1-0-0"][: len(formats)]
        for key, point_format in zip(keys, formats, strict=True):
            header = laspy.LasHeader(version="1.4", point_format=point_format)
            header.add_extra_dim(laspy.ExtraBytesParams(name="Amplitude", type="f4"))
            node = laspy.LasData(header)
            node.x, node.y, node.z = np.array([1.0, 2.0]), np.array([1.0, 2.0]), np.zeros(2)
            node["Amplitude"] = np.array([0.5, 1.5], dtype=np.float32)
            node.write(str(root / "ept-data" / f"{key}.laz"))
        (root / "ept-hierarchy" / "0-0-0-0.json").write_text(json.dumps(dict.fromkeys(keys, 2)))
        names = ("X", "Y", "Z", "Intensity")
        manifest = {
            "bounds": [0, 0, 0, 8, 8, 8], "points": 2 * len(keys), "span": 128, "version": "1.0.0",
            "dataType": "laszip", "schema": [{"name": n, "type": "float", "size": 8} for n in names],
        }  # fmt: skip
        (root / "ept.json").write_text(json.dumps(manifest))
        return root

    def test_a_laszip_window_carries_extra_dimensions(self, tmp_path):
        """An `ExtraBytes` dimension in the nodes reaches the cloud and the raw mapping."""
        root = self._laszip_dataset(tmp_path / "ds", 6, 6)

        window = PointCloud.read_window(root)

        assert window.attributes["amplitude"].tolist() == [0.5, 1.5, 0.5, 1.5]
        assert ept.read_window(root)["amplitude"].size == 4
        assert "amplitude" not in ept.read_window(root, dimensions=("x", "intensity"))

    def test_a_window_that_reaches_no_node_has_the_columns_of_a_full_one(self, any_ept):
        """A LAZ node holds dimensions the manifest does not list; what is filtered next must not depend on the box."""
        reader = ept.EptReader(any_ept)

        window, full = reader.window(Window((0.0, 0.0, 1.0, 1.0))), reader.read()

        assert len(window) == 0
        assert window.to_structured().dtype == full.to_structured().dtype
        assert window.crs == full.crs

    def test_an_empty_window_keeps_the_extra_dimensions(self, tmp_path):
        """And only those asked for, when some are."""
        reader = ept.EptReader(self._laszip_dataset(tmp_path / "ds", 6))
        nowhere = (7.0, 7.0, 8.0, 8.0)

        assert "amplitude" in reader.window(Window(nowhere, level=0)).names
        assert reader.window(Window((90, 90, 91, 91))).names == reader.read().names
        assert reader.window(Window((90, 90, 91, 91), dimensions=("intensity",))).names == ("x", "y", "z", "intensity")

    def test_a_dataset_with_no_points_has_the_columns_of_its_schema(self, tmp_path):
        """There is no node to ask."""
        root = self._laszip_dataset(tmp_path / "ds", 6)
        (root / "ept-hierarchy" / "0-0-0-0.json").write_text(json.dumps({"0-0-0-0": 0}))

        assert ept.EptReader(root).read().names == ("x", "y", "z", "intensity")

    def test_nodes_that_declare_different_dimensions_are_refused(self, tmp_path):
        """One node with colour and one without cannot be joined into aligned columns."""
        root = self._laszip_dataset(tmp_path / "ds", 6, 7)

        with pytest.raises(MissingDimensionError, match="'red' is present on some clouds but not others"):
            ept.read_window(root)


class TestReader:
    """What `EptReader` adds to the functions."""

    def test_the_manifest_is_fetched_once(self, any_ept, monkeypatch):
        """For the header, the CRS, the encoding and every window; on a URL each would be a request."""
        fetched, real = [], ept.LocalStore.read_bytes

        def spy(self, relative):
            fetched.append(relative)
            return real(self, relative)

        monkeypatch.setattr(ept.LocalStore, "read_bytes", spy)
        reader = ept.EptReader(any_ept)

        _ = reader.header, reader.encoding
        reader.window(Window(level=0))
        reader.window(Window(CORNER_BBOX))

        assert fetched.count("ept.json") == 1

    def test_the_encoding_comes_from_the_schema(self, sample_ept, sample_ept_binary):
        """Where it gives a scale and an offset for all three axes; else there is none to hand on."""
        assert ept.EptReader(sample_ept_binary).encoding == LasEncoding((0.01,) * 3, (155000.0, 463000.0, 0.0))
        assert ept.EptReader(sample_ept).encoding is None

    def test_a_range_of_levels_is_refused(self, sample_ept):
        """EPT is read down to one depth."""
        reader = ept.EptReader(sample_ept)
        window = Window(level=range(0, 2))

        with pytest.raises(ValueError, match="maximum depth"):
            reader.window(window)

    def test_the_format_claims_a_dataset_and_not_a_file(self, sample_ept, sample_copc):
        """An open file has no manifest beside it."""
        assert ept.FORMAT.claims(sample_ept)
        assert not ept.FORMAT.claims(sample_copc)
        with open(sample_copc, "rb") as handle:
            assert not ept.FORMAT.claims(handle)


class TestDeepOctree:
    """A dataset of three levels away from the origin, where the sample has two that begin at it."""

    KEYS = {
        "0-0-0-0": (0, 0, 0),
        "1-1-0-1": (1, 0, 1),
        "2-3-1-2": (3, 1, 2),
        "2-2-0-3": (2, 0, 3),
        "1-0-1-0": (0, 1, 0),
        "2-1-3-0": (1, 3, 0),
    }

    @pytest.fixture
    def dataset(self, tmp_path) -> Path:
        """One point to a node, in the middle of the cube the node covers; a cube of 80 at (100, 200, 300), span 4."""
        root, side = tmp_path / "deep", 80
        (root / "ept-data").mkdir(parents=True)
        (root / "ept-hierarchy").mkdir()
        schema = [{"name": name, "type": "float", "size": 8} for name in "XYZ"]
        for key, place in self.KEYS.items():
            cube = side / 2 ** int(key[0])
            point = np.array([100, 200, 300]) + (np.array(place) + 0.5) * cube
            (root / "ept-data" / f"{key}.bin").write_bytes(point.astype("<f8").tobytes())
        (root / "ept-hierarchy" / "0-0-0-0.json").write_text(json.dumps(dict.fromkeys(self.KEYS, 1)))
        manifest = {
            "bounds": [100, 200, 300, 180, 280, 380],
            "points": 6,
            "span": 4,
            "dataType": "binary",
            "schema": schema,
        }
        (root / "ept.json").write_text(json.dumps(manifest))
        return root

    def test_every_node_is_found(self, dataset):
        """By its place on all three axes: the children of a node are the eighths of it."""
        records = ept.EptReader(dataset).read()

        assert sorted(map(tuple, records.stack())) == [
            (120, 260, 320), (130, 270, 310), (140, 240, 340), (150, 210, 370), (160, 220, 360), (170, 230, 350),
        ]  # fmt: skip

    @pytest.mark.parametrize(
        ("box", "expected"),
        [
            ((165, 225, 175, 235), [170]),
            ((145, 205, 155, 215), [150]),
            ((125, 265, 135, 275), [130]),
            ((100, 265, 110, 275), []),
        ],
    )
    def test_a_window_finds_the_node_it_lies_in(self, dataset, box, expected):
        """And reads nothing of the others that ends up in it."""
        assert ept.EptReader(dataset).window(Window(box)).x.tolist() == expected

    @pytest.mark.parametrize(
        ("resolution", "count"), [(100, 1), (20, 1), (19.9, 3), (10, 3), (9.9, 6), (5, 6), (0.001, 6)]
    )
    def test_a_resolution_is_met_by_the_first_level_that_is_fine_enough(self, dataset, resolution, count):
        """The points of the root are 80 / 4 = 20 apart, and half that a level down."""
        assert len(ept.EptReader(dataset).window(Window(resolution=resolution))) == count

    def test_without_a_span_the_cube_is_the_spacing(self, dataset):
        """An old manifest may not have one."""
        manifest = json.loads((dataset / "ept.json").read_text())
        del manifest["span"]
        (dataset / "ept.json").write_text(json.dumps(manifest))

        assert [len(ept.EptReader(dataset).window(Window(resolution=step))) for step in (80, 40, 20)] == [1, 3, 6]


def test_a_fraction_in_a_binary_node_is_kept():
    """A dataset may store its intensity as a share of the highest."""
    schema = [{"name": name, "type": "float", "size": 4} for name in ("X", "Y", "Z", "Intensity")]
    node = np.array([1, 2, 3, 0.25], "<f4").tobytes()

    assert ept.NodeCodec.of("binary", schema).decode(node, Window(), None).column("intensity").tolist() == [0.25]


class TestManifest:
    """What is taken from it, and what it may leave out."""

    @pytest.mark.parametrize(
        ("srs", "code"),
        [
            ({"authority": "EPSG", "horizontal": "28992"}, 28992),
            ({"authority": "EPSG", "horizontal": "4326", "wkt": CRS.from_epsg(28992).to_wkt()}, 28992),
            ({"authority": "EPSG"}, None),
            ({"horizontal": "28992"}, None),
            ({}, None),
        ],
        ids=["code", "both", "no code", "no authority", "nothing"],
    )
    def test_the_crs(self, srs, code):
        """The WKT says the most, so it goes first. Half a code is none."""
        info = ept.EptInfo.from_manifest({"bounds": [0] * 6, "dataType": "binary", "srs": srs})

        assert (info.crs and info.crs.to_epsg()) == code
        assert (info.count, info.span) == (0, 0)

    @pytest.mark.parametrize(
        ("stored", "expected"),
        [({}, 4.0), ({"scale": 0.5}, 2.0), ({"offset": 10}, 14.0), ({"scale": 0.5, "offset": 10}, 12.0)],
    )
    def test_a_scale_and_an_offset_may_come_alone(self, stored, expected):
        """One that is left out changes nothing."""
        schema = [{"name": name, "type": "signed", "size": 4, **stored} for name in "XYZ"]
        node = np.array([4, 4, 4], "<i4").tobytes()

        assert ept.NodeCodec.of("binary", schema).decode(node, Window(), None).stack().tolist() == [[expected] * 3]
