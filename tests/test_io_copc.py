"""The COPC engine: header reads that touch no records, and windowed reads that really do prune the octree.

These run against a committed COPC file with a known two-level octree (see `examples/data/make_copc_sample.py`):
a root node holding every 16th point, then eight level-1 octants holding the rest. That shape is what makes the
assertions below meaningful - a mocked reader could satisfy "returns fewer points" without ever skipping a
chunk, which is the only thing a windowed read is for.
"""

from __future__ import annotations

import io
import struct
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import laspy
import numpy as np
import pytest
from pyproj import CRS

from pointclouds import PointCloud
from pointclouds.errors import UnsupportedFormatError
from pointclouds.geometry import BBox
from pointclouds.io import copc, las
from pointclouds.io.base import Window
from pointclouds.io.copc import CopcReader, CopcWriter
from pointclouds.io.las import LasReader, LasWriter
from pointclouds.records import PointRecords
from pointclouds.schema import STANDARD

#: The fixture is a 40 x 40 grid at 2 m spacing - see examples/data/make_copc_sample.py.
EXPECTED_COUNT = 1600
EXPECTED_BOUNDS = (155000.0, 463000.0, 155078.0, 463078.0)
#: Root spacing recorded in the COPC info VLR: the extent divided by the root's points-per-axis.
EXPECTED_SPACING = 7.8
#: Points in the root node (level 0) and in the eight level-1 octants.
ROOT_COUNT = 100
LEVEL_1_COUNT = 1500
#: A 20 x 20 m box on the fixture's lower-left corner, and how many of the 1600 points fall inside it.
CORNER_BBOX = (155000.0, 463000.0, 155020.0, 463020.0)
CORNER_COUNT = 121


def _count_queried_nodes(monkeypatch) -> list[int]:
    """Record how many octree nodes each query ends up reading.

    This is the measurement the whole feature rests on: a window is only worth having if it visits fewer nodes,
    not merely if it returns fewer points.

    Args:
        monkeypatch: pytest's monkeypatch fixture.

    Returns:
        A list that gains one entry, the node count, per query performed.
    """
    import laspy.copc as laspy_copc

    visited: list[int] = []
    real_loader = laspy_copc.load_octree_for_query

    def spy(*args, **kwargs):
        nodes = real_loader(*args, **kwargs)
        visited.append(len(nodes))
        return nodes

    monkeypatch.setattr(laspy_copc, "load_octree_for_query", spy)
    return visited


class TestHeader:
    """`read_header` answers from the header and the COPC info VLR alone."""

    def test_it_reports_count_bounds_crs_and_spacing(self, sample_copc):
        """The header carries the point count, the bounding box, the CRS, and the octree's root spacing."""
        info = copc.read_header(sample_copc)

        assert info.count == EXPECTED_COUNT
        assert info.bounds == pytest.approx(EXPECTED_BOUNDS)
        assert isinstance(info.crs, CRS)
        assert info.crs.to_epsg() == 28992
        assert info.spacing == pytest.approx(EXPECTED_SPACING)
        assert info.version == "1.4"
        assert info.point_format == 6  # COPC is always point format 6, 7 or 8

    def test_it_is_a_las_header_info(self, sample_copc):
        """A COPC header is a LAS header with one field added, so anything typed on the base accepts it."""
        assert isinstance(copc.read_header(sample_copc), las.LasHeaderInfo)

    def test_it_lists_the_point_format_dimensions(self, sample_copc):
        """Dimensions come from the point format, so the attribute fields are all declared."""
        dimensions = {name.lower() for name in copc.read_header(sample_copc).dimensions}

        assert {"x", "y", "z", "intensity", "classification", "return_number"} <= dimensions

    def test_it_touches_no_point_records(self, sample_copc, monkeypatch):
        """A header read must not run a query - the header-first contract the LAS engine keeps too.

        Enforced by making the query path explode: if `read_header` ever reaches for it, this fails.
        """

        def explode(*args, **kwargs):
            raise AssertionError("read_header must not query the octree")

        monkeypatch.setattr(copc.laspy.CopcReader, "query", explode)

        assert copc.read_header(sample_copc).count == EXPECTED_COUNT


class TestIsCopc:
    """`is_copc` separates an indexed cloud from a plain one without reading records."""

    def test_a_copc_file_is_recognised(self, sample_copc):
        """The fixture carries a COPC info VLR as its first VLR, so it is a COPC."""
        assert copc.is_copc(sample_copc) is True

    def test_a_plain_laz_is_not(self, sample_laz):
        """A LAZ with no octree answers False rather than raising - that is the question being asked."""
        assert copc.is_copc(sample_laz) is False

    def test_a_las_suffix_is_an_error_not_a_no(self, sample_las):
        """An uncompressed `.las` can never be COPC, so the suffix is refused instead of answered."""
        with pytest.raises(ValueError, match="COPC is always LAZ-compressed"):
            copc.is_copc(sample_las)

    def test_a_file_object_can_be_asked_too(self, sample_copc, sample_laz):
        """A handle has no suffix to judge by, so the answer has to come from the bytes."""
        assert copc.is_copc(io.BytesIO(sample_copc.read_bytes())) is True
        assert copc.is_copc(io.BytesIO(sample_laz.read_bytes())) is False


class TestBoundingBoxWindow:
    """`bbox=` reads a sub-box by pruning the octree to the chunks that overlap it."""

    def test_no_window_reads_the_whole_cloud(self, sample_copc):
        """With no argument the query spans the file: the honest default, and the expensive one."""
        arrays = copc.read_window(sample_copc)

        assert arrays["x"].size == EXPECTED_COUNT

    def test_only_points_inside_the_box_come_back(self, sample_copc):
        """Points are clipped to the box, not merely to the chunks overlapping it."""
        arrays = copc.read_window(sample_copc, bbox=CORNER_BBOX)

        xmin, ymin, xmax, ymax = CORNER_BBOX
        assert arrays["x"].size == CORNER_COUNT
        assert arrays["x"].min() >= xmin
        assert arrays["x"].max() <= xmax
        assert arrays["y"].min() >= ymin
        assert arrays["y"].max() <= ymax

    def test_it_reads_fewer_nodes_than_the_whole_file(self, sample_copc, monkeypatch):
        """The point of the feature: a corner box must visit fewer octree nodes, not just return fewer points."""
        visited = _count_queried_nodes(monkeypatch)

        copc.read_window(sample_copc)
        copc.read_window(sample_copc, bbox=CORNER_BBOX)

        whole_file, windowed = visited
        assert windowed < whole_file, f"a corner box visited {windowed} nodes, same as the {whole_file} for all"

    def test_a_box_outside_the_data_reads_nothing(self, sample_copc):
        """An empty window is empty arrays, not an error and not a missing key."""
        arrays = copc.read_window(sample_copc, bbox=(0.0, 0.0, 1.0, 1.0))

        assert arrays["x"].size == 0
        assert arrays["classification"].size == 0

    def test_the_box_is_two_dimensional(self, sample_copc):
        """A box spanning x and y keeps the file's whole z range: elevation is not a read window."""
        arrays = copc.read_window(sample_copc, bbox=EXPECTED_BOUNDS)

        assert arrays["z"].size == EXPECTED_COUNT

    def test_every_canonical_dimension_comes_back(self, sample_copc):
        """A window returns the same dimension set, dtypes and alignment as a whole-file read."""
        arrays = copc.read_window(sample_copc, bbox=CORNER_BBOX)

        assert set(arrays) == set(STANDARD), "a window is keyed by every canonical dimension"
        for name in ("x", "y", "z", "intensity", "classification", "return_number", "gps_time"):
            assert arrays[name].shape == (CORNER_COUNT,), f"{name} should be full length on point format 6"
        assert arrays["red"].size == 0, "point format 6 carries no RGB, so it is empty"
        assert arrays["x"].dtype == np.float64
        assert arrays["intensity"].dtype == np.uint16
        assert arrays["classification"].dtype == np.uint8

    def test_a_dimension_subset_is_honoured(self, sample_copc):
        """Only the requested dimensions are returned, and the names are case-insensitive."""
        arrays = copc.read_window(sample_copc, bbox=CORNER_BBOX, dimensions=("X", "Z"))

        assert set(arrays) == {"x", "z"}
        assert arrays["z"].shape == (CORNER_COUNT,)

    def test_a_degenerate_box_is_accepted(self, sample_copc):
        """A zero-width box is a point query, not an inverted box - it must not be refused.

        The fixture is a 2 m grid with a point exactly on the corner, so collapsing the box onto that corner
        selects it rather than returning nothing.
        """
        xmin, ymin, _, _ = CORNER_BBOX

        arrays = copc.read_window(sample_copc, bbox=(xmin, ymin, xmin, ymin))

        assert arrays["x"].size == 1
        assert arrays["x"][0] == pytest.approx(xmin)


class TestResolutionAndLevel:
    """`resolution=` and `level=` are the level-of-detail half of a window."""

    def test_the_root_spacing_reads_the_root_alone(self, sample_copc):
        """Asking for the spacing the root already has stops the descent there."""
        arrays = copc.read_window(sample_copc, resolution=EXPECTED_SPACING)

        assert arrays["x"].size == ROOT_COUNT

    def test_a_fine_resolution_reads_everything(self, sample_copc):
        """A resolution finer than the deepest level cannot prune, so the whole cloud comes back."""
        arrays = copc.read_window(sample_copc, resolution=0.5)

        assert arrays["x"].size == EXPECTED_COUNT

    def test_a_coarse_read_is_thinned_not_cropped(self, sample_copc):
        """The LOD claim: a coarse read covers the whole area sparsely, rather than a dense corner of it.

        The root is a regular subsample, so its own extent stays within one sample step of the file's. A cropped
        read would cover a fraction of each axis instead - a quarter, for one octant.
        """
        arrays = copc.read_window(sample_copc, resolution=EXPECTED_SPACING)

        xmin, ymin, xmax, ymax = EXPECTED_BOUNDS
        covered_x = (arrays["x"].max() - arrays["x"].min()) / (xmax - xmin)
        covered_y = (arrays["y"].max() - arrays["y"].min()) / (ymax - ymin)

        assert covered_x > 0.8, f"the coarse read spans only {covered_x:.0%} of the x extent"
        assert covered_y > 0.8, f"the coarse read spans only {covered_y:.0%} of the y extent"
        assert arrays["x"].min() == pytest.approx(xmin)
        assert arrays["y"].min() == pytest.approx(ymin)

    def test_an_exact_level_selects_only_that_level(self, sample_copc):
        """`level=` names octree levels directly, and the levels partition the cloud."""
        root = copc.read_window(sample_copc, level=0)
        deeper = copc.read_window(sample_copc, level=1)

        assert root["x"].size == ROOT_COUNT
        assert deeper["x"].size == LEVEL_1_COUNT
        assert root["x"].size + deeper["x"].size == EXPECTED_COUNT

    def test_a_level_range_is_accepted(self, sample_copc):
        """A range spanning both levels is the whole cloud."""
        arrays = copc.read_window(sample_copc, level=range(0, 2))

        assert arrays["x"].size == EXPECTED_COUNT

    def test_a_coarse_read_visits_fewer_nodes(self, sample_copc, monkeypatch):
        """Level pruning has to skip nodes, for the same reason a bounding box does."""
        visited = _count_queried_nodes(monkeypatch)

        copc.read_window(sample_copc)
        copc.read_window(sample_copc, resolution=EXPECTED_SPACING)

        whole_file, coarse = visited
        assert coarse < whole_file

    def test_a_resolution_coarser_than_the_root_still_reads_the_root(self, sample_copc):
        """There is no level above the root, so an absurdly coarse ask returns the root, never nothing.

        A caller zoomed far out should get a cheap cloud, not an empty one.
        """
        arrays = copc.read_window(sample_copc, resolution=10_000.0)

        assert arrays["x"].size == ROOT_COUNT

    def test_a_box_and_a_resolution_compose(self, sample_copc):
        """The two halves of a window are independent, so they can be asked for together."""
        arrays = copc.read_window(sample_copc, bbox=CORNER_BBOX, resolution=EXPECTED_SPACING)

        xmin, ymin, xmax, ymax = CORNER_BBOX
        assert 0 < arrays["x"].size < CORNER_COUNT
        assert arrays["x"].max() <= xmax
        assert arrays["y"].max() <= ymax


class TestRejections:
    """What the engine refuses, and whether the message sends the caller somewhere useful."""

    def test_a_plain_laz_cannot_be_windowed(self, sample_laz):
        """A file with no octree is refused by name, pointing at the whole-file read that does work."""
        with pytest.raises(ValueError, match="carries no COPC octree"):
            copc.read_window(sample_laz, bbox=CORNER_BBOX)

    def test_the_refusal_names_the_alternative(self, sample_laz):
        """The error has to say what to do instead, or it just restates the failure."""
        with pytest.raises(ValueError, match="read_file"):
            copc.read_window(sample_laz)

    def test_a_missing_file_names_the_path(self, tmp_path):
        """A missing file raises FileNotFoundError naming the path, not a laspy internal error."""
        with pytest.raises(FileNotFoundError, match="nope.laz"):
            copc.read_window(tmp_path / "nope.laz")

    def test_an_unsupported_suffix_is_refused(self, tmp_path):
        """A non-LAZ suffix is refused before laspy is given a chance to guess."""
        other = tmp_path / "cloud.ply"
        other.write_bytes(b"")

        with pytest.raises(ValueError, match="not a COPC file"):
            copc.read_window(other)

    def test_a_bbox_needs_four_values(self, sample_copc):
        """Three values is a mistake worth catching before the query runs."""
        with pytest.raises(ValueError, match="bbox must be"):
            copc.read_window(sample_copc, bbox=(1.0, 2.0, 3.0))

    def test_an_inverted_bbox_is_refused(self, sample_copc):
        """Swapped corners would silently select nothing, so they are an error instead."""
        with pytest.raises(ValueError, match="bbox is inverted"):
            copc.read_window(sample_copc, bbox=(155020.0, 463000.0, 155000.0, 463020.0))

    @pytest.mark.parametrize("resolution", [0.0, -1.0])
    def test_resolution_must_be_positive(self, sample_copc, resolution):
        """A zero or negative spacing has no meaning as a target resolution."""
        with pytest.raises(ValueError, match="resolution must be"):
            copc.read_window(sample_copc, resolution=resolution)

    def test_a_negative_level_is_refused(self, sample_copc):
        """Octree levels start at 0 at the root."""
        with pytest.raises(ValueError, match="non-negative octree level"):
            copc.read_window(sample_copc, level=-1)

    def test_resolution_and_level_are_mutually_exclusive(self, sample_copc):
        """They are two spellings of the same limit; accepting both would hide which one won."""
        with pytest.raises(ValueError, match="not both"):
            copc.read_window(sample_copc, resolution=1.0, level=1)

    def test_an_unknown_dimension_is_refused(self, sample_copc):
        """An unknown dimension fails loudly, listing what the engine does read."""
        with pytest.raises(KeyError, match="unknown standard dimension"):
            copc.read_window(sample_copc, dimensions=("X", "nosuchdim"))


class TestFileObjectSource:
    """A window can be read from an open handle, which is how a remote cloud is reached."""

    def test_a_file_object_reads_the_same_window(self, sample_copc):
        """Bytes in memory behave exactly like the path they came from."""
        handle = io.BytesIO(sample_copc.read_bytes())

        arrays = copc.read_window(handle, bbox=CORNER_BBOX)

        assert arrays["x"].size == CORNER_COUNT

    def test_the_caller_keeps_the_handle(self, sample_copc):
        """laspy would close a handle it was handed; a handle the caller opened is the caller's to close."""
        handle = io.BytesIO(sample_copc.read_bytes())

        copc.read_window(handle, bbox=CORNER_BBOX)

        assert not handle.closed

    def test_one_handle_serves_several_reads(self, sample_copc):
        """Each read rewinds, so a header read followed by a window read does not start mid-file."""
        handle = io.BytesIO(sample_copc.read_bytes())

        assert copc.read_header(handle).count == EXPECTED_COUNT
        assert copc.read_window(handle, bbox=CORNER_BBOX)["x"].size == CORNER_COUNT
        assert copc.read_header(handle).count == EXPECTED_COUNT


class TestTheFixtureItself:
    """The generator and the committed fixture have to stay in step.

    Every count asserted in this module comes from the committed file, so if `make_copc_sample.py` stops
    producing a readable COPC - a laspy change to header writing, say - that should surface here rather than
    the next time someone regenerates the fixture and finds the suite broken.
    """

    def test_the_generator_still_produces_a_readable_copc(self, tmp_path, data_dir, monkeypatch):
        """Regenerating the fixture yields a file this engine reads, with the same shape as the committed one.

        Byte equality is deliberately not asserted: laspy controls the header layout, so a patch release could
        shift bytes without breaking anything that matters here.
        """
        monkeypatch.syspath_prepend(str(data_dir))  # the generator imports its sibling make_sample
        # A plain import, not importorskip: an ImportError is exactly the laspy-internals breakage this test
        # exists to catch (the generator imports LasZipVlr and VLRList), so it must fail, not skip. Clean the
        # modules out of sys.modules afterwards so they do not leak to another test from a now-off-path dir.
        monkeypatch.delitem(sys.modules, "make_copc_sample", raising=False)
        monkeypatch.delitem(sys.modules, "make_sample", raising=False)
        import make_copc_sample

        regenerated = tmp_path / "sample.copc.laz"
        written = make_copc_sample.write(regenerated)

        assert written == EXPECTED_COUNT
        info = copc.read_header(regenerated)
        assert info.count == EXPECTED_COUNT
        assert info.bounds == pytest.approx(EXPECTED_BOUNDS)
        assert info.spacing == pytest.approx(EXPECTED_SPACING)
        assert copc.read_window(regenerated, level=0)["x"].size == ROOT_COUNT
        assert copc.read_window(regenerated, bbox=CORNER_BBOX)["x"].size == CORNER_COUNT


class TestPointCloudWindow:
    """The container surface: `PointCloud.read_window`, and `read_file` delegating to it."""

    def test_a_window_is_a_cloud_of_only_those_points(self, sample_copc):
        """The returned cloud holds the window, with the file's CRS."""
        cloud = PointCloud.read_window(sample_copc, bbox=CORNER_BBOX)

        assert cloud.count == CORNER_COUNT
        assert len(cloud) == CORNER_COUNT
        assert cloud.crs.to_epsg() == 28992

    def test_count_and_bounds_describe_the_window_not_the_file(self, sample_copc):
        """A windowed cloud carries no header, so it cannot report the file's 1600 points as its own."""
        cloud = PointCloud.read_window(sample_copc, bbox=CORNER_BBOX)

        assert cloud.count != EXPECTED_COUNT
        assert cloud.bounds == pytest.approx(CORNER_BBOX)

    def test_a_window_is_eager(self, sample_copc):
        """There is nothing left to load: the window was the read."""
        cloud = PointCloud.read_window(sample_copc, bbox=CORNER_BBOX)

        assert cloud.loaded is True
        assert cloud.source is None

    def test_every_record_array_is_reachable(self, sample_copc):
        """The attribute arrays arrive aligned with the coordinates, as on any other cloud."""
        cloud = PointCloud.read_window(sample_copc, bbox=CORNER_BBOX)

        assert cloud.intensity.shape == (CORNER_COUNT,)
        assert cloud.classification.shape == (CORNER_COUNT,)
        assert cloud.return_number.shape == (CORNER_COUNT,)
        assert cloud.to_array(("X", "Y", "Z")).shape == (CORNER_COUNT, 3)

    def test_an_empty_window_is_an_empty_cloud(self, sample_copc):
        """Zero points is a valid answer; only asking such a cloud for bounds is not."""
        cloud = PointCloud.read_window(sample_copc, bbox=(0.0, 0.0, 1.0, 1.0))

        assert cloud.count == 0
        with pytest.raises(ValueError, match="no bounds"):
            _ = cloud.bounds

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"bbox": CORNER_BBOX},
            {"resolution": EXPECTED_SPACING},
            {"level": 0},
        ],
    )
    def test_read_file_delegates_any_window_argument(self, sample_copc, kwargs):
        """`read_file(bbox=)` / `(resolution=)` / `(level=)` must land on the same path as `read_window`."""
        via_read_file = PointCloud.read_file(sample_copc, **kwargs)
        direct = PointCloud.read_window(sample_copc, **kwargs)

        assert via_read_file.count == direct.count
        assert via_read_file.loaded is True

    def test_read_file_without_a_window_is_still_header_first(self, sample_copc, monkeypatch):
        """A COPC file read with no window keeps the lazy LAS path: it is a valid LAZ, after all."""

        def explode(*args, **kwargs):
            raise AssertionError("a header-first read must not decompress records")

        monkeypatch.setattr(copc.laspy, "read", explode)

        cloud = PointCloud.read_file(sample_copc)

        assert cloud.loaded is False
        assert cloud.count == EXPECTED_COUNT


class TestBoundingBoxRobustness:
    """Inputs laspy's integer clipping would turn into silently wrong data (H1, M1)."""

    def test_an_oversized_box_clamps_to_the_file_and_returns_everything(self, sample_copc):
        """A box far larger than the data reads the whole cloud, not an empty one.

        laspy clips in scaled int32 space, which overflows for coordinates past ~2.1e7 and hands back zero
        points with only a numpy warning. A generous sentinel box is an ordinary request and must mean "all of
        it".
        """
        arrays = copc.read_window(sample_copc, bbox=(-1e9, -1e9, 1e9, 1e9))

        assert arrays["x"].size == EXPECTED_COUNT

    @pytest.mark.parametrize(
        "bbox",
        [
            (float("nan"), 0.0, 1.0, 1.0),
            (0.0, 0.0, float("inf"), 1.0),
            (float("-inf"), float("-inf"), float("inf"), float("inf")),
        ],
    )
    def test_a_non_finite_box_is_refused(self, sample_copc, bbox):
        """`nan`/`inf` corners are rejected up front, not cast to int32 garbage.

        `nan` in particular slips the inversion check (`nan > nan` is False), so without an explicit finiteness
        guard it would reach laspy and return an empty cloud in violation of the documented ValueError.
        """
        with pytest.raises(ValueError, match="finite"):
            copc.read_window(sample_copc, bbox=bbox)

    def test_points_are_clipped_exactly_to_the_box(self, sample_copc):
        """No point outside the requested box is returned, to the float edge - not laspy's scale-rounded edge.

        laspy rounds the box edges to the file's coordinate scale, so a box edge between grid lines would
        otherwise pull in a whole row up to half a scale unit outside it.
        """
        bbox = (154994.053, 462996.640, 155021.535, 463049.997)

        arrays = copc.read_window(sample_copc, bbox=bbox)

        xmin, ymin, xmax, ymax = bbox
        assert arrays["x"].size > 0
        assert arrays["x"].min() >= xmin and arrays["x"].max() <= xmax
        assert arrays["y"].min() >= ymin and arrays["y"].max() <= ymax


class TestErrorTranslation:
    """`_reader` must only relabel a genuine "not a COPC" error, never a backend or corruption failure (H2)."""

    def test_a_missing_lazrs_backend_is_not_reported_as_no_octree(self, sample_copc, monkeypatch):
        """Without lazrs, the file is still COPC - the backend is missing, so say that, don't misdirect.

        laspy raises `LazError` ("COPC support requires the 'lazrs' backend"), a `LaspyException` subclass. The
        old blanket translation turned it into "carries no COPC octree ... read it whole", a fallback that also
        fails because no lazrs means no LAZ at all.
        """
        monkeypatch.setattr(copc.laspy.copc, "lazrs", None)

        with pytest.raises(copc.laspy.errors.LazError, match="lazrs"):
            copc.read_window(sample_copc, bbox=CORNER_BBOX)

    def test_is_copc_does_not_swallow_a_backend_error(self, sample_copc, monkeypatch):
        """`is_copc` is a predicate; a missing backend must surface, not return a confidently wrong False."""
        monkeypatch.setattr(copc.laspy.copc, "lazrs", None)

        with pytest.raises(copc.laspy.errors.LazError):
            copc.is_copc(sample_copc)

    def test_a_truncated_file_is_not_reported_as_no_octree(self, sample_copc):
        """A structurally broken file re-raises laspy's read error unchanged, not a misdirecting ValueError.

        The old blanket translation turned "File is to small to be a valid LAS" into "carries no COPC octree ...
        read it whole", which would also fail. The structural error must surface as itself.
        """
        truncated = io.BytesIO(sample_copc.read_bytes()[:200])

        with pytest.raises(copc.laspy.errors.LaspyException) as excinfo:
            copc.read_window(truncated, bbox=CORNER_BBOX)

        assert "no COPC octree" not in str(excinfo.value), f"misdirecting message: {excinfo.value}"

    def test_a_genuine_non_copc_still_says_so(self, sample_laz):
        """The one case the translation is for: a valid LAZ with no octree keeps its helpful message."""
        with pytest.raises(ValueError, match="carries no COPC octree"):
            copc.read_window(sample_laz, bbox=CORNER_BBOX)


class _DuckFile:
    """A read/seek/tell object that is NOT an io.IOBase - exactly laspy's own HttpRangeStream shape."""

    def __init__(self, data: bytes) -> None:
        self._buf = io.BytesIO(data)

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._buf.seek(offset, whence)

    def tell(self) -> int:
        return self._buf.tell()


class _NonSeekable(io.RawIOBase):
    """A readable but non-seekable stream, like an uncached remote handle."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False


class TestSourceHandling:
    """Which objects count as a source, and what an unusable one says (M2, M3)."""

    def test_a_duck_typed_handle_is_accepted(self, sample_copc):
        """A read/seek/tell object works even though it is not an io.IOBase - laspy's own remote stream is one."""
        duck = _DuckFile(sample_copc.read_bytes())

        arrays = copc.read_window(duck, bbox=CORNER_BBOX)

        assert arrays["x"].size == CORNER_COUNT

    def test_a_non_source_raises_a_clear_type_error(self, sample_copc):
        """An object that is neither a path nor a file handle is named for what it is, not an fspath error."""
        with pytest.raises(TypeError, match="path or a file object"):
            copc.read_window(12345)

    def test_a_non_seekable_handle_is_refused_with_a_clear_message(self, sample_copc):
        """COPC needs random access; a non-seekable handle is told so, not left to raise UnsupportedOperation."""
        stream = _NonSeekable(sample_copc.read_bytes())

        with pytest.raises(ValueError, match="seekable"):
            copc.read_window(stream, bbox=CORNER_BBOX)


class _CountingBytesIO(io.BytesIO):
    """A BytesIO that tallies read/seek calls, to assert a path opens the file only once."""

    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.reads = 0
        self.seeks = 0

    def read(self, size: int = -1) -> bytes:
        self.reads += 1
        return super().read(size)

    def seek(self, offset: int, whence: int = 0) -> int:
        self.seeks += 1
        return super().seek(offset, whence)


class TestSingleOpen:
    """`PointCloud.read_window` must not re-open the source just to fetch the CRS (M4)."""

    def test_the_container_does_not_double_the_io(self, sample_copc):
        """Reading a window plus its CRS costs one open, not two.

        The engine-level `copc.read_window` is the single-open baseline; the container-level
        `PointCloud.read_window`, which also needs the CRS, must not re-parse the header and re-fetch the
        hierarchy a second time.
        """
        from pointclouds import PointCloud

        engine_io = _CountingBytesIO(sample_copc.read_bytes())
        copc.read_window(engine_io, bbox=CORNER_BBOX)

        container_io = _CountingBytesIO(sample_copc.read_bytes())
        cloud = PointCloud.read_window(container_io, bbox=CORNER_BBOX)

        assert cloud.crs.to_epsg() == 28992
        assert container_io.reads <= engine_io.reads, (
            f"container did {container_io.reads} reads vs the engine's {engine_io.reads} - it re-opened the file"
        )


class TestLevelResolutionValidation:
    """`level` / `resolution` must be validated up front, not leak laspy internals (M6, N1, L3)."""

    @pytest.mark.parametrize("level", [1.0, -0.5])
    def test_a_non_integer_level_is_refused(self, sample_copc, level):
        """A float level leaks `AttributeError: 'float' object has no attribute 'stop'` from laspy otherwise."""
        with pytest.raises(ValueError, match="level must be"):
            copc.read_window(sample_copc, level=level)

    def test_a_boolean_level_is_refused(self, sample_copc):
        """`True` is an int subclass that laspy would silently read as level 1 - reject it as not a level."""
        with pytest.raises(ValueError, match="level must be"):
            copc.read_window(sample_copc, level=True)

    def test_a_range_with_a_negative_start_is_refused(self, sample_copc):
        """A negative start is the same mistake as a negative int level; reject it the same way."""
        with pytest.raises(ValueError, match="level"):
            copc.read_window(sample_copc, level=range(-1, 2))

    def test_an_empty_range_is_refused(self, sample_copc):
        """An inverted/empty range selects nothing; reject it as the inverted bbox is rejected (L3)."""
        with pytest.raises(ValueError, match="empty"):
            copc.read_window(sample_copc, level=range(5, 2))

    @pytest.mark.parametrize("resolution", [float("nan"), float("inf")])
    def test_a_non_finite_resolution_is_refused(self, sample_copc, resolution):
        """`nan`/`inf` pass `resolution <= 0` and then leak a laspy/lazrs conversion error."""
        with pytest.raises(ValueError, match="resolution must be"):
            copc.read_window(sample_copc, resolution=resolution)


class TestValidationBeforeOpen:
    """Header-independent window validation must run before the source is opened (L2)."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"bbox": (1.0, 2.0, 3.0)},
            {"bbox": (float("nan"), 0.0, 1.0, 1.0)},
            {"bbox": (10.0, 10.0, 0.0, 20.0)},
            {"resolution": -5.0},
            {"resolution": float("inf")},
            {"level": 1.0},
            {"level": range(5, 2)},
            {"resolution": 1.0, "level": 1},
            {"dimensions": ("nosuchdim",)},
        ],
    )
    def test_a_bad_argument_is_rejected_without_a_single_read(self, sample_copc, kwargs):
        """An invalid window pays no I/O - on a remote handle the open is the round-trip worth avoiding."""
        counting = _CountingBytesIO(sample_copc.read_bytes())

        with pytest.raises((ValueError, KeyError)):
            copc.read_window(counting, **kwargs)

        assert counting.reads == 0, f"{kwargs} opened the file ({counting.reads} reads) before rejecting"
        assert counting.seeks == 0, f"{kwargs} seeked the file before rejecting"


class TestInclusiveEdges:
    """The bbox edges are inclusive; adjacent tiles share their boundary column (M1, documented behaviour)."""

    def test_two_adjacent_windows_both_include_the_shared_edge(self, sample_copc):
        """A point on a shared edge is returned by both neighbours - the docstring now states this, not the
        opposite. A caller tiling the plane must use half-open boxes itself.
        """
        left = copc.read_window(sample_copc, bbox=(155000.0, 463000.0, 155020.0, 463078.0))
        right = copc.read_window(sample_copc, bbox=(155020.0, 463000.0, 155078.0, 463078.0))

        on_edge_left = (left["x"] == 155020.0).sum()
        on_edge_right = (right["x"] == 155020.0).sum()
        assert on_edge_left > 0 and on_edge_right > 0, "the shared edge should appear in both windows"
        assert on_edge_left == on_edge_right, "both windows should see the same shared-edge column"


class TestExtraDimensions:
    """A COPC window carries `ExtraBytes` dimensions, as a whole read does."""

    class _Reader:
        """An open reader whose query returns points of a format with one extra dimension.

        No committed COPC sample carries an extra dimension and laspy cannot write one, so the reader is stood in
        for. What it returns is the type a real query returns, a `ScaleAwarePointRecord`, and the dimension is set
        by its stored spelling: assigning `las.amplitude` would only add a plain Python attribute.
        """

        def __init__(self):
            header = laspy.LasHeader(version="1.4", point_format=6)
            header.add_extra_dim(laspy.ExtraBytesParams(name="Amplitude", type="f4"))
            las = laspy.LasData(header)
            las.x, las.y, las.z = np.arange(4.0), np.zeros(4), np.zeros(4)
            las["Amplitude"] = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float32)
            las.header.update(las.points)
            self.points, self.header = las.points, las.header
            self.copc_info = SimpleNamespace(spacing=1.0)

        def query(self, **kwargs):
            """Return every point, whatever is asked."""
            return self.points

    def _read(self, monkeypatch, window: Window):
        """Read a window from the stand-in reader, as if it had been opened from a file."""
        monkeypatch.setattr(CopcReader, "_open", lambda reader: nullcontext(self._Reader()))
        return CopcReader("extras.copc.laz").window(window)

    def test_a_window_without_a_dimension_list_carries_the_extras(self, monkeypatch):
        """The extra comes along, clipped in step with the coordinates."""
        records = self._read(monkeypatch, Window((1.0, -1.0, 2.0, 1.0)))

        assert records.x.tolist() == [1.0, 2.0]
        assert records.column("amplitude").tolist() == [1.5, 2.5]

    def test_a_dimension_list_leaves_the_extras_out(self, monkeypatch):
        """Naming dimensions reads exactly those."""
        records = self._read(monkeypatch, Window(dimensions=("intensity",)))

        assert records.names == ("x", "y", "z", "intensity")


class TestOneOpen:
    """What a windowed read costs, which on a remote source is what it is about."""

    @pytest.fixture
    def opened(self, monkeypatch) -> list:
        """The sources opened, one entry each time."""
        sources, real = [], CopcReader._open

        def spy(reader):
            sources.append(reader.source)
            return real(reader)

        monkeypatch.setattr(CopcReader, "_open", spy)
        return sources

    def test_a_window_with_its_crs_and_encoding_is_one_open(self, sample_copc, opened):
        """The header is parsed on the way, and kept."""
        reader = CopcReader(sample_copc)

        window = reader.window(Window((155000, 463000, 155020, 463020)))

        assert window.crs.to_epsg() == 28992
        assert reader.header.count == EXPECTED_COUNT
        assert reader.encoding.scales == (0.01, 0.01, 0.01)
        assert opened == [sample_copc]

    def test_a_malformed_window_opens_nothing(self, sample_copc, opened):
        """It is refused before there is a reader to give it to."""
        with pytest.raises(ValueError, match="bbox is inverted"):
            copc.read_window(sample_copc, bbox=(1, 0, 0, 1))
        with pytest.raises(ValueError, match="non-negative octree level"):
            copc.read_window(sample_copc, level=-1)
        assert opened == []

    def test_a_file_object_is_rewound_and_left_open(self, sample_copc):
        """Two windows out of one handle, which the caller closes."""
        with open(sample_copc, "rb") as handle:
            reader = CopcReader(handle)
            first = reader.window(Window(level=0))
            handle.seek(17)
            again = reader.window(Window(level=0))

            assert not handle.closed
        assert first.x.tolist() == again.x.tolist()
        assert len(first) > 0


class TestWholeRead:
    """A COPC file is a LAZ file, so what reads a LAZ file reads all of it."""

    def test_the_whole_file_holds_the_points_of_a_window_without_limits(self, sample_copc):
        """In another order: the octree is walked by level, the file by position."""
        whole = las.LasReader(sample_copc).read()
        window = CopcReader(sample_copc).read()

        assert len(whole) == EXPECTED_COUNT
        np.testing.assert_array_equal(np.sort(whole.to_structured()), np.sort(window.to_structured()))

    def test_it_streams(self, sample_copc):
        """And in chunks as well."""
        assert [len(chunk) for chunk in PointCloud.iter_chunks(sample_copc, 700)] == [700, 700, 200]


@pytest.fixture(scope="module")
def slope() -> PointRecords:
    """A slope of 20,000 points with a clump in a corner, and an attribute of every kind."""
    rng = np.random.default_rng(8)
    x, y = rng.uniform(0, 400, (2, 20_000))
    x[:5000], y[:5000] = x[:5000] / 50, y[:5000] / 50
    given = {
        "intensity": np.arange(20_000),
        "gps_time": rng.uniform(100, 200, 20_000),
        "red": rng.integers(0, 65_536, 20_000),
        "amplitude": rng.uniform(0, 1, 20_000),
        "normal": rng.uniform(-1, 1, (20_000, 3)).astype(np.float32),
    }
    return PointRecords(x + 155_000, y + 463_000, 0.1 * x - 40, given, crs="EPSG:28992")


@pytest.fixture(scope="module")
def slope_path(slope, tmp_path_factory) -> Path:
    """It, written."""
    return CopcWriter().write(slope, tmp_path_factory.mktemp("written") / "slope.copc.laz")


class TestWriter:
    """`CopcWriter` writes a file that is read by window, by level and whole."""

    @staticmethod
    def _sorted(records: PointRecords) -> np.ndarray:
        """The rows in the order the points had before they were written."""
        rows = records.to_structured()
        return rows[np.argsort(rows["intensity"])]

    def test_any_laz_reader_reads_all_of_it(self, slope, slope_path):
        """Every point with every attribute, as a plain LAZ file would have held them."""
        plain = LasReader(LasWriter().write(slope, slope_path.with_name("plain.laz"))).read()

        assert copc.is_copc(slope_path)
        np.testing.assert_array_equal(self._sorted(LasReader(slope_path).read()), plain.to_structured())
        np.testing.assert_array_equal(self._sorted(CopcReader(slope_path).read()), plain.to_structured())

    def test_a_window_holds_what_a_filter_would_leave(self, slope, slope_path):
        """For boxes with corners on points, between them, and on the planes between the nodes."""
        reader, whole = CopcReader(slope_path), LasReader(slope_path).read()
        with reader._open() as opened:
            low, side = opened.copc_info.center - opened.copc_info.halfsize, 2 * opened.copc_info.halfsize
        rng = np.random.default_rng(1)
        for number in range(60):
            if number % 3 == 0:
                corners = whole.stack(("x", "y"))[rng.integers(0, len(whole), 2)]
            elif number % 3 == 1:
                corners = low[:2] + side * rng.integers(0, 33, (2, 2)) / 32
            else:
                corners = (155_000, 463_000) + rng.uniform(-10, 410, (2, 2))
            box = BBox(*corners.min(axis=0), *corners.max(axis=0))

            window = reader.window(Window(box))

            np.testing.assert_array_equal(
                self._sorted(window), self._sorted(whole.take(box.contains(whole.x, whole.y)))
            )

    def test_the_levels_add_up_to_the_whole(self, slope_path):
        """Each of them is a further part of it, the first an even view of the extent."""
        reader = CopcReader(slope_path)
        levels = [reader.window(Window(level=level)) for level in range(8)]

        assert sum(map(len, levels)) == 20_000
        assert np.ptp(levels[0].x) > 395
        assert len(reader.window(Window(resolution=reader.header.spacing))) == len(levels[0])

    def test_the_header_says_what_is_in_it(self, slope, slope_path):
        """Count, extent and CRS, and the times in the block of the format."""
        header = CopcReader(slope_path).header

        assert (header.count, header.crs.to_epsg(), header.point_format) == (20_000, 28992, 7)
        extent = slope.stack(("x", "y"))
        assert header.bounds == pytest.approx((*extent.min(axis=0), *extent.max(axis=0)), abs=0.01)
        with CopcReader(slope_path)._open() as opened:
            times = slope.column("gps_time")
            assert (opened.copc_info.gps_min, opened.copc_info.gps_max) == (times.min(), times.max())

    def test_the_index_describes_the_chunks(self, slope_path):
        """They lie one behind the other, and the last ends where the table of chunks begins."""
        with CopcReader(slope_path)._open() as opened:
            opened.query(level=range(20))
            entries = sorted(opened.root_page.entries.values(), key=lambda entry: entry.offset)
            start = opened.header.offset_to_point_data

        (table,) = struct.unpack_from("<q", slope_path.read_bytes(), start)
        ends = [entry.offset + entry.byte_size for entry in entries]
        assert [start + 8, *ends] == [*(entry.offset for entry in entries), table]
        assert sum(entry.point_count for entry in entries) == 20_000

    def test_only_the_nodes_of_a_window_are_read(self, slope_path, monkeypatch):
        """Which is what the file is for."""
        reader, nodes_visited = CopcReader(slope_path), _count_queried_nodes(monkeypatch)
        reader.window(Window())
        reader.window(Window((155_390, 463_390, 155_400, 463_400)))

        assert nodes_visited[1] < nodes_visited[0] / 4

    @pytest.mark.parametrize("count", [0, 1, 2])
    def test_hardly_any_points(self, tmp_path, count):
        """A file with none is valid, and has nothing in any window."""
        few = PointRecords(np.arange(count) + 5e5, np.zeros(count), np.zeros(count), {"intensity": np.arange(count)})
        reader = CopcReader(CopcWriter().write(few, tmp_path / "few.copc.laz"))

        assert reader.header.count == len(reader.read()) == count
        assert reader.window(Window((5e5, 0, 5e5, 0))).x.tolist() == [5e5][:count]
        assert len(LasReader(reader.source).read()) == count

    def test_a_cloud_is_written_as_copc_by_its_name(self, sample_las, tmp_path):
        """It used to become a LAZ file without an octree, under the name of one with. `.laz` still is one."""
        cloud = PointCloud.read_file(sample_las)

        assert copc.is_copc(cloud.to_file(tmp_path / "tile.COPC.laz"))
        assert not copc.is_copc(cloud.to_file(tmp_path / "tile.laz"))
        window = PointCloud.read_window(tmp_path / "tile.COPC.laz", bbox=cloud.bounds)
        assert np.sort(window.x).tolist() == np.sort(cloud.x).tolist(), "and keeps the precision of its source"

    def test_what_cannot_be_written_leaves_the_file_that_was_there(self, slope, tmp_path):
        """A point without a place, and a name that cannot be that of a COPC file."""
        path = CopcWriter().write(slope.take(slice(5)), tmp_path / "keep.copc.laz")
        nowhere = slope.with_coordinates(np.full(len(slope), np.nan), slope.y, slope.z)
        writer = CopcWriter()

        with pytest.raises(ValueError, match="no finite place"):
            writer.write(nowhere, path)
        with pytest.raises(UnsupportedFormatError, match="'keep.las' is not a COPC file"):
            writer.write(slope, tmp_path / "keep.las")
        with pytest.raises(TypeError, match=r"no option\(s\) \['level'\]; it takes \['offsets', 'scales'\]"):
            writer.write(slope, path, level=3)
        assert [file.name for file in tmp_path.iterdir()] == ["keep.copc.laz"]
        assert CopcReader(path).header.count == 5
