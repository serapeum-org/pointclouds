"""Many files as one cloud. What the merged files give is the oracle for everything a catalog does in parts."""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from pyproj import CRS

from pointclouds import Catalog, PointCloud
from pointclouds.classify.ground import PmfGroundClassifier
from pointclouds.io.copc import is_copc
from pointclouds.io.ept import EptReader
from pointclouds.io.las import LasEncoding, LasReader
from pointclouds.ops.clip import InBBox
from pointclouds.ops.decimate import VoxelSample
from pointclouds.ops.filter import AttributeIn, AttributeRange
from pointclouds.ops.grid import Gridder
from pointclouds.ops.outliers import RadiusOutlier
from pointclouds.ops.pipeline import Pipeline
from pointclouds.ops.reproject import Reprojection
from pointclouds.records import PointRecords

GROUND = Pipeline((AttributeIn("classification", 2), AttributeRange("z", -50, 12)))
SPARSE = ~RadiusOutlier(radius=1.5, min_neighbours=3)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Four tiles of 100 x 100 with 12,000 points, one of each kind of file, on a rough slope with a few high points.

    A tenth of the points lie within a metre of a border, where work in parts goes wrong first.
    """
    path, rng = tmp_path_factory.mktemp("survey"), np.random.default_rng(12)
    x, y = rng.uniform(0, 200, (2, 12_000))
    x[:600], y[600:1200] = rng.uniform(99, 101, 600), rng.uniform(99, 101, 600)
    x[:4], y[:4] = [0, 200, 100, 100], [0, 200, 100, 50]
    x, y = np.round(x, 2) + 155_000, np.round(y, 2) + 463_000
    z = 0.05 * (x - 155_000) + rng.uniform(0, 0.3, 12_000) + np.where(rng.random(12_000) < 0.02, 8, 0)
    whole = PointCloud(
        x, y, z, crs=28992, intensity=np.arange(12_000), classification=np.where(rng.random(12_000) < 0.7, 2, 5)
    )
    east, north = x >= 155_100, y >= 463_100
    for name, inside in {
        "a.las": ~east & ~north, "b.laz": east & ~north, "c.copc.laz": ~east & north, "d.laz": east & north
    }.items():  # fmt: skip
        whole.select(inside).to_file(path / name)
    return path


@pytest.fixture
def catalog(folder) -> Catalog:
    """The four of them."""
    return Catalog.from_directory(folder)


@pytest.fixture(scope="module")
def merged(folder) -> PointRecords:
    """All points in memory, in the order of the files."""
    return PointCloud.merge([PointCloud.read_file(path) for path in sorted(folder.glob("*.la[sz]"))]).records


def rows(records: PointRecords) -> np.ndarray:
    """Return the points in an order that does not depend on how they were read."""
    array = records.to_structured()
    return array[np.argsort(array["intensity"])]


class TestFromTheHeaders:
    """What a catalog knows without reading a point."""

    def test_the_files_as_one(self, folder, merged, monkeypatch):
        """Count, extent and CRS, with reading made impossible."""
        monkeypatch.setattr(LasReader, "read", lambda *args: pytest.fail("no point is needed"))
        catalog = Catalog.from_directory(folder)

        assert (len(catalog), catalog.count, catalog.crs.to_epsg()) == (4, 12_000, 28992)
        assert tuple(catalog.bounds) == pytest.approx((155_000, 463_000, 155_200, 463_200), abs=0.01)
        assert repr(catalog) == "Catalog(files=4, count=12000, crs='EPSG:28992')"

    def test_a_file_without_points_does_not_count(self, folder, tmp_path):
        """Its extent would be a point at the origin."""
        empty = PointCloud.read_file(folder / "a.las").filter(classification=99).to_file(tmp_path / "empty.laz")

        catalog = Catalog([empty, folder / "a.las"])

        assert catalog.bounds.xmin == pytest.approx(155_000)
        assert catalog.read().count == catalog.count
        assert Catalog([empty]).count == 0
        with pytest.raises(ValueError, match="without points has no bounds"):
            _ = Catalog([empty]).bounds

    def test_files_in_two_systems_are_refused(self, folder, tmp_path):
        """By name, before anything is read."""
        other = PointCloud(np.zeros(1), np.zeros(1), np.zeros(1), crs=4326).to_file(tmp_path / "other.laz")
        bare = PointCloud(np.zeros(1), np.zeros(1), np.zeros(1)).to_file(tmp_path / "bare.laz")

        with pytest.raises(ValueError, match=r"not in one CRS: .*a.las is in EPSG:28992 and .*other.laz in EPSG:4326"):
            Catalog([folder / "a.las", other])
        with pytest.raises(ValueError, match="bare.laz in no CRS it names"):
            Catalog([folder / "a.las", bare])

    def test_a_format_that_does_not_say_where_its_points_are(self, tmp_path):
        """A catalog could only find out by reading all of it."""
        path = PointCloud(np.zeros(1), np.zeros(1), np.zeros(1)).to_file(tmp_path / "a.ply")

        with pytest.raises(ValueError, match="a.ply does not say where its points are .* write it as LAZ or COPC"):
            Catalog([path])

    def test_a_directory_with_nothing_in_it(self, tmp_path):
        """Is more likely a mistake than a survey."""
        with pytest.raises(FileNotFoundError, match="no file in .* matches"):
            Catalog.from_directory(tmp_path)

    def test_no_files_at_all(self):
        """Nothing to say, nothing to write."""
        nothing = Catalog([])

        assert (len(nothing), nothing.count, nothing.crs, list(nothing.tiles(10))) == (0, 0, None, [])
        with pytest.raises(ValueError, match="nothing to write"):
            nothing.to_file("out.laz")


class TestReading:
    """Parts of the whole, whichever file they are in."""

    def test_everything(self, catalog, merged):
        """In the order of the files."""
        np.testing.assert_array_equal(catalog.read().to_structured(), merged.to_structured())

    @pytest.mark.parametrize(
        "box", [(155_095, 463_095, 155_105, 463_105), (155_100, 463_000, 155_100, 463_200), (0, 0, 1e7, 1e7)]
    )
    def test_a_window_across_files(self, catalog, merged, box):
        """Around the corner where four of them meet, along a border, and all of it."""
        window = catalog.window(box)

        np.testing.assert_array_equal(rows(window.records), rows(InBBox(box).apply(merged)))
        assert window.crs.to_epsg() == 28992

    def test_a_window_with_nothing_in_it(self, catalog):
        """Has the columns of any other."""
        window = catalog.window((0, 0, 1, 1))

        assert (window.count, window.dimensions) == (0, catalog.read().dimensions)
        assert window.crs == catalog.crs == CRS.from_epsg(28992)

    def test_a_window_beside_everything_reads_one_point(self, catalog, monkeypatch):
        """That is enough to know the columns. The file may be too large to be in memory."""
        asked, chunks = [], LasReader.iter_chunks
        monkeypatch.setattr(LasReader, "read", lambda *_: pytest.fail("read the whole file"))
        monkeypatch.setattr(
            LasReader, "iter_chunks", lambda self, size, *rest: asked.append(size) or chunks(self, size, *rest)
        )

        assert catalog.window((0, 0, 1, 1)).count == 0
        assert asked == [1]

    def test_only_some_attributes(self, folder, merged):
        """Which also joins files that do not have the same ones."""
        catalog = Catalog.from_directory(folder, dimensions=("Classification",))

        assert catalog.read().dimensions == ("X", "Y", "Z", "classification")
        assert catalog.window((155_000, 463_000, 155_200, 463_200)).dimensions == ("X", "Y", "Z", "classification")
        assert next(iter(catalog.apply(GROUND))).names == ("x", "y", "z", "classification")

    def test_a_coarse_view_takes_an_index(self, folder, sample_copc, sample_ept):
        """COPC and EPT have one, a plain LAZ file has not."""
        indexed = Catalog([sample_copc, EptReader(sample_ept)])

        assert indexed.window(indexed.bounds, resolution=50).count == 200
        plain = Catalog.from_directory(folder)
        with pytest.raises(ValueError, match="a.las has no index"):
            plain.window((155_000, 463_000, 155_200, 463_200), resolution=5)


class TestTiles:
    """Squares over all files."""

    @pytest.mark.parametrize("size", [200, 100, 37.5, 1000])
    def test_every_point_is_in_one_square(self, catalog, merged, size):
        """Also those on the lines between them, which run through points here."""
        tiles = list(catalog.tiles(size, buffer=2))

        own = PointRecords.concatenate([tile.records.take(tile.owned) for tile in tiles])
        np.testing.assert_array_equal(rows(own), rows(merged))
        for tile in tiles:
            box = tile.core
            around = InBBox((box.xmin - 2, box.ymin - 2, box.xmax + 2, box.ymax + 2)).apply(merged)
            assert len(around) == len(tile.records), "and its rim is complete"

    def test_nothing_is_read_before_it_is_asked_for(self, catalog, monkeypatch):
        """So a tile can be sent to another process."""
        monkeypatch.setattr(LasReader, "iter_chunks", lambda *args: pytest.fail("nobody asked"))

        assert len([tile.core for tile in catalog.tiles(100)]) == 4

    def test_squares_where_no_file_is_are_left_out(self, tmp_path):
        """A survey need not be a rectangle."""
        paths = [
            PointCloud(np.array([x, x + 1.0]), np.array([0.0, 1.0]), np.zeros(2)).to_file(tmp_path / f"{x}.laz")
            for x in (0, 95)
        ]

        assert [tile.core.xmin for tile in Catalog(paths).tiles(10)] == [0, 90]

    @pytest.mark.parametrize(
        ("size", "buffer", "message"),
        [(0, 0, "size must be"), (-5, 0, "size must be"), (np.nan, 0, "size must be"), (5, -1, "buffer must be")],
    )
    def test_squares_of_no_size_are_refused(self, catalog, size, buffer, message):
        """At once, and not when the first is asked for."""
        with pytest.raises(ValueError, match=message):
            catalog.tiles(size, buffer=buffer)
        with pytest.raises(ValueError, match="size must be"):
            catalog.apply(SPARSE, tile_size=0)

    def test_a_single_point(self, tmp_path):
        """Has no extent, and is in a square all the same."""
        path = PointCloud(np.array([5.0]), np.array([7.0]), np.zeros(1)).to_file(tmp_path / "one.laz")

        assert [tile.owned.tolist() for tile in Catalog([path]).tiles(10)] == [[True]]


class TestApply:
    """An operation in parts gives what it gives for the merged cloud."""

    @pytest.mark.parametrize(
        "operation",
        [GROUND, SPARSE, PmfGroundClassifier(cell_size=2.0), Pipeline((GROUND, SPARSE)), Reprojection(4326)],
        ids=["each point by itself", "its neighbours", "a neighbourhood grid", "both in turn", "another crs"],
    )
    def test_the_same_points_in_the_same_order(self, catalog, merged, operation):
        """To the last bit, including at the borders between the files and at the outer edge."""
        together = PointRecords.concatenate(list(catalog.apply(operation)))

        np.testing.assert_array_equal(together.to_structured(), operation.apply(merged).to_structured())
        assert together.crs == operation.apply(merged).crs

    def test_a_survey_that_is_no_rectangle(self, tmp_path):
        """Three tiles in an L, on a slope. What lies in the empty corner of their extent must not matter."""
        rng, classifier = np.random.default_rng(2), PmfGroundClassifier(max_window=17.0, slope=0.1)
        for name, east, north in (("a", 0, 0), ("b", 60, 0), ("c", 0, 60)):
            x, y = rng.uniform(0, 60, (2, 14_400)) + [[east], [north]]
            z = 0.4 * x + 0.3 * y + np.where((abs(x - 57) < 5) & (abs(y - 57) < 5), 6, 0)
            PointCloud(x, y, z, intensity=np.arange(14_400)).to_file(tmp_path / f"{name}.laz")
        catalog = Catalog.from_directory(tmp_path)

        whole = classifier.apply(catalog.read().records).column("classification")

        for options in ({}, {"tile_size": 47}):
            parts = PointRecords.concatenate(list(catalog.apply(classifier, **options)))
            order, expected = np.lexsort(parts.stack().T), np.lexsort(catalog.read().records.stack().T)
            np.testing.assert_array_equal(parts.column("classification")[order], whole[expected])

    def test_the_rim_is_what_makes_it_so(self, catalog, merged, folder):
        """File by file without one, points at a border lose neighbours and are dropped."""
        alone = sum(len(SPARSE.apply(PointCloud.read_file(path).records)) for path in folder.glob("*.la[sz]"))

        assert alone < len(SPARSE.apply(merged))

    @pytest.mark.parametrize("size", [100, 37.5])
    def test_in_squares(self, catalog, merged, size):
        """The same points, square by square."""
        parts = list(catalog.apply(SPARSE, tile_size=size))

        np.testing.assert_array_equal(rows(PointRecords.concatenate(parts)), rows(SPARSE.apply(merged)))
        assert len(parts) > 3

    def test_a_square_without_points_of_its_own_gives_nothing(self, tmp_path):
        """Two points far apart, in a wide grid."""
        path = PointCloud(np.array([0.0, 100.0]), np.zeros(2), np.zeros(2)).to_file(tmp_path / "two.laz")

        assert [part.x.tolist() for part in Catalog([path]).apply(RadiusOutlier(1.0), tile_size=10)] == [[0.0], [100.0]]

    def test_what_needs_the_whole_cloud_is_refused(self, catalog):
        """At once, and not when the first part is asked for. In memory it can be done."""
        with pytest.raises(ValueError, match="sample.voxel has to see the whole cloud.*catalog.read"):
            catalog.apply(VoxelSample(1.0))
        assert catalog.read().apply(VoxelSample(10.0)).count < 12_000

    def test_a_file_without_points_is_no_obstacle(self, folder, tmp_path, merged):
        """First in line, where it decides what the result looks like."""
        empty = PointCloud.read_file(folder / "a.las").filter(classification=99).to_file(tmp_path / "0.laz")
        catalog = Catalog([empty, *sorted(folder.glob("*.la[sz]"))])

        for operation in (GROUND, SPARSE):
            together = PointRecords.concatenate(list(catalog.apply(operation)))
            np.testing.assert_array_equal(together.to_structured(), operation.apply(merged).to_structured())

    @pytest.mark.parametrize("place", [0, 3], ids=["first", "last"])
    @pytest.mark.parametrize("options", [{}, {"tile_size": 60}], ids=["files", "squares"])
    def test_a_file_without_points_still_has_a_crs(self, folder, tmp_path, place, options):
        """The parts go into one grid only when all of them are in one system."""
        files = sorted(folder.glob("*.la[sz]"))
        files.insert(place, PointCloud.read_file(files[0]).filter(classification=99).to_file(tmp_path / "0.laz"))
        catalog = Catalog(files)

        surface = catalog.to_grid(cell_size=10, operation=SPARSE, **options)

        assert surface.crs == catalog.crs
        expected = Catalog.from_directory(folder).read().apply(SPARSE).to_grid(cell_size=10, bounds=catalog.bounds)
        np.testing.assert_allclose(surface.array, expected.array)


class TestElsewhere:
    """The work done by an executor."""

    @pytest.mark.parametrize("options", [{}, {"tile_size": 60}], ids=["files", "squares"])
    @pytest.mark.parametrize("operation", [GROUND, SPARSE], ids=["point", "local"])
    def test_part_for_part_the_same(self, catalog, operation, options):
        """And in the same order, whichever is done first."""
        with ThreadPoolExecutor(3) as pool:
            elsewhere = list(catalog.apply(operation, executor=pool, **options))
        here = list(catalog.apply(operation, **options))

        assert len(elsewhere) == len(here)
        for one, other in zip(elsewhere, here, strict=True):
            np.testing.assert_array_equal(one.to_structured(), other.to_structured())

    def test_in_other_processes(self, catalog, merged):
        """Where everything has to be sent, there and back."""
        with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool:
            together = PointRecords.concatenate(list(catalog.apply(Pipeline((GROUND, SPARSE)), executor=pool)))

        expected = Pipeline((GROUND, SPARSE)).apply(merged)
        np.testing.assert_array_equal(together.to_structured(), expected.to_structured())

    def test_a_pool_that_forks_is_refused(self, catalog):
        """It is what Linux has by default before Python 3.14, and it hung once the parent had read a LAZ file.

        Windows cannot make one, so a pool that says it is one stands in for it.
        """
        with ThreadPoolExecutor(1) as pool:
            pool._mp_context = SimpleNamespace(get_start_method=lambda: "fork")

            with pytest.raises(ValueError, match="process pool that forks can wait forever.*get_context\\('spawn'\\)"):
                catalog.apply(GROUND, executor=pool)

    @pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="this system cannot fork")
    def test_a_real_pool_that_forks_is_refused(self, catalog):
        """Before it has started a process, so nothing waits here either."""
        pool = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("fork"))

        with pool, pytest.raises(ValueError, match="process pool that forks can wait forever"):
            catalog.apply(GROUND, executor=pool)

    def test_no_more_is_handed_out_than_is_taken(self, catalog, monkeypatch):
        """Results would pile up otherwise. What was not taken is called off."""
        monkeypatch.setattr("pointclouds.catalog.os.cpu_count", lambda: 1)
        handed_out = []

        class Counting(ThreadPoolExecutor):
            def submit(self, *args, **kwargs):
                handed_out.append(args)
                return super().submit(*args, **kwargs)

        with Counting(1) as pool:
            parts = catalog.apply(GROUND, executor=pool)
            assert handed_out == []
            next(parts)
            assert len(handed_out) == 2
            parts.close()

        assert len(handed_out) == 2


class TestToFile:
    """All of it in one file."""

    def test_the_merged_cloud(self, catalog, merged, tmp_path):
        """On the grid the files have in common, so no digit is lost."""
        path = catalog.to_file(tmp_path / "all.laz")

        np.testing.assert_allclose(LasReader(path).read().stack(), merged.stack(), rtol=0, atol=1e-9)
        assert LasReader(path).header.scales == (0.01, 0.01, 0.01)

    def test_what_an_operation_leaves(self, catalog, merged, tmp_path):
        """Written while it is worked out."""
        path = catalog.to_file(tmp_path / "ground.laz", GROUND)

        assert LasReader(path).read().column("intensity").tolist() == GROUND.apply(merged).column("intensity").tolist()

    @pytest.mark.parametrize("operation", [AttributeIn("classification", 2), InBBox((500_050, 0, 1e6, 1e7)), None])
    def test_a_first_part_with_nothing_left(self, tmp_path, operation):
        """It has no place to number the points from, and 0 is out of reach of a northing in millimetres.

        Two tiles in UTM, of which the first has no ground, lies outside the box, or has no points to begin with.
        """
        for name, start, code in (("a", 500_000, 5), ("b", 500_100, 2)):
            x = start + np.arange(10) * 0.123
            tile = PointCloud(x, np.full(10, 5_612_000.125), np.zeros(10), crs=32632, classification=np.full(10, code))
            kept = tile if operation is not None or code == 2 else tile.filter(classification=2)
            kept.to_file(tmp_path / f"{name}.laz", scales=(0.001,) * 3)

        path = Catalog.from_directory(tmp_path).to_file(tmp_path / "out.las", operation)

        assert LasReader(path).header.scales == (0.001,) * 3
        np.testing.assert_allclose(LasReader(path).read().x, 500_100 + np.arange(10) * 0.123, rtol=0, atol=1e-9)

    def test_nothing_left_at_all(self, catalog, tmp_path):
        """Is a file with no points, and the columns there would have been."""
        path = catalog.to_file(tmp_path / "none.laz", AttributeIn("classification", 99))

        assert PointCloud.read_file(path).count == 0
        assert PointCloud.read_file(path).dimensions == catalog.read().dimensions

    def test_in_another_crs(self, catalog, tmp_path):
        """The step is then one for degrees."""
        path = catalog.to_file(tmp_path / "degrees.laz", Reprojection(4326))

        header = LasReader(path).header
        assert (header.count, header.crs.to_epsg(), header.scales) == (12_000, 4326, (1e-7, 1e-7, 0.01))
        assert header.bounds[0] == pytest.approx(5.387, abs=0.01)

    def test_files_that_do_not_say_how_they_are_stored(self, sample_ept, tmp_path):
        """The nodes of the sample do, but its manifest does not. In degrees the step is still one for degrees."""
        catalog = Catalog([sample_ept])

        plain, moved = catalog.to_file(tmp_path / "a.laz"), catalog.to_file(tmp_path / "b.laz", Reprojection(4326))

        assert LasReader(plain).header.scales == (0.01, 0.01, 0.01)
        assert LasReader(moved).header.scales == (1e-7, 1e-7, 0.01)

    def test_as_one_copc_file(self, catalog, merged, tmp_path):
        """Which cannot be written in parts, and must not become a plain LAZ file under that name."""
        path = catalog.to_file(tmp_path / "all.copc.laz", GROUND, scales=(0.001, 0.001, 0.001))

        assert is_copc(path)
        assert LasReader(path).header.scales == (0.001,) * 3
        np.testing.assert_array_equal(
            rows(LasReader(path).read())["intensity"], rows(GROUND.apply(merged))["intensity"]
        )

    def test_over_one_of_its_own_files(self, tmp_path):
        """It is read to the end before it is replaced."""
        for name in ("a", "b"):
            PointCloud(np.arange(5.0), np.zeros(5), np.zeros(5)).to_file(tmp_path / f"{name}.laz")

        Catalog.from_directory(tmp_path).to_file(tmp_path / "a.laz")

        assert PointCloud.read_file(tmp_path / "a.laz").count == 10

    def test_the_finest_step_of_the_files(self, folder, tmp_path):
        """Two surveys, one in centimetres and one in millimetres."""
        fine = PointCloud.read_file(folder / "a.las").to_file(tmp_path / "fine.laz", scales=(0.001,) * 3)

        catalog = Catalog([folder / "b.laz", fine])

        assert catalog.read()._encoding == LasEncoding((0.001,) * 3)

    @pytest.mark.parametrize("name", ["none.laz", "none.copc.laz", "none.ply"])
    def test_nothing_left_is_still_somewhere(self, catalog, tmp_path, name):
        """A file without points says which system it is in, whatever the format."""
        path = catalog.to_file(tmp_path / name, AttributeIn("classification", 99))

        back = PointCloud.read_file(path)
        assert (back.count, back.crs) == (0, catalog.crs)


class TestToGrid:
    """One surface over all files."""

    @pytest.mark.parametrize("aggregate", ["min", "max", "count", "mean"])
    def test_the_grid_of_the_merged_cloud(self, catalog, merged, aggregate):
        """Of the ground only. A mean is a sum in another order."""
        surface = catalog.to_grid(cell_size=5.0, aggregate=aggregate, operation=GROUND, bounds=catalog.bounds)
        whole = PointCloud.from_records(GROUND.apply(merged)).to_grid(
            cell_size=5.0, aggregate=aggregate, bounds=catalog.bounds
        )

        np.testing.assert_allclose(surface.array, whole.array, rtol=1e-12)
        assert (surface.transform, surface.crs) == (whole.transform, whole.crs)

    def test_another_column_over_the_extent_of_the_files(self, catalog, merged):
        """Without an operation, and with a value for empty cells."""
        surface = catalog.to_grid(cell_size=50, aggregate="max", dimension="intensity", nodata=-1)

        expected = Gridder.parse("max", dimension="intensity", nodata=-1).grid(merged, surface.geometry)
        np.testing.assert_array_equal(surface.array, expected.array)

    def test_what_cannot_be_done_in_parts_is_refused(self, catalog):
        """A median needs all values of a cell; and points that move take their extent with them."""
        with pytest.raises(ValueError, match="needs all the points at once"):
            catalog.to_grid(cell_size=5, aggregate="median")
        with pytest.raises(ValueError, match="moves the points"):
            catalog.to_grid(cell_size=5, operation=Reprojection(4326))
        moved = catalog.to_grid(cell_size=0.001, aggregate="count", operation=Reprojection(4326), bounds=(5, 52, 6, 53))
        assert moved.array.sum() == 12_000


def test_a_name_that_says_copc_is_not_written_in_parts():
    """Asked for a writer that can, the registry must not fall back on the shorter suffix."""
    from pointclouds.errors import UnsupportedFormatError
    from pointclouds.io import FORMATS, ChunkedWriter

    with pytest.raises(UnsupportedFormatError, match="cannot write 'a.copc.laz'"):
        FORMATS.writer_for("a.copc.laz", ChunkedWriter)
