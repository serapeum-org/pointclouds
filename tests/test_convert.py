"""The pyramids boundary, from the other side: what `require_pyramids` does when pyramids IS installed.

`tests/test_core_has_no_gdal.py` covers the absent case - the guarded import raising a hint that names the
`[gis]` extra. The present case can only run where the extra is installed, which is the `full` pixi environment,
so every test here carries the `gis` marker. `pixi run -e dev main` deselects them with
`-m "not gis and not cloud"`; `pixi run -e full test-all` runs them.

The module-level `importorskip` is the safety net for a bare `pytest` in an environment without the extra: the
marker decides *selection*, the importorskip keeps an unselected run from erroring on collection.
"""

from __future__ import annotations

import numpy as np
import pytest
from pyproj import CRS, Transformer

from pointclouds import PointCloud
from pointclouds.convert import (
    boundary_to_feature_collection,
    mesh_to_dataset,
    require_pyramids,
    surface_to_dataset,
    to_dataset,
    to_feature_collection,
)

pytest.importorskip("pyramids", reason="needs the [gis] extra (pyramids-gis)")

pytestmark = pytest.mark.gis


@pytest.fixture
def cloud():
    """A tiny three-point cloud in RD New (EPSG:28992) carrying an intensity attribute."""
    return PointCloud(
        x=np.array([0.5, 1.5, 0.5]),
        y=np.array([0.5, 0.5, 1.5]),
        z=np.array([10.0, 20.0, 30.0]),
        crs="EPSG:28992",
        intensity=np.array([5, 6, 7], dtype=np.uint16),
    )


def test_require_pyramids_returns_the_dataset_and_georeference_classes():
    """With the extra installed, the guarded import hands back the two pyramids classes themselves."""
    dataset, georeference = require_pyramids()

    assert dataset.__name__ == "Dataset"
    assert georeference.__name__ == "GeoReference"


def test_the_returned_classes_come_from_pyramids():
    """The classes are pyramids' own, not a local stand-in - this is the boundary the [gis] extra buys."""
    dataset, georeference = require_pyramids()

    assert dataset.__module__.startswith("pyramids")
    assert georeference.__module__.startswith("pyramids")


def test_installed_pyramids_core_meets_the_gis_floor():
    """The env under test carries pyramids-core >= 0.92.0 - the floor `[gis]` pins and this bump targets.

    The converter tests here would still pass on an older pyramids-core whose signatures happen to match, so this
    pins the version explicitly and fails if the `pixi.lock` or the `[gis]` pin is rolled back below the floor.
    """
    from importlib.metadata import version

    raw = version("pyramids-core")
    major_minor = tuple(int(part) for part in raw.split(".")[:2])
    assert major_minor >= (0, 92), f"pyramids-core {raw} is below the >=0.92.0 [gis] floor"


def test_require_pyramids_is_stable_across_calls():
    """Repeated calls hand back the same class objects, so callers may hold on to them."""
    first_dataset, first_georeference = require_pyramids()
    second_dataset, second_georeference = require_pyramids()

    assert first_dataset is second_dataset
    assert first_georeference is second_georeference


class TestToDataset:
    """to_dataset grids the cloud via ops.grid.to_grid and wraps the result as a pyramids Dataset."""

    def test_returns_a_pyramids_dataset(self, cloud):
        """The result is pyramids' own Dataset class, not a local stand-in."""
        dataset = to_dataset(cloud, cell_size=1.0, bounds=(0, 0, 2, 2))

        assert type(dataset).__name__ == "Dataset"
        assert type(dataset).__module__.startswith("pyramids")

    def test_array_matches_to_grid(self, cloud):
        """The Dataset's band holds exactly the array to_grid produces for the same options."""
        array, _, _ = cloud.to_grid(cell_size=1.0, aggregate="mean", bounds=(0, 0, 2, 2))
        dataset = to_dataset(cloud, cell_size=1.0, aggregate="mean", bounds=(0, 0, 2, 2))

        read = dataset.io.read_array()
        np.testing.assert_array_equal(np.asarray(read, dtype=float), array)

    def test_another_column_than_the_height(self, cloud):
        """`dimension` reaches the gridder through the function and through the method."""
        labelled = cloud.with_attributes(amplitude=np.arange(len(cloud)) * 10.0)
        options = {"cell_size": 1.0, "bounds": (0, 0, 2, 2), "dimension": "amplitude"}

        expected = labelled.to_grid(**options).array

        for dataset in (to_dataset(labelled, **options), labelled.to_dataset(**options)):
            np.testing.assert_array_equal(np.squeeze(dataset.io.read_array()), expected)

    def test_transform_and_crs_match_to_grid(self, cloud):
        """The Dataset carries to_grid's GDAL transform and the cloud's EPSG."""
        _, transform, crs = cloud.to_grid(cell_size=1.0, bounds=(0, 0, 2, 2))
        dataset = to_dataset(cloud, cell_size=1.0, bounds=(0, 0, 2, 2))

        assert tuple(dataset.geotransform) == transform
        assert dataset.epsg == crs.to_epsg()

    def test_nodata_is_honoured(self, cloud):
        """An explicit nodata flows to both the empty cells and the Dataset's no_data_value."""
        dataset = to_dataset(cloud, cell_size=1.0, aggregate="mean", bounds=(0, 0, 3, 1), nodata=-9999.0)

        assert dataset.no_data_value[0] == -9999.0
        read = np.asarray(dataset.io.read_array(), dtype=float)
        assert (read == -9999.0).any(), "the empty third column must carry the nodata value"

    def test_aggregate_vocabulary_is_forwarded(self, cloud):
        """A non-default aggregate (max) reaches to_grid and changes the gridded values."""
        mean_ds = to_dataset(cloud, cell_size=2.0, aggregate="mean", bounds=(0, 0, 2, 2))
        max_ds = to_dataset(cloud, cell_size=2.0, aggregate="max", bounds=(0, 0, 2, 2))

        assert np.nanmax(np.asarray(max_ds.io.read_array(), dtype=float)) == 30.0
        assert np.nanmax(np.asarray(mean_ds.io.read_array(), dtype=float)) == 20.0


class TestToFeatureCollection:
    """to_feature_collection turns a cloud's xyz (+ selected attributes) into a point FeatureCollection."""

    def test_returns_a_pyramids_feature_collection(self, cloud):
        """The result is pyramids' own FeatureCollection, one feature per point, in the cloud's CRS."""
        fc = to_feature_collection(cloud)

        assert type(fc).__name__ == "FeatureCollection"
        assert type(fc).__module__.startswith("pyramids")
        assert len(fc) == len(cloud)
        assert fc.crs.to_epsg() == 28992

    def test_geometry_is_xy_points_with_z_column(self, cloud):
        """Each feature is a 2-D point at the cloud's (x, y); z rides along as a column."""
        fc = to_feature_collection(cloud)

        first = fc.geometry.iloc[0]
        assert (first.x, first.y) == (0.5, 0.5)
        assert first.has_z is False
        assert fc["z"].tolist() == [10.0, 20.0, 30.0]

    def test_selected_dimensions_become_columns(self, cloud):
        """A requested attribute is attached as a column with its own values and dtype preserved."""
        fc = to_feature_collection(cloud, dimensions=("intensity",))

        assert "intensity" in fc.columns
        assert fc["intensity"].tolist() == [5, 6, 7]

    def test_no_dimensions_is_xyz_only(self, cloud):
        """With the default empty selection the frame carries only z and geometry, no extra attributes."""
        fc = to_feature_collection(cloud)

        assert set(fc.columns) == {"z", "geometry"}

    def test_unknown_dimension_raises(self, cloud):
        """Requesting a dimension the cloud does not carry fails with a message naming it."""
        with pytest.raises(ValueError, match="classification"):
            to_feature_collection(cloud, dimensions=("classification",))


class TestToDatasetReachesEveryGriddingOption:
    """Whatever to_grid can do, to_dataset can do: the rbf kernel options are forwarded, not dropped."""

    @pytest.fixture
    def scattered(self):
        """Five non-collinear points with distinct heights, enough for an rbf surface."""
        return PointCloud(
            x=np.array([0.2, 1.8, 0.3, 1.7, 1.0]),
            y=np.array([0.2, 0.3, 1.8, 1.7, 1.0]),
            z=np.array([1.0, 4.0, 2.0, 8.0, 3.0]),
            crs="EPSG:28992",
        )

    def test_the_rbf_options_are_forwarded_by_the_function(self, scattered):
        """A non-default kernel and smoothing change the surface exactly as they do in to_grid."""
        options = dict(cell_size=0.5, aggregate="rbf", bounds=(0, 0, 2, 2), rbf_kernel="linear", rbf_smoothing=0.5)
        array, _, _ = scattered.to_grid(**options)
        default, _, _ = scattered.to_grid(cell_size=0.5, aggregate="rbf", bounds=(0, 0, 2, 2))

        dataset = to_dataset(scattered, **options)

        read = np.asarray(dataset.io.read_array(), dtype=float)
        np.testing.assert_array_equal(read, array)
        assert not np.array_equal(read, default), "the options must have an effect, or the test proves nothing"

    def test_the_rbf_options_are_forwarded_by_the_method(self, scattered):
        """`PointCloud.to_dataset` takes the same two options and matches the function."""
        options = dict(cell_size=0.5, aggregate="rbf", bounds=(0, 0, 2, 2), rbf_kernel="cubic", rbf_smoothing=1.0)

        via_method = scattered.to_dataset(**options)
        via_function = to_dataset(scattered, **options)

        np.testing.assert_array_equal(
            np.asarray(via_method.io.read_array(), dtype=float),
            np.asarray(via_function.io.read_array(), dtype=float),
        )

    @pytest.mark.parametrize("aggregate", ["median", "nn", "tin"])
    def test_the_later_aggregates_work_through_to_dataset(self, scattered, aggregate):
        """`median` and the interpolators are reachable, matching to_grid cell for cell."""
        array, _, _ = scattered.to_grid(cell_size=0.5, aggregate=aggregate, bounds=(0, 0, 2, 2))

        dataset = to_dataset(scattered, cell_size=0.5, aggregate=aggregate, bounds=(0, 0, 2, 2))

        np.testing.assert_array_equal(np.asarray(dataset.io.read_array(), dtype=float), array)


class TestSurfaceToDataset:
    """A finished `Surface` wraps to a Dataset without gridding again."""

    def test_it_matches_to_dataset_for_the_same_grid(self, cloud):
        """Wrapping the surface `to_grid` returned gives the Dataset `to_dataset` builds in one step."""
        surface = cloud.to_grid(cell_size=1.0, aggregate="mean", bounds=(0, 0, 2, 2))

        wrapped = surface_to_dataset(surface)
        direct = to_dataset(cloud, cell_size=1.0, aggregate="mean", bounds=(0, 0, 2, 2))

        np.testing.assert_array_equal(
            np.asarray(wrapped.io.read_array(), dtype=float), np.asarray(direct.io.read_array(), dtype=float)
        )
        assert tuple(wrapped.geotransform) == tuple(direct.geotransform) == surface.transform
        assert wrapped.epsg == direct.epsg == 28992

    def test_nodata_is_recorded(self, cloud):
        """The value given as nodata becomes the Dataset's no-data value."""
        surface = cloud.to_grid(cell_size=1.0, bounds=(0, 0, 3, 1), nodata=-9999.0)

        assert surface_to_dataset(surface, nodata=-9999.0).no_data_value[0] == -9999.0

    def test_a_plain_three_tuple_is_accepted(self, cloud):
        """Anything that unpacks as `(array, transform, crs)` works, as the tuple always did."""
        array, transform, crs = cloud.to_grid(cell_size=1.0, bounds=(0, 0, 2, 2))

        dataset = surface_to_dataset((array, transform, crs))

        assert tuple(dataset.geotransform) == transform


class TestPointCloudConvenienceMethods:
    """PointCloud.to_dataset / .to_feature_collection delegate to the convert functions."""

    def test_to_dataset_method_matches_the_function(self, cloud):
        """cloud.to_dataset(...) yields the same gridded array as convert.to_dataset(...)."""
        via_method = cloud.to_dataset(cell_size=1.0, bounds=(0, 0, 2, 2))
        via_function = to_dataset(cloud, cell_size=1.0, bounds=(0, 0, 2, 2))

        np.testing.assert_array_equal(
            np.asarray(via_method.io.read_array(), dtype=float),
            np.asarray(via_function.io.read_array(), dtype=float),
        )
        assert via_method.epsg == via_function.epsg

    def test_to_feature_collection_method_matches_the_function(self, cloud):
        """cloud.to_feature_collection(...) yields the same columns and CRS as the function."""
        via_method = cloud.to_feature_collection(dimensions=("intensity",))
        via_function = to_feature_collection(cloud, dimensions=("intensity",))

        assert list(via_method.columns) == list(via_function.columns)
        assert via_method["intensity"].tolist() == via_function["intensity"].tolist()
        assert via_method.crs.to_epsg() == via_function.crs.to_epsg()


class TestConverterEdgeCoverage:
    """Edge paths the round-1 review flagged: attribute dtype survival and a CRS-less cloud."""

    def test_feature_collection_preserves_attribute_dtype(self, cloud):
        """The docstring promises dtype is preserved; a uint16 intensity stays uint16, z stays float64."""
        fc = to_feature_collection(cloud, dimensions=("intensity",))

        assert fc["intensity"].dtype == np.uint16
        assert fc["z"].dtype == np.float64

    def test_to_dataset_with_a_crs_less_cloud(self):
        """A cloud with no CRS grids to a Dataset whose EPSG is unset, without raising."""
        bare = PointCloud(x=np.array([0.5, 1.5]), y=np.array([0.5, 0.5]), z=np.array([10.0, 20.0]))

        dataset = to_dataset(bare, cell_size=1.0, bounds=(0, 0, 2, 1))

        assert type(dataset).__name__ == "Dataset"
        assert dataset.epsg is None, "a CRS-less cloud must not be silently stamped with a default EPSG"

    def test_a_crs_without_a_code_arrives(self):
        """A local grid or a site system has none; the raster used to have no CRS at all then."""
        site = CRS.from_proj4("+proj=tmerc +lat_0=52 +lon_0=5 +x_0=1000 +y_0=2000 +ellps=GRS80 +units=m")
        cloud = PointCloud(x=np.array([0.5, 1.5]), y=np.array([0.5, 0.5]), z=np.array([10.0, 20.0]), crs=site)

        dataset = to_dataset(cloud, cell_size=1.0, bounds=(0, 0, 2, 1))

        assert site.to_epsg() is None
        placed = Transformer.from_crs(dataset.crs, site, always_xy=True).transform(1000.0, 2000.0)
        assert placed == pytest.approx((1000.0, 2000.0), abs=1e-6)

    def test_to_feature_collection_with_a_crs_less_cloud(self):
        """A CRS-less cloud still yields a FeatureCollection; its CRS is simply unset."""
        bare = PointCloud(x=np.array([0.5, 1.5]), y=np.array([0.5, 0.5]), z=np.array([10.0, 20.0]))

        fc = to_feature_collection(bare)

        assert type(fc).__name__ == "FeatureCollection"
        assert fc.crs is None


class TestToDatasetCountAggregate:
    """The documented count exception: empty cells hold 0, and the recorded nodata is inert (R2-N1)."""

    def test_count_leaves_empty_cells_zero_not_nodata(self, cloud):
        """With aggregate='count' an empty cell is 0, while the Dataset still records nodata=NaN."""
        two_point = PointCloud(x=np.array([0.5, 1.5]), y=np.array([0.5, 0.5]), z=np.array([10.0, 20.0]))
        dataset = to_dataset(two_point, cell_size=1.0, aggregate="count", bounds=(0, 0, 3, 1))

        row = np.asarray(dataset.io.read_array(), dtype=float)[0]
        assert row.tolist() == [1.0, 1.0, 0.0], "the empty third cell counts 0, not nodata"
        assert np.isnan(dataset.no_data_value[0]), "the recorded no-data value stays NaN (inert for count)"


class TestMeshToDataset:
    """A TIN becomes a pyramids mesh."""

    def test_nodes_faces_heights_and_crs_arrive(self):
        """One node per point, one face per triangle, z on the nodes, the cloud's EPSG."""
        cloud = PointCloud(
            x=np.array([0.0, 2.0, 2.0, 0.0]),
            y=np.array([0.0, 0.0, 2.0, 2.0]),
            z=np.array([1.0, 2.0, 3.0, 4.0]),
            crs=28992,
        )

        dataset = mesh_to_dataset(cloud.to_mesh())

        assert (dataset.n_node, dataset.n_face) == (4, 2)
        assert np.asarray(dataset["z"].data).ravel().tolist() == [1.0, 2.0, 3.0, 4.0]
        assert dataset.epsg == 28992

    @pytest.mark.parametrize(
        ("crs", "shown"),
        [(None, "has no CRS"), ("+proj=tmerc +lat_0=1 +lon_0=2 +ellps=GRS80 +units=m", "no EPSG code")],
        ids=["no crs", "no epsg"],
    )
    def test_a_mesh_pyramids_cannot_place_is_refused_with_the_remedy(self, crs, shown):
        """pyramids identifies a mesh's CRS by EPSG code alone, so one without a code is refused, not mislabelled."""
        mesh = PointCloud(x=np.array([0.0, 1, 0]), y=np.array([0.0, 0, 1]), z=np.zeros(3), crs=crs).to_mesh()

        with pytest.raises(ValueError, match=shown) as excinfo:
            mesh_to_dataset(mesh)

        assert "to_crs" in str(excinfo.value) or "crs=" in str(excinfo.value), "the message says what to do"


class TestBoundaryToFeatureCollection:
    """An outline becomes a one-polygon feature collection."""

    def test_one_polygon_in_the_clouds_crs(self, cloud):
        """The polygon encloses the area of the cloud's hull."""
        collection = boundary_to_feature_collection(cloud)

        assert type(collection).__name__ == "FeatureCollection"
        assert len(collection) == 1
        assert collection.geometry.iloc[0].geom_type == "Polygon"
        assert collection.geometry.iloc[0].area == pytest.approx(0.5)
        assert collection.crs.to_epsg() == 28992
