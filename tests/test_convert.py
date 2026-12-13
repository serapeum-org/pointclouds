"""The pyramids boundary, from the other side: what `require_pyramids` does when pyramids IS installed.

`tests/test_core_has_no_gdal.py` covers the absent case - the guarded import raising a hint that names the
`[gis]` extra. The present case can only run where the extra is installed, which is the `full` pixi environment,
so every test here carries the `gis` marker. `pixi run -e dev main` deselects them with
`-m "not gis and not cloud"`; `pixi run -e full test-all` runs them.

The module-level `importorskip` is the safety net for a bare `pytest` in an environment without the extra: the
marker decides *selection*, the importorskip keeps an unselected run from erroring on collection.
"""

from __future__ import annotations

import pytest

import numpy as np

from pointclouds import PointCloud
from pointclouds.convert import require_pyramids, to_dataset
from pointclouds.ops.grid import to_grid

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
        array, _, _ = to_grid(cloud, cell_size=1.0, aggregate="mean", bounds=(0, 0, 2, 2))
        dataset = to_dataset(cloud, cell_size=1.0, aggregate="mean", bounds=(0, 0, 2, 2))

        read = dataset.read_array()
        np.testing.assert_array_equal(np.asarray(read, dtype=float), array)

    def test_transform_and_crs_match_to_grid(self, cloud):
        """The Dataset carries to_grid's GDAL transform and the cloud's EPSG."""
        _, transform, crs = to_grid(cloud, cell_size=1.0, bounds=(0, 0, 2, 2))
        dataset = to_dataset(cloud, cell_size=1.0, bounds=(0, 0, 2, 2))

        assert tuple(dataset.geotransform) == transform
        assert dataset.epsg == crs.to_epsg()

    def test_nodata_is_honoured(self, cloud):
        """An explicit nodata flows to both the empty cells and the Dataset's no_data_value."""
        dataset = to_dataset(cloud, cell_size=1.0, aggregate="mean", bounds=(0, 0, 3, 1), nodata=-9999.0)

        assert dataset.no_data_value[0] == -9999.0
        read = np.asarray(dataset.read_array(), dtype=float)
        assert (read == -9999.0).any(), "the empty third column must carry the nodata value"

    def test_aggregate_vocabulary_is_forwarded(self, cloud):
        """A non-default aggregate (max) reaches to_grid and changes the gridded values."""
        mean_ds = to_dataset(cloud, cell_size=2.0, aggregate="mean", bounds=(0, 0, 2, 2))
        max_ds = to_dataset(cloud, cell_size=2.0, aggregate="max", bounds=(0, 0, 2, 2))

        assert np.nanmax(np.asarray(max_ds.read_array(), dtype=float)) == 30.0
        assert np.nanmax(np.asarray(mean_ds.read_array(), dtype=float)) == 20.0
