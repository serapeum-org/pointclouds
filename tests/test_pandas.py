"""Exchange with pandas data frames, behind the `[pandas]` extra."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from pointclouds import PointCloud
from pointclouds.errors import MissingExtraError
from pointclouds.records import PointRecords

#: Where a single point is.
PLACE = {"x": [1.0], "y": [1.0], "z": [1.0]}


@pytest.fixture
def pd():
    """Return pandas, or skip the test in an environment without it."""
    return pytest.importorskip("pandas")


@pytest.fixture
def cloud() -> PointCloud:
    """Four points with an attribute of every kind."""
    return PointCloud(
        x=np.arange(4.0) + 155_000, y=np.arange(4.0), z=np.zeros(4), crs="EPSG:28992",
        classification=[2, 2, 5, 6], gps_time=np.linspace(0, 1, 4), amplitude=np.ones(4, np.float32),
        rotation=np.arange(16).reshape(4, 4), tensor=np.arange(24, dtype=np.int16).reshape(4, 2, 3),
    )  # fmt: skip


class TestRoundTrip:
    """A frame holds everything the cloud does."""

    def test_nothing_changes(self, pd, cloud):
        """Every column with its dtype and shape, and the CRS."""
        back = PointCloud.from_pandas(cloud.to_pandas())

        assert back.records.to_structured().dtype == cloud.records.to_structured().dtype
        np.testing.assert_array_equal(back.to_structured(), cloud.to_structured())
        assert back.crs == cloud.crs

    def test_a_column_per_value(self, pd, cloud):
        """Labelled as in the summary of a cloud."""
        frame = cloud.to_pandas()

        assert list(frame)[:6] == ["x", "y", "z", "classification", "gps_time", "amplitude"]
        assert list(frame)[6:] == [
            *(f"rotation[{i}]" for i in range(4)),
            *(f"tensor[{i},{j}]" for i in range(2) for j in range(3)),
        ]
        assert set(cloud.select(np.zeros(4, bool)).to_pandas()) == set(frame), "no points, the same columns"

    def test_without_a_crs_there_is_none_to_leave(self, pd, cloud):
        """And none comes back."""
        frame = cloud.with_crs(None).to_pandas()

        assert "crs" not in frame.attrs
        assert PointCloud.from_pandas(frame).crs is None

    def test_the_frame_is_a_copy(self, pd, cloud):
        """Editing one does not change the other."""
        frame = cloud.to_pandas()
        frame.loc[0, "z"] = 99.0

        assert cloud.z[0] == 0.0

    def test_rows_that_were_selected_and_sorted(self, pd, cloud):
        """The usual reason to go there. The index they are left with is no part of the points."""
        frame = cloud.to_pandas().query("classification == 2").sort_values("x", ascending=False)

        back = PointCloud.from_pandas(frame)

        assert back.x.tolist() == [155_001.0, 155_000.0]
        assert back.crs.to_epsg() == 28992, "pandas keeps `attrs` through both"


class TestFromAnyFrame:
    """A frame that was not made here."""

    def test_names_are_understood_as_in_an_array(self, pd):
        """PDAL's spelling, any order, and columns this package has no name for. A CRS given wins."""
        frame = pd.DataFrame({"Z": [3], "ReturnNumber": [1], "Y": [2], "X": [1], "Station": [7]})
        frame.attrs["crs"] = "EPSG:4326"

        cloud = PointCloud.from_pandas(frame, crs=28992)

        assert cloud.dimensions == ("X", "Y", "Z", "return_number", "station")
        assert (cloud.x.tolist(), cloud.crs.to_epsg()) == ([1.0], 28992)

    @pytest.mark.parametrize(
        ("columns", "message"),
        [
            ({"x": [1.0], "y": [1.0]}, r"no field for \['z'\]"),
            ({**PLACE, "name": ["a"]}, "column 'name' holds .*, and a point has numbers only"),
            ({**PLACE, "Intensity": [1], "intensity": [1]}, "two fields name the dimension"),
            ({**PLACE, "c[0]": [1], "c[2]": [1]}, r"'c' has columns for \[\(0,\), \(2,\)\] only"),
            ({**PLACE, "c[0]": [1], "c": [1]}, "'c' has columns for .* only"),
        ],
    )
    def test_a_frame_that_describes_no_points_is_refused(self, pd, columns, message):
        """Saying which column is in the way."""
        frame = pd.DataFrame(columns)

        with pytest.raises(ValueError, match=message):
            PointCloud.from_pandas(frame)

    def test_a_label_given_twice_is_refused(self, pd):
        """Which pandas allows."""
        frame = pd.DataFrame(np.zeros((1, 4)), columns=["x", "y", "z", "z"])

        with pytest.raises(ValueError, match="two columns are labelled 'z'"):
            PointCloud.from_pandas(frame)


def test_without_pandas_the_extra_is_named(monkeypatch):
    """The rest of the package does not need it."""
    monkeypatch.setitem(sys.modules, "pandas", None)
    records = PointRecords([0.0], [0.0], [0.0])

    with pytest.raises(MissingExtraError, match=r"pointclouds\[pandas\]"):
        records.to_pandas()
