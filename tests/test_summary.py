"""`describe` agrees with NumPy, and `check` finds what was put in."""

from __future__ import annotations

from dataclasses import astuple

import numpy as np
import pytest

from pointclouds import PointCloud


@pytest.fixture
def cloud() -> PointCloud:
    """500 sound points on a millimetre grid, with columns of several dtypes and shapes."""
    rng = np.random.default_rng(21)
    returns = rng.integers(1, 5, 500)
    return PointCloud(
        155_000.0004 + rng.permutation(500) * 0.001,
        463_000 + rng.integers(0, 90_000, 500) * 0.001,
        rng.integers(-5_000, 5_000, 500) * 0.001,
        intensity=rng.integers(0, 65_536, 500),
        return_number=returns,
        number_of_returns=returns + rng.integers(0, 3, 500),
        gps_time=rng.uniform(1e9, 1.1e9, 500),
        rotation=rng.normal(size=(500, 4)).astype(np.float32),
        crs="EPSG:28992",
    )


class TestDescribe:
    """Statistics of every column."""

    def test_it_matches_numpy_on_every_column(self, cloud):
        """Whole numbers, fractions, and each component of a vector column."""
        summary = cloud.describe()

        columns = {n: cloud.records.column(n) for n in cloud.records.names}
        rotation = columns.pop("rotation")
        columns |= {f"rotation[{i}]": rotation[:, i] for i in range(4)}
        assert set(summary) == set(columns)
        assert len(summary) == 11
        for name, values in columns.items():
            got, values = summary[name], values.astype(float)
            expected = (values.min(), values.max(), values.mean(), values.std())
            np.testing.assert_allclose(astuple(got)[2:], expected, rtol=1e-12, err_msg=name)
            assert got.count == 500
        assert summary["intensity"].dtype == np.uint16

    def test_masked_points_are_left_out(self, cloud):
        """A `NaN` would otherwise make every statistic `NaN`."""
        cloud.z[:100] = np.nan

        height = cloud.describe()["z"]

        assert height.count == 400
        assert height.mean == pytest.approx(np.nanmean(cloud.z))

    def test_a_cloud_with_no_points(self, cloud):
        """The columns are listed, with nothing to say about them."""
        height = cloud.select(cloud.z > 99).describe()["z"]

        assert height.count == 0
        assert np.isnan(astuple(height)[2:]).all()

    def test_the_table_tells_large_numbers_apart(self):
        """A northing and a GPS time were shown with six digits, so the ends of a tile looked the same."""
        y, times = np.array([5_612_000.25, 5_612_001.5, 5_612_003.0]), 3.4e8 + np.array([0.001, 0.002, 0.004])
        cloud = PointCloud(np.zeros(3), y, np.full(3, 1e20), gps_time=times, classification=[2, 2, 5])

        rows = {line.split()[0]: line.split()[3:] for line in str(cloud.describe()).splitlines()}

        assert rows["y"] == ["5612000.250", "5612003.000", "5612001.583", "1.124"]
        assert rows["gps_time"] == ["340000000.001000", "340000000.004000", "340000000.002333", "0.001247"]
        assert rows["classification"] == ["2", "5", "3", "1.414"], "whole numbers stay whole"
        assert rows["z"] == ["1e+20", "1e+20", "1e+20", "0"]

    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            ([0.0, 250_000.5, 1e6], ["0", "1000000", "416667", "424918"]),
            ([0.0, 1e-9, 4e-9], ["0.000000000", "0.000000004", "0.000000002", "0.000000002"]),
        ],
        ids=["wide", "narrow"],
    )
    def test_between_none_and_nine_decimals(self, values, expected):
        """However wide or narrow the spread."""
        cloud = PointCloud(np.zeros(3), np.zeros(3), np.array(values))

        assert list(cloud.describe()["z"].cells()[2:]) == expected

    def test_it_prints_as_a_table(self, cloud):
        """One line per column under a heading, and the same in an interactive session."""
        text = str(cloud.describe())

        assert text.splitlines()[0].split() == ["column", "dtype", "count", "minimum", "maximum", "mean", "stdev"]
        assert len(text.splitlines()) == 12
        assert repr(cloud.describe()) == text


class TestCheck:
    """One seeded problem at a time."""

    def test_a_sound_cloud_has_none(self, cloud):
        """Also at projected coordinates and with a grid that does not pass through zero."""
        assert cloud.check(scale=0.001) == ()

    def test_repeated_points(self, cloud):
        """Three copies of points that are there already."""
        twice = cloud.select(np.append(np.arange(500), [3, 3, 77]))

        assert [(p.kind, p.count) for p in twice.check()] == [("duplicates", 3)]

    def test_a_return_beyond_the_last(self, cloud):
        """The fifth return of a pulse that returned four times."""
        cloud.return_number[[4, 9]] = cloud.number_of_returns[[4, 9]] + 1

        assert [(p.kind, p.count) for p in cloud.check()] == [("returns", 2)]

    def test_no_crs(self, cloud):
        """It concerns every point."""
        loose = PointCloud(cloud.x, cloud.y, cloud.z)

        assert [(p.kind, p.count) for p in loose.check()] == [("crs", 500)]

    @pytest.mark.parametrize("at", [[0], [0, 250, 499]], ids=["the first point", "three points"])
    def test_coordinates_off_the_grid(self, cloud, at):
        """Found wherever they are, the first point included, and only when a scale is given."""
        cloud.y[at] += 0.0004

        assert [(p.kind, p.count) for p in cloud.check(scale=0.001)] == [("scale", len(at))]
        assert cloud.check() == ()

    def test_several_at_once_and_none_in_an_empty_cloud(self, cloud):
        """Each kind is reported once; a cloud with no points has no problem points."""
        bad = PointCloud(np.zeros(2), np.zeros(2), np.zeros(2), return_number=[2, 1], number_of_returns=[1, 1])

        assert [p.kind for p in bad.check()] == ["duplicates", "returns", "crs"]
        assert bad.check()[1].message == "1 point(s) with a return number above their number of returns"
        assert cloud.select(cloud.z > 99).check(scale=0.001) == ()

    def test_a_scale_that_is_none_is_refused(self, cloud):
        """Zero would divide by itself."""
        with pytest.raises(ValueError, match="scale must be a positive, finite number"):
            cloud.check(scale=0)
