"""The LAS/LAZ reader's completion (#18): full attribute table, streaming, and the write round-trip.

The write path is assembled by laspy from an in-memory cloud; the read path is this package's own. So a
round-trip here exercises both halves - a cloud written by `to_file` / `las.write` and read back by
`read_file` / `read_points` must come back with its attribute table and CRS intact, which is #18's stated
acceptance criterion.
"""

from __future__ import annotations

import laspy
import numpy as np
import pytest

from pointclouds import PointCloud
from pointclouds.errors import MissingDimensionError, UnsupportedFormatError
from pointclouds.io import las
from pointclouds.io.base import Encoding
from pointclouds.io.las import LasEncoding, LasReader, LasWriter
from pointclouds.ops.affine import AffineTransform
from pointclouds.records import PointRecords
from pointclouds.schema import STANDARD

ORIGIN = (155000.0, 463000.0)


def _rich_cloud(n: int = 64) -> PointCloud:
    """A cloud carrying the standard attribute table #18 names: classification/intensity/return + gps_time/RGB."""
    rng = np.random.default_rng(0)
    return PointCloud(
        x=ORIGIN[0] + np.arange(n, dtype=float),
        y=ORIGIN[1] + np.zeros(n),
        z=np.linspace(0.0, 10.0, n),
        crs="EPSG:28992",
        intensity=rng.integers(0, 2000, n).astype(np.uint16),
        return_number=rng.integers(1, 3, n).astype(np.uint8),
        number_of_returns=rng.integers(1, 3, n).astype(np.uint8),
        classification=rng.integers(1, 10, n).astype(np.uint8),
        gps_time=np.linspace(1.0e5, 1.0e5 + 1.0, n),
        red=rng.integers(0, 65535, n).astype(np.uint16),
        green=rng.integers(0, 65535, n).astype(np.uint16),
        blue=rng.integers(0, 65535, n).astype(np.uint16),
    )


class TestAttributeTable:
    """The canonical attribute table is the full standard LAS set, exposed uniformly by every read path."""

    def test_canonical_covers_the_standard_dimensions(self):
        """#1263's named dimensions are all in the canonical table."""
        assert {
            "intensity",
            "return_number",
            "number_of_returns",
            "classification",
            "scan_angle",
            "point_source_id",
            "gps_time",
            "red",
            "green",
            "blue",
            "nir",
        } <= set(STANDARD)

    def test_a_pointcloud_exposes_every_standard_attribute(self):
        """Each standard dimension is reachable both as a named property and via the attributes mapping."""
        cloud = _rich_cloud(8)

        assert cloud.gps_time.shape == (8,)
        assert cloud.red.shape == cloud.green.shape == cloud.blue.shape == (8,)
        assert cloud.number_of_returns.shape == (8,)
        assert {"gps_time", "red", "green", "blue"} <= set(cloud.attributes)

    def test_an_absent_standard_attribute_is_empty(self):
        """A dimension the cloud does not carry reads back as a zero-length array of the canonical dtype."""
        cloud = PointCloud(x=np.zeros(3), y=np.zeros(3), z=np.zeros(3))

        assert cloud.nir.size == 0
        assert cloud.nir.dtype == np.uint16
        assert cloud.gps_time.size == 0
        assert cloud.gps_time.dtype == np.float64


class TestWriteRoundTrip:
    """A cloud written out and read back keeps its attribute table and CRS (the #18 acceptance criterion)."""

    @pytest.mark.parametrize("suffix", [".laz", ".las"])
    def test_full_attribute_round_trip(self, tmp_path, suffix):
        """Every populated standard attribute, and the CRS, survive a write + read."""
        cloud = _rich_cloud()
        out = cloud.to_file(tmp_path / f"rt{suffix}")

        back = PointCloud.read_file(out, lazy=False)

        assert back.count == cloud.count
        assert back.crs.to_epsg() == 28992
        # Coordinates are quantised to the header scale (0.01 m), so they round-trip to within half a step.
        np.testing.assert_allclose(back.x, cloud.x, atol=0.005)
        np.testing.assert_allclose(back.z, cloud.z, atol=0.005)
        for name in ("intensity", "return_number", "number_of_returns", "classification"):
            assert np.array_equal(getattr(back, name), getattr(cloud, name)), name
        np.testing.assert_allclose(back.gps_time, cloud.gps_time, rtol=0, atol=1e-6)
        for name in ("red", "green", "blue"):
            assert np.array_equal(getattr(back, name), getattr(cloud, name)), name

    def test_the_point_format_grows_to_fit_the_attributes(self, tmp_path):
        """A cloud with RGB is written to a format that carries it; NIR bumps it again."""
        PointCloud(
            x=np.zeros(2),
            y=np.zeros(2),
            z=np.zeros(2),
            red=np.ones(2, np.uint16),
            green=np.ones(2, np.uint16),
            blue=np.ones(2, np.uint16),
        ).to_file(tmp_path / "rgb.laz")
        assert las.read_header(tmp_path / "rgb.laz").point_format == 7

        PointCloud(x=np.zeros(2), y=np.zeros(2), z=np.zeros(2), nir=np.ones(2, np.uint16)).to_file(tmp_path / "nir.laz")
        assert las.read_header(tmp_path / "nir.laz").point_format == 8

    def test_a_plain_cloud_uses_point_format_six(self, tmp_path):
        """With no colour, the write uses the compact LAS 1.4 format that still carries gps_time."""
        PointCloud(  # gps_time but no colour
            x=np.zeros(4),
            y=np.zeros(4),
            z=np.zeros(4),
            classification=np.ones(4, np.uint8),
            gps_time=np.linspace(0.0, 1.0, 4),
        ).to_file(tmp_path / "plain.laz")

        assert las.read_header(tmp_path / "plain.laz").point_format == 6

    def test_an_extra_dimension_round_trips(self, tmp_path):
        """A non-standard dimension is written as ExtraBytes and read back by its own name and dtype."""
        cloud = PointCloud(
            x=np.zeros(3),
            y=np.zeros(3),
            z=np.zeros(3),
            amplitude=np.array([1.5, 2.5, 3.5], dtype=np.float32),
        )
        out = cloud.to_file(tmp_path / "extra.laz")

        back = PointCloud.read_file(out, lazy=False)
        assert "amplitude" in back.attributes
        np.testing.assert_allclose(back.attributes["amplitude"], [1.5, 2.5, 3.5])
        assert back.attributes["amplitude"].dtype == np.float32

    def test_a_bad_suffix_is_refused(self, tmp_path):
        """Writing to a non-LAS/LAZ path is refused before laspy is involved."""
        with pytest.raises(ValueError, match="not a LAS/LAZ file"):
            las.write(tmp_path / "cloud.ply", np.zeros(1), np.zeros(1), np.zeros(1))

    def test_a_mismatched_attribute_length_is_refused(self, tmp_path):
        """An attribute array that is neither empty nor one-per-point is rejected."""
        with pytest.raises(ValueError, match="length"):
            las.write(
                tmp_path / "bad.laz",
                np.zeros(3),
                np.zeros(3),
                np.zeros(3),
                attributes={"classification": np.zeros(2, np.uint8)},
            )


class TestStreaming:
    """`read_points_chunked` / `iter_chunks` read a plain tile a slice at a time."""

    def test_chunks_cover_every_point_once(self, tmp_path):
        """The chunks concatenate back to the whole cloud, in order, with nothing missed or doubled."""
        cloud = _rich_cloud(50)
        out = cloud.to_file(tmp_path / "stream.laz")

        chunks = list(las.read_points_chunked(out, points_per_iteration=20))

        assert [c["x"].size for c in chunks] == [20, 20, 10]
        np.testing.assert_allclose(np.concatenate([c["x"] for c in chunks]), cloud.x)

    def test_an_empty_coloured_cloud_keeps_a_format_with_colour(self, tmp_path):
        """A zero-point result that has RGB columns is written to point format 7, so the columns survive."""
        cloud = PointCloud(x=np.zeros(1), y=np.zeros(1), z=np.zeros(1), red=[1], green=[2], blue=[3])
        nothing = cloud.clip(bbox=(5.0, 5.0, 6.0, 6.0))

        header = las.read_header(nothing.to_file(tmp_path / "nothing.laz"))

        assert (header.count, header.point_format) == (0, 7)

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("return_number", 257),
            ("return_number", 16),
            ("intensity", 70_000),
            ("intensity", -5),
            ("classification", 300),
        ],
    )
    def test_an_out_of_range_field_raises_instead_of_wrapping(self, tmp_path, name, value):
        """`las.write` hands values over uncast. Beyond the 4-bit fields laspy lets them wrap: 70000 became 4464."""
        zero = np.zeros(1)

        with pytest.raises(OverflowError):
            las.write(tmp_path / "a.las", zero, zero, zero, attributes={name: [value]})
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize(
        ("value", "error"),
        [(70_000.0, OverflowError), (np.inf, OverflowError), (0.5, ValueError), (np.nan, ValueError)],
    )
    def test_a_fraction_says_which_of_the_two_is_wrong(self, tmp_path, value, error):
        """Too large for the field, or no whole number. Neither is rounded or wrapped."""
        table = PointRecords([0.0], [0.0], [0.0], {"intensity": np.array([value])}, cast=False)

        with pytest.raises(error, match="LAS stores 'intensity' as uint16"):
            LasWriter().write(table, tmp_path / "a.las")

    def test_chunks_carry_extra_dimensions_like_a_whole_read(self, tmp_path):
        """The same file gives the same columns whether it is read whole or streamed."""
        amplitude = np.linspace(0, 1, 50).astype(np.float32)
        cloud = PointCloud(x=np.arange(50.0), y=np.zeros(50), z=np.zeros(50), amplitude=amplitude)
        out = cloud.to_file(tmp_path / "extra.laz")

        chunks = list(PointCloud.iter_chunks(out, 20))
        raw = list(las.read_points_chunked(out, 20))

        whole = PointCloud.read_file(out)
        assert all(set(chunk.attributes) == set(whole.attributes) for chunk in chunks)
        assert np.concatenate([chunk.attributes["amplitude"] for chunk in chunks]).tolist() == amplitude.tolist()
        assert np.concatenate([arrays["amplitude"] for arrays in raw]).dtype == np.float32

    @pytest.mark.parametrize("stored", ["Amplitude", "HeightAboveGround", "amplitude"])
    def test_an_extra_is_read_whatever_its_case(self, tmp_path, stored):
        """laspy matches names case-sensitively, so the lookup must use the file's own spelling.

        The file is written by laspy, not by this package, which would lower-case the name on the way out.
        """
        header = laspy.LasHeader(version="1.4", point_format=6)
        header.add_extra_dim(laspy.ExtraBytesParams(name=stored, type="f4"))
        source = laspy.LasData(header)
        source.x, source.y, source.z = np.arange(3.0), np.zeros(3), np.zeros(3)
        source[stored] = np.array([1.5, 2.5, 3.5], dtype=np.float32)
        path = tmp_path / "foreign.laz"
        source.write(str(path))

        key = stored.lower()
        assert PointCloud.read_file(path).attributes[key].tolist() == [1.5, 2.5, 3.5]
        assert las.read_points(path)[key].tolist() == [1.5, 2.5, 3.5]
        assert [chunk.attributes[key].tolist() for chunk in PointCloud.iter_chunks(path, 2)] == [[1.5, 2.5], [3.5]]

    def test_an_extra_spelt_like_a_missing_standard_field_feeds_it(self, tmp_path):
        """Format 6 has no colour, so an extra stored as `Red` is the file's red channel, cast to its dtype."""
        header = laspy.LasHeader(version="1.4", point_format=6)
        header.add_extra_dim(laspy.ExtraBytesParams(name="Red", type="u4"))
        source = laspy.LasData(header)
        source.x = np.arange(2.0)
        source["Red"] = np.array([7, 8], dtype=np.uint32)
        path = tmp_path / "red.las"
        source.write(str(path))

        cloud = PointCloud.read_file(path)

        assert cloud.red.tolist() == [7, 8]
        assert cloud.red.dtype == np.uint16

    def test_a_dimension_list_streams_exactly_those_dimensions(self, tmp_path):
        """Naming dimensions opts out of the extras, as it does for a whole read."""
        cloud = PointCloud(x=np.arange(5.0), y=np.zeros(5), z=np.zeros(5), amplitude=np.zeros(5))
        out = cloud.to_file(tmp_path / "extra.laz")

        (arrays,) = las.read_points_chunked(out, 20, dimensions=("x", "intensity"))

        assert list(arrays) == ["x", "intensity"]

    def test_iter_chunks_yields_clouds_with_the_crs(self, tmp_path):
        """`PointCloud.iter_chunks` yields eager clouds carrying the file's CRS."""
        out = _rich_cloud(50).to_file(tmp_path / "stream.laz")

        clouds = list(PointCloud.iter_chunks(out, 20))

        assert [len(c) for c in clouds] == [20, 20, 10]
        assert all(c.crs.to_epsg() == 28992 for c in clouds)
        assert all(c.loaded for c in clouds)

    def test_iter_chunks_coerces_an_integer_crs_override(self, tmp_path):
        """A CRS override given as an integer code reaches every chunk as a `CRS`."""
        out = _rich_cloud(30).to_file(tmp_path / "stream.laz")

        clouds = list(PointCloud.iter_chunks(out, 20, crs=4326))

        assert all(c.crs.to_epsg() == 4326 for c in clouds)

    def test_a_non_positive_chunk_size_is_refused(self, tmp_path):
        """Zero or negative points-per-iteration has no meaning."""
        out = _rich_cloud(4).to_file(tmp_path / "s.laz")

        with pytest.raises(ValueError, match="points_per_iteration must be positive"):
            list(las.read_points_chunked(out, points_per_iteration=0))


class TestPreferWkt:
    """`read_header` resolves the CRS with prefer_wkt=True so an OGC-WKT VLR wins over the GeoTIFF keys."""

    def test_a_wkt_crs_round_trips(self, tmp_path):
        """A cloud written with a CRS (WKT VLR) reads its CRS back."""
        _rich_cloud(4).to_file(tmp_path / "crs.laz")

        assert las.read_header(tmp_path / "crs.laz").crs.to_epsg() == 28992

    def test_read_header_passes_prefer_wkt(self, tmp_path, monkeypatch):
        """The header read must call parse_crs(prefer_wkt=True), not the bare default-sensitive call."""
        out = _rich_cloud(4).to_file(tmp_path / "crs.laz")
        seen = {}
        original = las.laspy.header.LasHeader.parse_crs

        def spy(self, prefer_wkt=True):
            seen["prefer_wkt"] = prefer_wkt
            return original(self, prefer_wkt=prefer_wkt)

        monkeypatch.setattr(las.laspy.header.LasHeader, "parse_crs", spy)
        las.read_header(out)

        assert seen.get("prefer_wkt") is True, "read_header should ask for WKT preference explicitly"


class TestEdgeCases:
    """The remaining branches: an empty standard dim on write, a None attribute, the rarer properties."""

    def test_write_skips_a_present_but_empty_standard_dimension(self, tmp_path):
        """A standard attribute given as a zero-length array is treated as absent and simply not written."""
        las.write(
            tmp_path / "empty_attr.laz",
            np.zeros(3),
            np.zeros(3),
            np.zeros(3),
            attributes={"classification": np.array([], dtype=np.uint8), "intensity": np.ones(3, np.uint16)},
        )

        back = PointCloud.read_file(tmp_path / "empty_attr.laz", lazy=False)
        assert np.array_equal(back.intensity, np.ones(3, np.uint16))
        assert set(np.unique(back.classification)) == {0}, "an unwritten classification defaults to zero"

    def test_a_none_attribute_is_dropped(self):
        """Passing an attribute as None means absent - it is not carried and reads back empty."""
        cloud = PointCloud(x=np.zeros(2), y=np.zeros(2), z=np.zeros(2), intensity=None)

        assert "intensity" not in cloud.attributes
        assert cloud.intensity.size == 0

    def test_the_rarer_standard_properties_are_exposed(self):
        """scan_angle / point_source_id / user_data are reachable as properties, full-length when carried."""
        cloud = PointCloud(
            x=np.zeros(2),
            y=np.zeros(2),
            z=np.zeros(2),
            scan_angle=np.array([-5, 5], dtype=np.int16),
            point_source_id=np.array([1, 2], dtype=np.uint16),
            user_data=np.array([7, 8], dtype=np.uint8),
        )

        assert cloud.scan_angle.tolist() == [-5, 5]
        assert cloud.point_source_id.tolist() == [1, 2]
        assert cloud.user_data.tolist() == [7, 8]


class TestScanAngleUnits:
    """`scan_angle` maps only the LAS 1.4 field, never the differently-scaled legacy scan_angle_rank (H2)."""

    def test_a_legacy_scan_angle_rank_is_not_read_as_scan_angle(self, tmp_path):
        """A point-format-3 file (scan_angle_rank, whole degrees) must not surface as the canonical scan_angle.

        scan_angle_rank (pf0-5) is int8 whole degrees; scan_angle (pf6-10) is int16 in 0.006deg increments.
        Mapping one onto the other would silently change the physical meaning on a cross-format write, so the
        legacy field is left unmapped (absent) rather than conflated.
        """
        import laspy

        header = laspy.LasHeader(version="1.2", point_format=3)
        header.scales = [0.01, 0.01, 0.01]
        las_data = laspy.LasData(header)
        las_data.x = np.array([0.0, 1.0])
        las_data.y = np.array([0.0, 1.0])
        las_data.z = np.array([0.0, 0.0])
        las_data.scan_angle_rank = np.array([-15, 15], dtype=np.int8)
        las_data.write(str(tmp_path / "pf3.laz"))

        cloud = PointCloud.read_file(tmp_path / "pf3.laz", lazy=False)
        assert cloud.scan_angle.size == 0, "a legacy scan_angle_rank must not be read as the canonical scan_angle"

    def test_a_scan_angle_round_trips_on_a_modern_format(self, tmp_path):
        """A point-format-6 scan_angle (int16, the canonical field) survives a write/read unchanged."""
        cloud = PointCloud(
            x=np.zeros(3),
            y=np.zeros(3),
            z=np.zeros(3),
            scan_angle=np.array([-2500, 0, 2500], dtype=np.int16),
            gps_time=np.zeros(3),  # force point format 6
        )
        out = cloud.to_file(tmp_path / "pf6.laz")

        assert PointCloud.read_file(out, lazy=False).scan_angle.tolist() == [-2500, 0, 2500]


class TestVectorExtraDimension:
    """A multi-element (N, k) ExtraBytes dimension must read AND write (length check is per-point) (M2)."""

    def test_a_vector_extra_round_trips(self, tmp_path):
        """An (N, 3) extra dimension survives a write/read, keeping its shape and dtype.

        The length validation must count points (first axis = N), not total elements (N*3), or `to_file` wrongly
        rejects a cloud that was read cleanly.
        """
        cloud = PointCloud(
            x=np.zeros(2),
            y=np.zeros(2),
            z=np.zeros(2),
            rgb3=np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8),
        )
        out = cloud.to_file(tmp_path / "vec.laz")

        back = PointCloud.read_file(out, lazy=False)
        assert back.attributes["rgb3"].shape == (2, 3)
        assert back.attributes["rgb3"].tolist() == [[1, 2, 3], [4, 5, 6]]

    def test_a_wrong_point_axis_length_is_still_refused(self, tmp_path):
        """A vector extra with the wrong number of points (not of total elements) is still rejected."""
        with pytest.raises(ValueError, match="length"):
            las.write(
                tmp_path / "bad.laz",
                np.zeros(2),
                np.zeros(2),
                np.zeros(2),
                attributes={"rgb3": np.zeros((3, 3), dtype=np.uint8)},
            )


class TestWrittenFormatMaterializesDimensions:
    """A written LAS 1.4 format records all its declared dims; absent ones read back zero-filled (M3)."""

    def test_absent_gps_time_reads_back_present_and_zero(self, tmp_path):
        """A cloud with no gps_time, written to point format 6 (which mandates it), reads back N zeros.

        This pins the documented round-trip behaviour: the file genuinely carries gps_time, so the reader shows
        it present rather than absent. The "empty means absent" convention is about a fresh read, not a
        write/read round-trip.
        """
        cloud = PointCloud(
            x=np.zeros(3),
            y=np.zeros(3),
            z=np.zeros(3),
            classification=np.array([2, 2, 5], dtype=np.uint8),  # no gps_time
        )
        assert cloud.gps_time.size == 0, "the source cloud has no gps_time"

        back = PointCloud.read_file(cloud.to_file(tmp_path / "nogps.laz"), lazy=False)

        assert back.gps_time.shape == (3,), "point format 6 mandates gps_time, so it is present after a round-trip"
        assert back.gps_time.tolist() == [0.0, 0.0, 0.0], "an unwritten gps_time is zero-filled, not meaningful"
        assert np.array_equal(back.classification, cloud.classification), "populated dims keep their values"


class TestOffsetSymmetry:
    """z gets its own offset like x/y, so a large-magnitude z band is representable (L1)."""

    def test_a_large_z_round_trips_like_a_large_xy(self, tmp_path):
        """A z near 3e7 fits when the z offset defaults to z.min(), as x/y already do.

        With a hard-coded z offset of 0.0 and the default 0.01 scale, z near 3e7 overflowed the stored int32
        while an x/y of the same magnitude (offset = min) did not - an asymmetry. z now uses its own minimum.
        """
        z = 3.0e7 + np.arange(4, dtype=float)
        cloud = PointCloud(x=np.arange(4, dtype=float), y=np.arange(4, dtype=float), z=z)

        back = PointCloud.read_file(cloud.to_file(tmp_path / "bigz.laz"), lazy=False)

        np.testing.assert_allclose(back.z, z, atol=0.005)


class TestInputValidationEdges:
    """Odd attribute shapes give clear errors, not laspy/len internals (R2-L1, R2-L3)."""

    def test_a_zero_dim_attribute_raises_a_named_value_error(self):
        """A 0-d (scalar) attribute array yields a named ValueError, not len()'s TypeError."""
        with pytest.raises(ValueError, match="length"):
            PointCloud(x=np.zeros(3), y=np.zeros(3), z=np.zeros(3), foo=np.array(5))

    def test_write_rejects_a_zero_dim_attribute_cleanly(self, tmp_path):
        """las.write mirrors the constructor: a 0-d attribute is a clean ValueError."""
        with pytest.raises(ValueError, match="length"):
            las.write(tmp_path / "z.laz", np.zeros(2), np.zeros(2), np.zeros(2), attributes={"foo": np.array(5)})

    def test_write_rejects_a_three_dimensional_extra(self, tmp_path):
        """An extra with more than two axes is refused with a message naming the limit, not a broadcast error."""
        with pytest.raises(ValueError, match="3 axes"):
            las.write(
                tmp_path / "cube.laz",
                np.zeros(3),
                np.zeros(3),
                np.zeros(3),
                attributes={"cube": np.zeros((3, 2, 2), dtype=np.uint8)},
            )


class TestWritingInParts:
    """`LasWriter.open` gives a sink that takes a table at a time."""

    @pytest.fixture
    def records(self) -> PointRecords:
        """100 points with a standard attribute, a colour, a scalar extra and a vector extra."""
        rng = np.random.default_rng(3)
        return PointRecords(
            *(rng.integers(0, 100_000, (3, 100)) * 0.01),
            {
                "intensity": rng.integers(0, 60_000, 100),
                "red": rng.integers(0, 60_000, 100),
                "amplitude": rng.uniform(0, 1, 100),
                "normal": rng.uniform(-1, 1, (100, 3)).astype(np.float32),
            },
            crs="EPSG:28992",
        )

    @pytest.mark.parametrize("suffix", [".las", ".laz"])
    @pytest.mark.parametrize("size", [1, 33, 100])
    def test_it_gives_the_file_a_whole_write_gives(self, records, tmp_path, suffix, size):
        """Header, points and attributes, whatever the size of the parts."""
        whole, parts = tmp_path / f"whole{suffix}", tmp_path / f"parts{suffix}"
        LasWriter().write(records, whole)

        with LasWriter().open(parts, records) as sink:
            for chunk in records.chunks(size):
                sink.write(chunk)

        assert LasReader(parts).header == LasReader(whole).header
        np.testing.assert_array_equal(LasReader(parts).read().to_structured(), LasReader(whole).read().to_structured())

    def test_a_file_can_be_read_a_point_at_a_time(self, records, tmp_path):
        """The smallest part there is."""
        reader = LasReader(LasWriter().write(records.take(slice(3)), tmp_path / "three.laz"))

        assert [len(chunk) for chunk in reader.iter_chunks(1)] == [1, 1, 1]

    def test_a_file_is_copied_through_without_being_held(self, records, tmp_path):
        """From `iter_chunks` into a sink; stored as the original was, the copy equals it to the last digit."""
        original, copy = LasReader(LasWriter().write(records, tmp_path / "original.laz")), tmp_path / "copy.laz"
        chunks = original.iter_chunks(30)
        first = next(chunks)

        with LasWriter().open(copy, first, original.encoding) as sink:
            sink.write(first)
            for chunk in chunks:
                sink.write(chunk)

        np.testing.assert_array_equal(LasReader(copy).read().to_structured(), original.read().to_structured())

    def test_an_offset_the_points_have_left_behind_is_not_used(self, records, tmp_path):
        """2,000 km at a step of 0.1 mm is more than 32 bits hold. The step stays, and the axis that fits as well."""
        near = LasReader(LasWriter().write(records, tmp_path / "near.laz", scales=(1e-4,) * 3, offsets=(1, 2, 3)))
        far = records.with_coordinates(records.x + 2_000_000, records.y, records.z)

        moved = LasReader(LasWriter().write(far, tmp_path / "far.laz", near.encoding))

        assert moved.header.scales == near.header.scales == (1e-4,) * 3
        assert moved.header.offsets == (np.floor(far.x.min()), 2.0, 3.0)
        np.testing.assert_allclose(moved.read().x, far.x, atol=1e-4)

    @pytest.mark.parametrize(
        ("scale", "low", "offset"),
        [(0.01, 7.0049, 7.0), (1e-7, -5.3, -6.0), (1.0, 2.5, 2.0), (0.3, 1.0, 0.9), (5.0, 12, 10)],
    )
    def test_the_grid_starts_at_a_whole_number(self, tmp_path, scale, low, offset):
        """It started at the lowest coordinate, so a round one was stored beside its place, and two files had two grids.

        A step that divides no whole number starts at a multiple of itself.
        """
        table = PointRecords([low, low + 20 * scale], np.zeros(2), np.zeros(2))

        header = LasReader(LasWriter().write(table, tmp_path / "a.las", scales=(scale,) * 3)).header

        assert header.offsets[0] == pytest.approx(offset)

    def test_the_suffix_decides_whether_it_is_compressed(self, records, tmp_path):
        """Under the name it has until it is finished, there is no suffix to go by."""
        for name, compressed in (("a.las", False), ("a.laz", True), ("a.LAZ", True)):
            with laspy.open(LasWriter().write(records, tmp_path / name)) as file:
                assert file.header.are_points_compressed is compressed

    def test_a_template_without_points_keeps_the_offset_of_the_source(self, tmp_path):
        """It says nothing about where the points are, so what the source says stands."""
        stored = LasEncoding((0.001, 0.001, 0.001), (500_000.0, 5_612_000.0, 0.0))
        table = PointRecords([500_001.5], [5_612_001.5], [3.0])

        with LasWriter().open(tmp_path / "a.laz", table.take(slice(0)), stored) as sink:
            sink.write(table)

        assert LasReader(tmp_path / "a.laz").encoding == stored
        assert LasReader(tmp_path / "a.laz").read().y.tolist() == [5_612_001.5]

    def test_an_offset_far_from_zero_is_kept_with_a_fine_step(self, tmp_path):
        """What counts is how far the points are from it, not from the origin."""
        stored = LasEncoding((1e-4, 1e-4, 1e-4), (463_000.5, -463_000.5, 0.0))
        table = PointRecords([463_001.0, 463_100.0], [-463_001.0, -463_100.0], [0.0, 1.0])

        assert LasReader(LasWriter().write(table, tmp_path / "a.laz", stored)).encoding == stored

    def test_a_round_coordinate_stays_round(self, tmp_path):
        """Whatever the lowest one is. 1.0 came back as 1.0049."""
        table = PointRecords([0.0049, 1.0, 2.5], np.zeros(3), np.zeros(3))

        assert LasReader(LasWriter().write(table, tmp_path / "a.laz")).read().x.tolist() == [0.0, 1.0, 2.5]

    def test_what_the_caller_asks_for_wins_over_the_encoding(self, records, tmp_path):
        """And an encoding of another format means nothing here."""
        stored = LasEncoding((0.5, 0.5, 0.5), (7, 7, 7))
        other = Encoding()

        asked = LasReader(
            LasWriter().write(records, tmp_path / "a.las", stored, scales=(0.001,) * 3, offsets=(1, 1, 1))
        )
        plain = LasReader(LasWriter().write(records, tmp_path / "b.las", other))

        assert (asked.header.scales, asked.header.offsets) == ((0.001,) * 3, (1.0, 1.0, 1.0))
        assert plain.header.scales == (0.01,) * 3

    def test_a_table_with_other_attributes_is_refused(self, records, tmp_path):
        """They would be written as zeros, or lost, without a word."""
        sink = LasWriter().open(tmp_path / "out.laz", records)
        without = records.select(("intensity",))

        with pytest.raises(MissingDimensionError, match=r"one file needs the attributes .*'red'.*this one has"):
            sink.write(without)
        sink.abandon()

    def test_a_failed_write_leaves_no_file(self, records, tmp_path):
        """Half a file would read as a whole one."""
        sink = LasWriter().open(tmp_path / "half.laz", records)
        sink.write(records)
        with pytest.raises(RuntimeError, match="half way"), sink:
            raise RuntimeError("half way")

        assert list(tmp_path.iterdir()) == []

    def test_a_failed_write_leaves_the_file_that_was_there(self, records, tmp_path):
        """It is replaced by a whole one or not at all."""
        path = LasWriter().write(records, tmp_path / "keep.laz")
        far = records.with_coordinates(records.x * 1e12, records.y, records.z)

        with pytest.raises(OverflowError):
            LasWriter().write(far, path, scales=(0.01,) * 3)

        assert list(tmp_path.iterdir()) == [path]
        assert len(LasReader(path).read()) == 100

    def test_a_file_can_be_rewritten_from_itself(self, records, tmp_path):
        """In chunks, so it is read while the new one is written."""
        path = LasWriter().write(records, tmp_path / "tile.laz")
        reader = LasReader(path)

        with LasWriter().open(path, reader.read(), reader.encoding) as sink:
            for chunk in reader.iter_chunks(30):
                sink.write(chunk.take(chunk.column("intensity") > 30_000))

        kept = LasReader(path).read().column("intensity")
        assert len(kept) == np.count_nonzero(records.column("intensity") > 30_000)

    def test_a_point_without_a_place_is_refused(self, records, tmp_path):
        """LAS has no number for it, and it used to leave no point of the file with one."""
        masked = records.with_coordinates(np.where(np.arange(100) == 7, np.nan, records.x), records.y, records.z)

        with pytest.raises(ValueError, match="1 of 100 points have no finite place"):
            LasWriter().write(masked, tmp_path / "out.laz")
        assert list(tmp_path.iterdir()) == []

    def test_nothing_written_gives_an_empty_file(self, records, tmp_path):
        """A pipeline that kept no point still leaves a valid file."""
        with LasWriter().open(tmp_path / "none.laz", records):
            pass

        assert LasReader(tmp_path / "none.laz").header.count == 0

    def test_an_unknown_option_is_refused(self, records, tmp_path):
        """A typo must not change nothing."""
        writer = LasWriter()

        with pytest.raises(TypeError, match=r"no option\(s\) \['scale'\]"):
            writer.write(records, tmp_path / "out.laz", scale=0.001)
        with pytest.raises(UnsupportedFormatError, match="not a LAS/LAZ file"):
            writer.write(records, tmp_path / "out.xyz")


class TestThePrecisionTravels:
    """A cloud written without options is written on the grid its file had."""

    @pytest.fixture
    def survey(self, tmp_path) -> PointCloud:
        """A millimetre survey in RD New, read from its file."""
        rng = np.random.default_rng(0)
        x, y, z = rng.integers(0, 1_000_000, (3, 500)) * 0.001
        given = {"intensity": np.arange(500), "classification": np.ones(500)}
        cloud = PointCloud(x + 155_000, y + 463_000, z, crs=28992, **given)
        return PointCloud.read_file(cloud.to_file(tmp_path / "survey.laz", scales=(0.001,) * 3))

    @pytest.mark.parametrize(
        "step",
        [
            lambda cloud: cloud,
            lambda cloud: cloud.clip(bbox=(155_200, 463_200, 155_900, 463_900)).filter(classification=1),
            lambda cloud: cloud.select(np.arange(0, 500, 7)),
            lambda cloud: cloud.with_attributes(label=np.zeros(cloud.count)),
            lambda cloud: PointCloud.merge([cloud, cloud.select(np.zeros(500, bool))]),
            lambda cloud: PointCloud.merge(
                [cloud, PointCloud(cloud.x, cloud.y, cloud.z, crs=28992, **cloud.attributes)]
            ),
            lambda cloud: PointCloud.merge(list(PointCloud.iter_chunks(cloud.source, 200))),
        ],
        ids=["as read", "clip and filter", "select", "with_attributes", "with nothing", "with arrays", "in chunks"],
    )
    def test_no_digit_is_lost(self, survey, tmp_path, step):
        """Until now every one of these came back rounded to the centimetre."""
        cloud = step(survey)

        back = PointCloud.read_file(cloud.to_file(tmp_path / "back.laz"))

        for axis in ("x", "y", "z"):
            np.testing.assert_allclose(getattr(back, axis), getattr(cloud, axis), rtol=0, atol=1e-9)

    def test_as_read_it_is_exact(self, survey, tmp_path):
        """The same offset as well as the same step, so the same numbers."""
        back = PointCloud.read_file(survey.to_file(tmp_path / "back.laz"))

        np.testing.assert_array_equal(back.records.to_structured(), survey.records.to_structured())

    def test_a_window_has_the_precision_of_its_source(self, sample_copc, sample_ept_binary, tmp_path):
        """Both kinds."""
        for source in (sample_copc, sample_ept_binary):
            window = PointCloud.read_window(source, level=0)
            back = PointCloud.read_file(window.to_file(tmp_path / "window.laz"))

            np.testing.assert_array_equal(back.x, window.x)
            assert LasReader(back.source).header.offsets[0] == 155000.0

    def test_longitude_and_latitude_get_a_step_in_degrees(self, survey, tmp_path):
        """One of 0.01 degrees moved every point by up to 550 metres. The step of the height is still good."""
        degrees = survey.to_crs("EPSG:4326")

        back = PointCloud.read_file(degrees.to_file(tmp_path / "degrees.laz"))

        assert LasReader(back.source).header.scales == (1e-7, 1e-7, 0.001)
        np.testing.assert_allclose(back.x, degrees.x, rtol=0, atol=0.51e-7)
        np.testing.assert_allclose(back.to_crs(28992).y, survey.y, rtol=0, atol=0.02)

    def test_arrays_in_degrees_as_well(self, tmp_path):
        """No file said anything about them. All of the world fits."""
        world = PointCloud(x=[-180.0, 5.1234567, 180.0], y=[-90.0, 52.1, 90.0], z=np.zeros(3), crs=4326)

        back = PointCloud.read_file(world.to_file(tmp_path / "world.laz"))

        np.testing.assert_allclose(back.x, world.x, rtol=0, atol=1e-9)

    def test_moved_points_keep_a_step_only_when_it_is_fine(self, tmp_path):
        """Whole millimetres turned into metres would all be rounded away with a step of one."""
        whole = PointCloud(x=[0.0, 1500.0, 2750.0], y=np.zeros(3), z=np.zeros(3))
        millimetres = PointCloud.read_file(whole.to_file(tmp_path / "mm.las", scales=(1, 1, 1e-4)))

        metres = millimetres.apply(AffineTransform(np.diag([0.001, 0.001, 0.001, 1.0])))
        header = LasReader(metres.to_file(tmp_path / "m.las")).header

        assert header.scales == (0.01, 0.01, 1e-4)
        assert PointCloud.read_file(tmp_path / "m.las").x.tolist() == [0.0, 1.5, 2.75]

    def test_points_far_apart_get_a_larger_step(self, tmp_path):
        """800 km in tenths of a millimetre is more than LAS can number. Asked for, it is refused."""
        tiles = [PointCloud(x=[x], y=[0.0], z=[0.0], crs=32631) for x in (100_000.1234, 900_000.1234)]
        fine = [
            PointCloud.read_file(tile.to_file(tmp_path / f"{n}.laz", scales=(1e-4,) * 3))
            for n, tile in enumerate(tiles)
        ]
        merged = PointCloud.merge(fine)

        header = LasReader(merged.to_file(tmp_path / "merged.laz")).header

        assert header.scales == (0.001, 1e-4, 1e-4)
        with pytest.raises(OverflowError):
            merged.to_file(tmp_path / "asked.laz", scales=(1e-4,) * 3)

    def test_an_offset_is_kept_when_both_files_have_it(self):
        """The same grid on both sides; otherwise the writer chooses one."""
        one, other = LasEncoding((0.01,) * 3, (5.0, 5.0, 0.0)), LasEncoding((0.001,) * 3, (5.0, 6.0, 0.0))

        assert one.merged_with(LasEncoding((0.001,) * 3, one.offsets)) == LasEncoding((0.001,) * 3, one.offsets)
        assert one.merged_with(other) == LasEncoding((0.001,) * 3)

    def test_an_encoding_of_another_format_is_not_merged(self):
        """There is no telling what it means."""
        assert LasEncoding((0.001,) * 3).merged_with(Encoding()) is None
