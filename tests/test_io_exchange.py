"""The formats points are exchanged in with other programs: plain PLY, PCD and text."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from pointclouds import PointCloud
from pointclouds.errors import UnsupportedFormatError
from pointclouds.io import FORMATS
from pointclouds.io.base import storable
from pointclouds.io.ply import PlyFile

SUFFIXES = [".ply", ".pcd", ".csv", ".xyz", ".txt"]


@pytest.fixture
def cloud() -> PointCloud:
    """300 points far from the origin, with standard attributes, two of its own and a vector."""
    rng = np.random.default_rng(4)
    return PointCloud(
        *rng.uniform((155_000, 463_000, -5), (156_000, 464_000, 90), (300, 3)).T, crs="EPSG:28992",
        intensity=rng.integers(0, 65_536, 300), classification=rng.integers(0, 20, 300),
        gps_time=3.4e8 + rng.uniform(0, 100, 300), amplitude=rng.uniform(0, 1, 300).astype(np.float32),
        track=rng.integers(-9, 9, 300, dtype=np.int32), normal=rng.uniform(-1, 1, (300, 3)).astype(np.float32),
    )  # fmt: skip


@pytest.mark.parametrize("suffix", SUFFIXES)
class TestEveryFormat:
    """What a cloud gets back from each of them."""

    def test_a_cloud_comes_back(self, cloud, tmp_path, suffix):
        """Every value of every attribute, to the last digit, and the CRS where the format has a place for it."""
        back = PointCloud.read_file(cloud.to_file(tmp_path / f"cloud{suffix}"))

        assert back.dimensions == cloud.dimensions
        for name in ("x", "y", "z", *cloud.attributes):
            given = cloud.records.column(name)
            np.testing.assert_array_equal(back.records.column(name).astype(given.dtype), given)
        assert back.crs == (cloud.crs if suffix in (".ply", ".pcd") else None)

    def test_types_survive_where_the_format_has_them(self, cloud, tmp_path, suffix):
        """Text has none: a dimension of its own comes back in 64 bits."""
        back = PointCloud.read_file(cloud.to_file(tmp_path / f"cloud{suffix}"))

        amplitude, track = (np.float32, np.int32) if suffix in (".ply", ".pcd") else (np.float64, np.float64)
        assert back.attributes["amplitude"].dtype == amplitude
        assert back.attributes["track"].dtype == track
        assert back.classification.dtype == np.uint8

    def test_only_coordinates(self, tmp_path, suffix):
        """And hardly any of them, or none."""
        for count in (0, 1, 2):
            few = PointCloud(np.arange(count) + 0.1, np.zeros(count), np.zeros(count))
            back = PointCloud.read_file(few.to_file(tmp_path / f"{count}{suffix}"))
            assert (back.x.tolist(), back.dimensions) == (few.x.tolist(), ("X", "Y", "Z"))

    def test_a_point_without_a_place(self, tmp_path, suffix):
        """These formats can say so, where LAS cannot."""
        cloud = PointCloud(x=np.array([1.0, np.nan]), y=np.array([1.0, -np.inf]), z=np.zeros(2))

        back = PointCloud.read_file(cloud.to_file(tmp_path / f"nan{suffix}"))

        np.testing.assert_array_equal(back.to_array(), cloud.to_array())

    def test_a_part_of_the_columns(self, cloud, tmp_path, suffix):
        """The coordinates always come along; one the file does not have is named."""
        reader = FORMATS.open(cloud.to_file(tmp_path / f"cloud{suffix}"))

        assert reader.read(("Track", "nir")).names == ("x", "y", "z", "track"), "no near-infrared, as in a LAS file"
        with pytest.raises(ValueError, match=r"has no \['nothing'\]; it has \['x', 'y', 'z', 'intensity'"):
            reader.read(("nothing",))

    def test_an_option_is_refused(self, cloud, suffix, tmp_path):
        """There is none to give; and what was there stays."""
        path = cloud.to_file(tmp_path / f"keep{suffix}")
        writer = FORMATS.writer_for(path)

        with pytest.raises(TypeError, match="no option"):
            writer.write(cloud.records, path, digits=3)
        assert PointCloud.read_file(path).count == 300


class TestNames:
    """What an attribute is called has to survive a header whose words are separated by spaces."""

    @pytest.mark.parametrize("suffix", SUFFIXES)
    def test_a_name_with_a_space(self, tmp_path, suffix):
        """LAS allows it. Where the format does not, it gets an underscore, as it would in Python."""
        cloud = PointCloud(np.zeros(2), np.zeros(2), np.zeros(2), **{"pulse width": [4.5, 5.5], "speed": [1.5, 2.5]})

        back = PointCloud.read_file(cloud.to_file(tmp_path / f"a{suffix}"))

        assert set(back.attributes) == {"pulse width" if suffix == ".csv" else "pulse_width", "speed"}
        assert back.attributes["speed"].tolist() == [1.5, 2.5]

    @pytest.mark.parametrize("suffix", [".ply", ".pcd", ".txt"])
    def test_two_that_would_become_one_are_refused(self, tmp_path, suffix):
        """One of them would be lost, or the file could not be read."""
        cloud = PointCloud(np.zeros(1), np.zeros(1), np.zeros(1), **{"pulse width": [4.5], "pulse_width": [5.5]})

        with pytest.raises(ValueError, match="'pulse width' and 'pulse_width'"):
            cloud.to_file(tmp_path / f"a{suffix}")
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("suffix", SUFFIXES)
    def test_a_name_that_looks_like_something_else(self, tmp_path, suffix):
        """One that starts with an underscore, as the padding of PCD does, and values of values with a comma."""
        cloud = PointCloud(np.zeros(1), np.zeros(1), np.zeros(1), _mark=[4.5], tensor=np.arange(4.0).reshape(1, 2, 2))

        back = PointCloud.read_file(cloud.to_file(tmp_path / f"a{suffix}"))

        assert back.attributes["_mark"].tolist() == [4.5]
        assert back.attributes["tensor"].ravel().tolist() == [0.0, 1.0, 2.0, 3.0]


class TestAnIntensityOfFractions:
    """PCL and CloudCompare store it so. LAS has whole numbers, which is no reason to cut the fractions off."""

    @pytest.mark.parametrize("values", [[0.37, 0.92], [-5.0, 70_000.0], [np.nan, 3.0]], ids=["shares", "wide", "nan"])
    @pytest.mark.parametrize("suffix", SUFFIXES)
    def test_it_is_kept_as_it_is(self, tmp_path, suffix, values):
        """In every format, and through a frame or an array as well."""
        path = tmp_path / f"a{suffix}"
        columns = {"x": [0.0, 1.0], "y": [0.0, 0.0], "z": [0.0, 0.0], "Intensity": np.array(values, np.float32)}
        PointCloud(columns["x"], columns["y"], columns["z"], level=columns["Intensity"]).to_file(path)
        path.write_bytes(path.read_bytes().replace(b"level", b"intensity"))

        cloud = PointCloud.read_file(path)

        assert cloud.intensity.dtype.kind == "f"
        np.testing.assert_array_equal(cloud.intensity.astype(np.float32), columns["Intensity"])
        assert cloud.filter(intensity=(0.9, 1.0)).count == (1 if values[1] == 0.92 else 0)

    def test_whole_numbers_get_the_type_they_always_have(self, tmp_path):
        """Whatever type the file has them in."""
        path = tmp_path / "a.csv"
        path.write_text("x,y,z,intensity,classification\n0,0,0,65535.0,2\n1,0,0,0,31\n")

        cloud = PointCloud.read_file(path)

        assert (cloud.intensity.dtype, cloud.classification.dtype) == (np.uint16, np.uint8)
        assert cloud.intensity.tolist() == [65535, 0]

    def test_a_las_file_cannot_hold_them(self, tmp_path):
        """It says so, and how to go on. Until then nothing is lost."""
        path = tmp_path / "a.csv"
        path.write_text("x,y,z,intensity\n0,0,0,0.25\n1,0,0,1\n")
        cloud = PointCloud.read_file(path)

        with pytest.raises(ValueError, match="LAS stores 'intensity' as uint16, which does not hold every value of it"):
            cloud.to_file(tmp_path / "a.laz")
        scaled = cloud.with_attributes(intensity=cloud.intensity * 1000).to_file(tmp_path / "a.laz")
        assert PointCloud.read_file(scaled).intensity.tolist() == [250, 1000]


class TestNumberTypes:
    """A format that lacks a type gets one that holds the same values, or nothing."""

    def test_whole_numbers_of_64_bits(self, tmp_path):
        """PLY has none. PCD does."""
        small, large = np.array([1, -70_000]), np.array([1, 2**40])
        cloud = PointCloud(
            np.zeros(2), np.zeros(2), np.zeros(2), small=small, large=large, flag=np.array([True, False])
        )

        ply, pcd = (PointCloud.read_file(cloud.to_file(tmp_path / name)) for name in ("a.ply", "a.pcd"))

        assert [ply.attributes[name].dtype.str for name in ("small", "large", "flag")] == ["<i4", "<f8", "|u1"]
        assert ply.attributes["large"].tolist() == pcd.attributes["large"].tolist() == [1, 2**40]
        assert pcd.attributes["large"].dtype == np.int64

    def test_one_that_no_type_holds_is_refused(self, tmp_path):
        """2**60 + 1 is not a number of 64-bit fractions. Rounding it would change an identity."""
        cloud = PointCloud(np.zeros(1), np.zeros(1), np.zeros(1), ident=np.array([2**60 + 1]))

        with pytest.raises(ValueError, match="no number type that holds every value of 'ident'"):
            cloud.to_file(tmp_path / "a.ply")
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("value", [2**64 - 1, 2**53 + 1])
    def test_the_largest_ones(self, tmp_path, value):
        """The nearest fraction is equal to them when NumPy compares, and is another number."""
        cloud = PointCloud(np.zeros(1), np.zeros(1), np.zeros(1), ident=np.array([value], np.uint64))

        with pytest.raises(ValueError, match="'ident'"):
            cloud.to_file(tmp_path / "a.ply")
        assert PointCloud.read_file(cloud.to_file(tmp_path / "a.pcd")).attributes["ident"].tolist() == [value]

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (-(2**31), "i4"), (2**31 - 1, "i4"), (2**31, "u4"), (2**32 - 1, "u4"), (2**32, "f8"), (-(2**31) - 1, "f8"),
            (2**53, "f8"), (-(2**53), "f8"), (2**53 + 1, None), (-(2**53) - 1, None),
        ],
    )  # fmt: skip
    def test_the_first_type_that_holds_it(self, value, expected):
        """At the ends of what each of them holds. No value fits by being rounded."""
        column = np.array([0, value])

        if expected is None:
            with pytest.raises(ValueError, match="'n'"):
                storable("n", column, ("i4", "u4", "f8"))
        else:
            stored = storable("n", column, ("i4", "u4", "f8"))
            assert (stored.dtype.str[1:], [int(number) for number in stored]) == (expected, [0, value])

    def test_a_type_only_one_of_two_can_take_over(self):
        """More digits than double has are refused, not dropped."""
        assert storable("half", np.array([0.5], np.float16), ("f8",)).dtype == np.float64
        assert storable("gap", np.array([0.5, np.nan], np.float16), ("f4",)).dtype == np.float32
        assert storable("constant", np.array([7, 7]), ("i4",)).dtype == np.int32
        with pytest.raises(ValueError, match="'fine'"):
            storable("fine", np.array([0.1]), ("f4",))

    def test_half_precision(self, tmp_path):
        """Is written in single."""
        cloud = PointCloud(np.zeros(1), np.zeros(1), np.zeros(1), half=np.array([0.1], np.float16))

        back = PointCloud.read_file(cloud.to_file(tmp_path / "a.ply"))

        assert back.attributes["half"].tolist() == cloud.attributes["half"].tolist()
        assert back.attributes["half"].dtype == np.float32


class TestPlyFromElsewhere:
    """Files as other programs write them."""

    def test_cloudcompare(self, tmp_path):
        """Text, with its own spelling of normals and fields, and a face element without faces."""
        path = tmp_path / "cc.ply"
        path.write_text(
            "ply\nformat ascii 1.0\ncomment crs of the site is unknown\nobj_info Generated by CloudCompare!\n"
            "element vertex 2\nproperty double x\nproperty double y\nproperty double z\nproperty uchar red\n"
            "property float nx\nproperty float ny\nproperty float nz\nproperty float scalar_Intensity\n"
            "property float scalar_Roughness\nelement face 0\nproperty list uchar int vertex_indices\nend_header\n"
            "1.5 2 3 255 0 0 1 120 0.25\n4 5 6 0 0 1 0 7 0.5\n"
        )

        cloud = PointCloud.read_file(path)

        assert cloud.dimensions[3:] == ("red", "normal_x", "normal_y", "normal_z", "intensity", "roughness")
        assert (cloud.x.tolist(), cloud.red.tolist(), cloud.intensity.tolist()) == ([1.5, 4.0], [255, 0], [120, 7])
        assert cloud.crs is None

    def test_a_mesh_is_refused(self, tmp_path):
        """Its vertices are corners, not measurements."""
        path = tmp_path / "mesh.ply"
        path.write_text(
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\n"
            "element face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n3 0 0 0\n"
        )

        with pytest.raises(UnsupportedFormatError, match="'mesh.ply' is a mesh"):
            PointCloud.read_file(path)

    def test_text_after_another_element(self, tmp_path):
        """A line each, which are skipped; and a file that ends early says so."""
        path = tmp_path / "camera.ply"
        text = (
            "ply\nformat ascii 1.0\nelement camera 2\nproperty float focal\nelement vertex 2\nproperty float x\n"
            "property float y\nproperty float z\nend_header\n35\n50\n1 2 3\n4 5 6\n"
        )
        path.write_text(text)
        assert PlyFile(path).vertices()["x"].tolist() == [1, 4]

        path.write_text(text.removesuffix("4 5 6\n"))
        with pytest.raises(UnsupportedFormatError, match="ends after 1 of its 2 vertices"):
            PointCloud.read_file(path)


class TestWhatIsWritten:
    """The files themselves, for the programs that read them."""

    @pytest.fixture
    def two(self) -> PointCloud:
        """Two points with an attribute."""
        return PointCloud(np.array([1.5, 2.0]), np.zeros(2), np.array([0.1, 3.0]), speed=np.array([7, 8], np.int16))

    def test_text(self, two, tmp_path):
        """Commas and a heading for a spreadsheet; spaces and a comment otherwise, and none for bare coordinates."""
        bare = PointCloud(two.x, two.y, two.z)

        assert two.to_file(tmp_path / "a.CSV").read_text() == "x,y,z,speed\n1.5,0.0,0.1,7\n2.0,0.0,3.0,8\n"
        assert two.to_file(tmp_path / "a.txt").read_text() == "# x y z speed\n1.5 0.0 0.1 7\n2.0 0.0 3.0 8\n"
        assert bare.to_file(tmp_path / "b.csv").read_text().startswith("x,y,z\n")
        assert bare.to_file(tmp_path / "b.xyz").read_text() == "1.5 0.0 0.1\n2.0 0.0 3.0\n"

    def test_pcd(self, two, tmp_path):
        """Every entry PCL asks for: one row of points, seen from the origin without a turn."""
        header = two.to_file(tmp_path / "a.pcd").read_bytes().split(b"DATA binary\n")[0].decode().splitlines()

        assert header[1:] == [
            "VERSION 0.7", "FIELDS x y z speed", "SIZE 8 8 8 2", "TYPE F F F I", "COUNT 1 1 1 1", "WIDTH 2", "HEIGHT 1",
            "VIEWPOINT 0 0 0 1 0 0 0", "POINTS 2",
        ]  # fmt: skip

    def test_ply(self, two, tmp_path):
        """Binary and little-endian."""
        content = two.with_crs(28992).to_file(tmp_path / "a.ply").read_bytes()

        assert content.split(b"end_header\n")[0].decode().splitlines() == [
            "ply", "format binary_little_endian 1.0", "comment crs EPSG:28992", "element vertex 2", "property double x",
            "property double y", "property double z", "property short speed",
        ]  # fmt: skip
        assert len(content.split(b"end_header\n")[1]) == 2 * 26


class TestPcdFromElsewhere:
    """Files as PCL writes them."""

    HEADER = "# .PCD v.7 - Point Cloud Data file format\n\nVERSION .7\n"

    def test_a_coloured_cloud(self, tmp_path):
        """Binary, organised in rows with a pixel that saw nothing, padded, the colour packed into a float."""
        path = tmp_path / "rgb.pcd"
        header = "FIELDS x y z _ rgb _\nSIZE 4 4 4 1 4 1\nTYPE F F F U F U\nCOUNT 1 1 1 4 1 12\nWIDTH 2\nHEIGHT 1\n"
        header += "VIEWPOINT 0 0 0 1 0 0 0\nPOINTS 2\nDATA binary\n"
        rows = [(1.0, 2.0, 3.0, 0xFF8001), (np.nan, np.nan, np.nan, 0)]
        body = b"".join(struct.pack("<3f4xI12x", *row) for row in rows)
        path.write_bytes((self.HEADER + header).encode() + body)

        cloud = PointCloud.read_file(path)

        assert cloud.dimensions == ("X", "Y", "Z", "red", "green", "blue")
        assert [cloud.red[0], cloud.green[0], cloud.blue[0]] == [255, 128, 1]
        assert np.isnan(cloud.x[1])

    def test_a_binary_file_that_ends_inside_a_point(self, tmp_path):
        """As one that was not copied to its end mostly does."""
        path = PointCloud(np.arange(5.0), np.zeros(5), np.zeros(5)).to_file(tmp_path / "cut.pcd")
        path.write_bytes(path.read_bytes()[:-10])

        with pytest.raises(UnsupportedFormatError, match="'cut.pcd' ends after 4 of its 5 points"):
            PointCloud.read_file(path)

    def test_text_with_a_vector(self, tmp_path):
        """And without the entries that can be left out."""
        path = tmp_path / "ascii.pcd"
        header = (
            "FIELDS x y z fpfh id\nSIZE 4 4 4 4 8\nTYPE F F F F U\nCOUNT 1 1 1 2 1\nWIDTH 2\nHEIGHT 1\nDATA ascii\n"
        )
        path.write_text(self.HEADER + header + "1 2 3 0.5 0.25 9\nnan 5 6 1 0 9007199254740993\n")

        cloud = PointCloud.read_file(path)

        assert cloud.attributes["fpfh"].tolist() == [[0.5, 0.25], [1.0, 0.0]]
        assert cloud.attributes["id"].tolist() == [9, 9007199254740993], "not by way of a fraction"
        assert cloud.y.tolist() == [2.0, 5.0]

    @pytest.mark.parametrize(
        ("rest", "message"),
        [
            (
                "FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nPOINTS 1\nDATA binary_compressed\n",
                "holds binary_compressed data",
            ),
            ("FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nPOINTS 9\nDATA ascii\n1 2 3\n", "ends after 1 of its 9 points"),
            ("FIELDS x y z\nSIZE 4 4\nTYPE F F F\nPOINTS 1\nDATA ascii\n1 2 3\n", "does not describe every field"),
            ("FIELDS x y z\nPOINTS 1\nDATA ascii\n1 2 3\n", r"its header has no \['SIZE', 'TYPE'\]"),
            ("", r"its header has no \['FIELDS', 'SIZE', 'TYPE', 'DATA'\]"),
        ],
    )
    def test_what_cannot_be_read_is_refused(self, tmp_path, rest, message):
        """Saying what is in the way."""
        path = tmp_path / "bad.pcd"
        path.write_text(self.HEADER + rest)

        with pytest.raises(UnsupportedFormatError, match=message):
            PointCloud.read_file(path)


class TestTextFromElsewhere:
    """Tables as they come."""

    @pytest.mark.parametrize(
        ("text", "names"),
        [
            ("1 2 3\n4 5 6\n", ("X", "Y", "Z")),
            ("1 2 3 40\n4 5 6 70\n", ("X", "Y", "Z", "column_4")),
            ("//X Y Z Intensity\n1 2 3 40\n4 5 6 70\n", ("X", "Y", "Z", "intensity")),
            ("# made by a scanner\n\n1\t2\t3\n4\t5\t6\n", ("X", "Y", "Z")),
            ("# two words\n# x y z ReturnNumber\n1 2 3 4\n4 5 6 7\n", ("X", "Y", "Z", "return_number")),
            ("Z;X;Y\n3;1;2\n6;4;5\n", ("X", "Y", "Z")),
            ("\ufeffx, y, z, my label\n1, 2, 3, 4\n4, 5, 6, 7\n", ("X", "Y", "Z", "my label")),
            ("  1.0   2.0  3e0\n  4 5 6 # the last\n", ("X", "Y", "Z")),
            ("# exported from CloudCompare\n1 2 3\n4 5 6\n", ("X", "Y", "Z")),
            ("# x y z intensity\n# units m m m\n1 2 3 9\n4 5 6 9\n", ("X", "Y", "Z", "intensity")),
            ("# date, time\n1 2 3\n4 5 6\n", ("X", "Y", "Z")),
            ("# Y X Z\n2 1 3\n5 4 6\n", ("X", "Y", "Z")),
            ("# x y z intensity\n1,2,3,40\n4,5,6,70\n", ("X", "Y", "Z", "intensity")),
            ("#X, Y, Z, Intensity\n1 2 3 40\n4 5 6 70\n", ("X", "Y", "Z", "intensity")),
            ("X, Y, Z, Intensity\n1 2 3 40\n4 5 6 70\n", ("X", "Y", "Z", "intensity")),
            ("y x z\n2\t1\t3\n5\t4\t6\n", ("X", "Y", "Z")),
            ("id;x;y;z\n9 1 2 3\n9 4 5 6\n", ("X", "Y", "Z", "id")),
            ("x\ty\tz\ta, b\n1\t2\t3\t4\n4\t5\t6\t7\n", ("X", "Y", "Z", "a, b")),
            ("Delft, 2020\n1 2 3\n4 5 6\n", ("X", "Y", "Z")),
            ("1 2 3 # one more\n4 5 6\n", ("X", "Y", "Z")),
            ("x,y,z,label\n1,2,3,4//one\n4,5,6,7\n", ("X", "Y", "Z", "label")),
        ],
        ids=[
            "bare",
            "unnamed",
            "cloudcompare",
            "comment",
            "two comments",
            "semicolons",
            "spreadsheet",
            "aligned",
            "a comment of three words",
            "a comment after the heading",
            "a comment with a comma",
            "another order",
            "words above commas",
            "commas in a comment above words",
            "commas above words",
            "words above tabs",
            "semicolons above words",
            "a comma in a name",
            "a title",
            "a comment behind the first point",
            "and right behind it",
        ],  # fmt: skip
    )
    def test_the_first_lines_tell_how_to_read_it(self, tmp_path, text, names):
        """The separator, and whether there is a heading."""
        path = tmp_path / "table.txt"
        path.write_text(text, encoding="utf-8")

        cloud = PointCloud.read_file(path)

        assert cloud.dimensions == names
        assert cloud.to_array().tolist() == [[1, 2, 3], [4, 5, 6]]

    @pytest.mark.parametrize("text", ["1 2 3\n4 5\n", "x y z\n1 2 three\n", "x y z\n1 2 3 4\n1 2 3\n"])
    def test_a_table_that_is_none_is_refused(self, tmp_path, text):
        """A row of another length, or a word among the numbers."""
        path = tmp_path / "notes.txt"
        path.write_text(text)

        with pytest.raises(UnsupportedFormatError, match="'notes.txt' is not a table of numbers"):
            PointCloud.read_file(path)

    def test_a_heading_with_more_names_than_columns_is_refused(self, tmp_path):
        """It says something about the columns, and there is no telling which of them it leaves out."""
        path = tmp_path / "table.csv"
        path.write_text("id,x,y,z\n1,2,3\n")

        with pytest.raises(UnsupportedFormatError, match="'table.csv' has a heading of 4 names above 3 columns"):
            PointCloud.read_file(path)

    def test_a_heading_that_names_no_coordinates_is_refused(self, tmp_path):
        """What it calls them can only be guessed at. The message has the file and the names."""
        path = tmp_path / "rd.csv"
        path.write_text("easting,northing,height\n1,2,3\n")

        with pytest.raises(UnsupportedFormatError, match="'rd.csv' has a heading that does not name .*easting"):
            PointCloud.read_file(path)

    def test_an_empty_file_has_no_points(self, tmp_path):
        """Nor has one with a heading only, whose columns it keeps."""
        (tmp_path / "a.csv").write_text("")
        (tmp_path / "b.csv").write_text("x,y,z,intensity\n")
        (tmp_path / "c.xyz").write_text("# x y z intensity\n")

        assert PointCloud.read_file(tmp_path / "a.csv").dimensions == ("X", "Y", "Z")
        assert PointCloud.read_file(tmp_path / "b.csv").dimensions == ("X", "Y", "Z", "intensity")
        assert PointCloud.read_file(tmp_path / "c.xyz").dimensions == ("X", "Y", "Z", "intensity")

    def test_the_crs_is_said_afterwards(self, tmp_path):
        """And the points stay where they are."""
        path = tmp_path / "rd.xyz"
        path.write_text("155000 463000 1\n")

        cloud = PointCloud.read_file(path).with_crs(28992)

        assert (cloud.x.tolist(), cloud.crs.to_epsg()) == ([155_000.0], 28992)


def test_a_crs_without_a_code_is_written_in_full(tmp_path):
    """On one line, which is all a comment has."""
    from pyproj import CRS

    site = CRS.from_proj4("+proj=tmerc +lat_0=52 +lon_0=5 +x_0=1000 +y_0=2000 +ellps=GRS80 +units=m")
    cloud = PointCloud(np.zeros(1), np.zeros(1), np.zeros(1), crs=site)

    for suffix in (".ply", ".pcd"):
        assert PointCloud.read_file(cloud.to_file(tmp_path / f"site{suffix}")).crs == site
