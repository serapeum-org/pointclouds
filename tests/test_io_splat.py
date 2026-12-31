"""Reading and writing Gaussian splat files (`.splat`, 3DGS `.ply`) through `PointCloud`."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from pointclouds import PointCloud
from pointclouds.errors import MissingDimensionError
from pointclouds.io import splat
from pointclouds.io.ply import PlyFile


def _pack_splat(positions, scales, rgba, rot_bytes) -> bytes:
    """Pack arrays into the 32-byte-per-splat `.splat` layout (position, scale, RGBA, rotation bytes)."""
    out = bytearray()
    for i in range(len(positions)):
        out += struct.pack("<3f", *positions[i])
        out += struct.pack("<3f", *scales[i])
        out += bytes(int(v) for v in rgba[i])
        out += bytes(int(v) for v in rot_bytes[i])
    return bytes(out)


@pytest.fixture
def splat_file(tmp_path):
    """A tiny two-splat `.splat` file with known position/scale/RGBA/rotation bytes, plus the expected arrays."""
    positions = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    scales = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float32)
    rgba = np.array([[255, 128, 0, 200], [10, 20, 30, 255]], dtype=np.uint8)
    rot_bytes = np.array([[128, 160, 96, 192], [0, 255, 128, 64]], dtype=np.uint8)
    path = tmp_path / "scene.splat"
    path.write_bytes(_pack_splat(positions, scales, rgba, rot_bytes))

    expected = {
        "positions": positions,
        "scales": scales,
        "color": rgba[:, :3].astype(np.float32) / 255.0,
        "opacity": rgba[:, 3].astype(np.float32) / 255.0,
        "rotation": (rot_bytes.astype(np.float32) - 128.0) / 128.0,
    }
    return path, expected


class TestReadSplat:
    """`PointCloud.read_file` decodes a `.splat` file into xyz plus scale/rotation/opacity/color attributes."""

    def test_positions_and_count(self, splat_file):
        """x/y/z come straight from the position floats, one point per 32-byte splat."""
        path, expected = splat_file
        cloud = PointCloud.read_file(path)

        assert len(cloud) == 2
        np.testing.assert_array_equal(cloud.x, expected["positions"][:, 0].astype(np.float64))
        np.testing.assert_array_equal(cloud.y, expected["positions"][:, 1].astype(np.float64))
        np.testing.assert_array_equal(cloud.z, expected["positions"][:, 2].astype(np.float64))

    def test_scale_is_carried_verbatim(self, splat_file):
        """`.splat` stores a linear per-axis scale; it is carried as an (N, 3) attribute unchanged."""
        path, expected = splat_file
        cloud = PointCloud.read_file(path)

        assert cloud.scale.shape == (2, 3)
        np.testing.assert_allclose(cloud.scale, expected["scales"], rtol=0, atol=1e-6)

    def test_color_and_opacity_are_0_to_1_floats(self, splat_file):
        """RGBA bytes decode to a 0-1 float color (N, 3) and a 0-1 opacity (N,)."""
        path, expected = splat_file
        cloud = PointCloud.read_file(path)

        np.testing.assert_allclose(cloud.color, expected["color"], rtol=0, atol=1e-6)
        np.testing.assert_allclose(cloud.opacity, expected["opacity"], rtol=0, atol=1e-6)

    def test_rotation_is_w_first_quaternion(self, splat_file):
        """Rotation bytes decode as (byte - 128) / 128 into a w-first (N, 4) quaternion."""
        path, expected = splat_file
        cloud = PointCloud.read_file(path)

        assert cloud.rotation.shape == (2, 4)
        np.testing.assert_allclose(cloud.rotation, expected["rotation"], rtol=0, atol=1e-6)

    def test_no_crs(self, splat_file):
        """A `.splat` file carries no georeferencing, so the cloud's CRS is None."""
        path, _ = splat_file
        assert PointCloud.read_file(path).crs is None


_PLY_VERTEX_PROPS = [
    "x",
    "y",
    "z",
    "scale_0",
    "scale_1",
    "scale_2",
    "rot_0",
    "rot_1",
    "rot_2",
    "rot_3",
    "opacity",
    "f_dc_0",
    "f_dc_1",
    "f_dc_2",
]


def _write_3dgs_ply(path, columns, *, with_face=False, byte_order="binary_little_endian", extra_props=()):
    """Write a minimal binary 3DGS `.ply` from a name->(N,) float array mapping, in property order."""
    names = _PLY_VERTEX_PROPS + list(extra_props)
    n = len(columns["x"])
    header = ["ply", f"format {byte_order} 1.0", f"element vertex {n}"]
    header += [f"property float {name}" for name in names]
    if with_face:
        header += ["element face 0", "property list uchar int vertex_indices"]
    header += ["end_header", ""]
    order = "<" if byte_order == "binary_little_endian" else ">"
    table = np.empty((n, len(names)), dtype=f"{order}f4")
    for j, name in enumerate(names):
        table[:, j] = columns.get(name, np.zeros(n))
    with open(path, "wb") as fh:
        fh.write("\n".join(header).encode("ascii"))
        fh.write(table.tobytes())


@pytest.fixture
def ply_3dgs_file(tmp_path):
    """A tiny two-vertex 3DGS `.ply` with known stored values, plus the expected render-ready arrays."""
    scale_log = np.array([[-1.0, -2.0, -3.0], [0.0, 1.0, 2.0]], dtype=np.float32)
    rot = np.array([[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5]], dtype=np.float32)
    opacity_logit = np.array([0.0, 2.0], dtype=np.float32)
    f_dc = np.array([[0.0, 1.0, -1.0], [2.0, 0.0, -2.0]], dtype=np.float32)
    columns = {
        "x": np.array([1.0, 4.0], np.float32),
        "y": np.array([2.0, 5.0], np.float32),
        "z": np.array([3.0, 6.0], np.float32),
        "scale_0": scale_log[:, 0],
        "scale_1": scale_log[:, 1],
        "scale_2": scale_log[:, 2],
        "rot_0": rot[:, 0],
        "rot_1": rot[:, 1],
        "rot_2": rot[:, 2],
        "rot_3": rot[:, 3],
        "opacity": opacity_logit,
        "f_dc_0": f_dc[:, 0],
        "f_dc_1": f_dc[:, 1],
        "f_dc_2": f_dc[:, 2],
    }
    path = tmp_path / "point_cloud.ply"
    _write_3dgs_ply(path, columns)
    expected = {
        "x": columns["x"].astype(np.float64),
        "y": columns["y"].astype(np.float64),
        "z": columns["z"].astype(np.float64),
        "scale": np.exp(scale_log),
        "rotation": rot,
        "opacity": 1.0 / (1.0 + np.exp(-opacity_logit)),
        "color": 0.5 + 0.28209479 * f_dc,
    }
    return path, expected, columns


class TestRead3dgsPly:
    """`PointCloud.read_file` decodes a 3DGS `.ply`, applying the log/sigmoid/SH-DC conversions."""

    def test_positions_and_count(self, ply_3dgs_file):
        """x/y/z come from the vertex floats, one point per vertex."""
        path, expected, _ = ply_3dgs_file
        cloud = PointCloud.read_file(path)
        assert len(cloud) == 2
        np.testing.assert_allclose(cloud.x, expected["x"], rtol=0, atol=1e-6)

    def test_scale_is_exponentiated(self, ply_3dgs_file):
        """The stored log-scale becomes a linear (N, 3) scale via exp."""
        path, expected, _ = ply_3dgs_file
        np.testing.assert_allclose(PointCloud.read_file(path).scale, expected["scale"], rtol=1e-5, atol=1e-6)

    def test_opacity_is_sigmoid(self, ply_3dgs_file):
        """The stored pre-sigmoid opacity becomes a 0-1 opacity via the logistic sigmoid."""
        path, expected, _ = ply_3dgs_file
        np.testing.assert_allclose(PointCloud.read_file(path).opacity, expected["opacity"], rtol=1e-5, atol=1e-6)

    def test_color_from_sh_dc(self, ply_3dgs_file):
        """The spherical-harmonic DC term becomes a color via 0.5 + 0.28209479 * f_dc."""
        path, expected, _ = ply_3dgs_file
        np.testing.assert_allclose(PointCloud.read_file(path).color, expected["color"], rtol=1e-5, atol=1e-6)

    def test_rotation_is_w_first_as_stored(self, ply_3dgs_file):
        """rot_0..3 are carried as a w-first (N, 4) quaternion, unchanged."""
        path, expected, _ = ply_3dgs_file
        np.testing.assert_allclose(PointCloud.read_file(path).rotation, expected["rotation"], rtol=0, atol=1e-6)

    def test_no_crs(self, ply_3dgs_file):
        """A 3DGS `.ply` carries no georeferencing, so the cloud's CRS is None."""
        path, _, _ = ply_3dgs_file
        assert PointCloud.read_file(path).crs is None

    def test_mesh_ply_is_rejected(self, tmp_path):
        """A `.ply` with a face element is a mesh, not a splat set, and is rejected with a clear message."""
        columns = {name: np.zeros(1, np.float32) for name in _PLY_VERTEX_PROPS}
        path = tmp_path / "mesh.ply"
        _write_3dgs_ply(path, columns, with_face=True)
        with pytest.raises(ValueError, match="face|mesh|3DGS"):
            PointCloud.read_file(path)

    def test_plain_vertex_ply_without_splat_fields_is_not_a_splat_set(self, tmp_path):
        """A `.ply` whose vertices lack scale_0/rot_0/f_dc_0 is not a 3DGS splat and is rejected."""
        path = tmp_path / "plain.ply"
        header = [
            "ply",
            "format binary_little_endian 1.0",
            "element vertex 1",
            "property float x",
            "property float y",
            "property float z",
            "end_header",
            "",
        ]
        with open(path, "wb") as fh:
            fh.write("\n".join(header).encode("ascii"))
            fh.write(np.zeros(3, "<f4").tobytes())
        with pytest.raises(ValueError, match="missing .*scale_0"):
            splat.read_3dgs_ply(path)
        assert PointCloud.read_file(path).dimensions == ("X", "Y", "Z"), "it is a plain point file, and read as one"


@pytest.fixture
def splat_cloud():
    """A two-point PointCloud carrying render-ready splat attributes, for write round-trip tests."""
    return PointCloud(
        x=np.array([1.0, 4.0]),
        y=np.array([2.0, 5.0]),
        z=np.array([3.0, 6.0]),
        scale=np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], np.float32),
        rotation=np.array([[1.0, 0.0, 0.0, 0.0], [0.5, -0.5, 0.5, -0.5]], np.float32),
        opacity=np.array([0.25, 0.75], np.float32),
        color=np.array([[0.1, 0.5, 0.9], [0.2, 0.4, 0.8]], np.float32),
    )


class TestWriteRoundTrip:
    """to_file writes `.splat` / 3DGS `.ply` and read_file reads the same splat set back."""

    def test_ply_round_trip_is_near_exact(self, splat_cloud, tmp_path):
        """The 3DGS `.ply` conversions are all invertible, so a write/read round-trip recovers the arrays."""
        out = splat_cloud.to_file(tmp_path / "rt.ply")
        back = PointCloud.read_file(out)

        np.testing.assert_allclose(back.x, splat_cloud.x, rtol=0, atol=1e-5)
        np.testing.assert_allclose(back.scale, splat_cloud.scale, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(back.opacity, splat_cloud.opacity, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(back.color, splat_cloud.color, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(back.rotation, splat_cloud.rotation, rtol=0, atol=1e-6)

    def test_ply_round_trip_reads_as_3dgs_not_mesh(self, splat_cloud, tmp_path):
        """The written `.ply` has no face element, so it reads back through the 3DGS path, not as a mesh."""
        out = splat_cloud.to_file(tmp_path / "rt.ply")
        assert b"face" not in out.read_bytes()[:400]
        assert len(PointCloud.read_file(out)) == 2

    def test_splat_round_trip_within_byte_quantisation(self, splat_cloud, tmp_path):
        """`.splat` stores color/opacity in 8 bits and rotation in bytes, so the round-trip is near-exact."""
        out = splat_cloud.to_file(tmp_path / "rt.splat")
        back = PointCloud.read_file(out)

        np.testing.assert_allclose(back.x, splat_cloud.x, rtol=0, atol=1e-5)
        np.testing.assert_allclose(back.scale, splat_cloud.scale, rtol=0, atol=1e-6)
        np.testing.assert_allclose(back.color, splat_cloud.color, rtol=0, atol=1.0 / 255 + 1e-6)
        np.testing.assert_allclose(back.opacity, splat_cloud.opacity, rtol=0, atol=1.0 / 255 + 1e-6)
        np.testing.assert_allclose(back.rotation, splat_cloud.rotation, rtol=0, atol=1.0 / 128 + 1e-6)

    def test_writing_a_non_splat_cloud_is_rejected(self, tmp_path):
        """A plain xyz cloud has no splat attributes, so writing it as a splat container fails clearly."""
        plain = PointCloud(x=np.zeros(2), y=np.zeros(2), z=np.zeros(2))
        with pytest.raises(ValueError, match="scale|rotation|opacity|color|splat"):
            plain.to_file(tmp_path / "bad.splat")


_NIKE_SPLAT_URL = "https://huggingface.co/cakewalk/splat-data/resolve/main/nike.splat"
_BONSAI_PLY_URL = (
    "https://huggingface.co/datasets/dylanebert/3dgs/resolve/main/bonsai/point_cloud/iteration_7000/point_cloud.ply"
)


def _download(url, dest):
    """Download `url` to `dest`, skipping the test with a clear reason if the network is unavailable."""
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 - fixed HTTPS data URL
            dest.write_bytes(response.read())
    except (urllib.error.URLError, TimeoutError) as exc:  # pragma: no cover - network-dependent
        pytest.skip(f"could not download {url}: {exc}")
    return dest


@pytest.mark.live
class TestReadRealSplatFiles:
    """Smoke-read the real splat files the issue points at, to prove the layouts hold on genuine data."""

    def test_read_real_nike_splat(self, tmp_path):
        """The nike.splat reads into a positive point count with 0-1 color/opacity and a w-first quaternion."""
        cloud = PointCloud.read_file(_download(_NIKE_SPLAT_URL, tmp_path / "nike.splat"))

        # Count is not pinned: the resolve/main URL is mutable, so assert the invariants, not the exact N.
        assert len(cloud) > 0
        assert cloud.scale.shape == (len(cloud), 3)
        assert cloud.rotation.shape == (len(cloud), 4)
        assert float(cloud.color.min()) >= 0.0
        assert float(cloud.color.max()) <= 1.0
        assert float(cloud.opacity.min()) >= 0.0
        assert float(cloud.opacity.max()) <= 1.0
        assert cloud.crs is None

    def test_read_real_bonsai_ply(self, tmp_path):
        """The real bonsai 3DGS .ply reads into a positive point count with the five splat arrays present."""
        cloud = PointCloud.read_file(_download(_BONSAI_PLY_URL, tmp_path / "bonsai.ply"))

        assert len(cloud) > 0
        assert cloud.scale.shape == (len(cloud), 3)
        assert cloud.rotation.shape == (len(cloud), 4)
        assert cloud.opacity.shape == (len(cloud),)
        assert float(cloud.scale.min()) > 0.0  # exp() is always positive
        assert cloud.crs is None


def _ply_bytes(header_lines, body=b""):
    """Assemble a PLY file from header lines (no trailing newline each) plus a raw binary body."""
    return ("\n".join(header_lines) + "\n").encode("ascii") + body


class TestSplatErrorPaths:
    """The reader/writer error branches: bad suffixes, malformed files and unsupported PLY variants."""

    def test_read_dispatcher_rejects_unknown_suffix(self, tmp_path):
        """`splat.read` refuses a suffix that is neither `.splat` nor `.ply`."""
        path = tmp_path / "x.obj"
        path.write_bytes(b"")
        with pytest.raises(ValueError, match="not a Gaussian splat file"):
            splat.read(path)

    def test_write_dispatcher_rejects_unknown_suffix(self, splat_cloud, tmp_path):
        """`splat.write` refuses a suffix that is neither `.splat` nor `.ply`."""
        with pytest.raises(ValueError, match="not a Gaussian splat file"):
            splat.write(
                tmp_path / "x.obj",
                x=splat_cloud.x,
                y=splat_cloud.y,
                z=splat_cloud.z,
                scale=splat_cloud.scale,
                rotation=splat_cloud.rotation,
                opacity=splat_cloud.opacity,
                color=splat_cloud.color,
            )

    def test_splat_size_not_a_multiple_is_rejected(self, tmp_path):
        """A `.splat` whose byte count is not a multiple of 32 is rejected."""
        path = tmp_path / "bad.splat"
        path.write_bytes(b"\x00" * 20)
        with pytest.raises(ValueError, match="whole multiple"):
            PointCloud.read_file(path)

    def test_ply_without_magic_is_rejected(self, tmp_path):
        """A file not starting with the `ply` magic is not a PLY."""
        path = tmp_path / "nope.ply"
        path.write_bytes(b"NOTPLY\nend_header\n")
        with pytest.raises(ValueError, match="ply' magic"):
            PointCloud.read_file(path)

    def test_ply_without_end_header_is_rejected(self, tmp_path):
        """A PLY with no `end_header` terminator is malformed."""
        path = tmp_path / "noend.ply"
        path.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 0\n")
        with pytest.raises(ValueError, match="end_header"):
            PointCloud.read_file(path)

    def test_ply_without_format_is_rejected(self, tmp_path):
        """A PLY header with a blank line and no `format` line is malformed (also covers blank-line skipping)."""
        path = tmp_path / "nofmt.ply"
        path.write_bytes(_ply_bytes(["ply", "", "element vertex 0", "end_header"]))
        with pytest.raises(ValueError, match="no 'format' line"):
            PointCloud.read_file(path)

    def test_ply_without_vertex_element_is_rejected(self, tmp_path):
        """A PLY with neither a vertex nor a face element is not a 3DGS splat set."""
        path = tmp_path / "novertex.ply"
        path.write_bytes(
            _ply_bytes(
                ["ply", "format binary_little_endian 1.0", "element camera 1", "property float view", "end_header"]
            )
        )
        with pytest.raises(ValueError, match="no 'vertex' element"):
            PointCloud.read_file(path)
        with pytest.raises(ValueError, match="no 'vertex' element"):
            splat.read_3dgs_ply(path)

    def test_an_ascii_ply_is_read(self, tmp_path):
        """Training writes binary files, but the text form holds the same numbers."""
        props = [f"property float {name}" for name in _PLY_VERTEX_PROPS]
        path = tmp_path / "ascii.ply"
        row = " ".join(["0.0"] * len(props)).encode() + b"\n"
        path.write_bytes(_ply_bytes(["ply", "format ascii 1.0", "element vertex 2", *props, "end_header"], row * 2))

        cloud = PointCloud.read_file(path)

        assert cloud.scale.tolist() == [[1.0] * 3] * 2, "a stored logarithm of 0"
        assert cloud.opacity.tolist() == [0.5, 0.5]

    def test_ply_unsupported_property_type_is_rejected(self, tmp_path):
        """A vertex property whose type is not in the PLY type table is reported clearly."""
        props = [f"property float {name}" for name in _PLY_VERTEX_PROPS] + ["property float16 weird"]
        path = tmp_path / "weird.ply"
        path.write_bytes(
            _ply_bytes(["ply", "format binary_little_endian 1.0", "element vertex 0", *props, "end_header"])
        )
        with pytest.raises(ValueError, match="unsupported vertex property type"):
            PointCloud.read_file(path)

    def test_the_cloud_knows_its_file(self, splat_file):
        """As one read from a LAS file does."""
        path, _ = splat_file

        assert PointCloud.read_file(path).source == path

    def test_read_file_lazy_with_splat_is_rejected(self, splat_file):
        """A splat file has no header-first lazy mode, so passing lazy= is refused."""
        path, _ = splat_file
        with pytest.raises(ValueError, match="lazy has no meaning"):
            PointCloud.read_file(path, lazy=True)

    def test_a_splat_that_is_opaque_or_not_there(self, splat_cloud, tmp_path):
        """Stored as they are, the ends of the scale would be infinite."""
        ends = splat_cloud.with_attributes(opacity=np.array([0.0, 1.0], np.float32))

        path = ends.to_file(tmp_path / "ends.ply")

        assert np.isfinite(PlyFile(path).vertices()["opacity"]).all()
        assert PointCloud.read_file(path).opacity.tolist() == pytest.approx([0.0, 1.0], abs=2e-6)

    def test_a_ply_is_written_as_what_the_cloud_holds(self, splat_cloud, tmp_path):
        """Splats when it has an attribute of one, and then it needs all four; plain points otherwise."""
        plain = PointCloud(x=np.zeros(2), y=np.zeros(2), z=np.zeros(2))
        partly = PointCloud(x=np.zeros(2), y=np.zeros(2), z=np.zeros(2), opacity=np.ones(2))

        assert b"f_dc_0" in splat_cloud.to_file(tmp_path / "splat.ply").read_bytes()
        assert b"f_dc_0" not in plain.to_file(tmp_path / "plain.ply").read_bytes()
        with pytest.raises(ValueError, match=r"carries no \['scale', 'rotation', 'color'\]"):
            partly.to_file(tmp_path / "partly.ply")


class TestBigEndianPly:
    """The 3DGS `.ply` reader handles big-endian binary, not only little-endian (rare, but supported)."""

    def test_big_endian_ply_decodes_like_little_endian(self, ply_3dgs_file, tmp_path):
        """A big-endian copy of the fixture decodes to the same render-ready arrays as its little-endian twin."""
        _, expected, columns = ply_3dgs_file
        path = tmp_path / "big.ply"
        _write_3dgs_ply(path, columns, byte_order="binary_big_endian")

        cloud = PointCloud.read_file(path)

        np.testing.assert_allclose(cloud.x, expected["x"], rtol=0, atol=1e-6)
        np.testing.assert_allclose(cloud.scale, expected["scale"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(cloud.color, expected["color"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(cloud.rotation, expected["rotation"], rtol=0, atol=1e-6)


class TestModuleLevelWriters:
    """`write`, `write_splat` and `write_3dgs_ply` called with plain arrays, as their signatures document."""

    @pytest.fixture
    def arrays(self) -> dict[str, np.ndarray]:
        """Two splats as separate arrays, with values every container can store."""
        return {
            "x": np.array([1.0, 2.0]),
            "y": np.array([3.0, 4.0]),
            "z": np.array([5.0, 6.0]),
            "scale": np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
            "rotation": np.array([[0.5, 0.5, 0.5, 0.5], [0.25, 0.0, -0.5, 0.75]]),
            "opacity": np.array([0.2, 0.8]),
            "color": np.array([[0.0, 0.4, 1.0], [0.2, 0.6, 0.8]]),
        }

    @pytest.mark.parametrize(
        ("writer", "suffix", "tolerance"),
        [
            (splat.write_splat, ".splat", 1 / 128),
            (splat.write_3dgs_ply, ".ply", 1e-5),
            (splat.write, ".splat", 1 / 128),
            (splat.write, ".ply", 1e-5),
        ],
        ids=["write_splat", "write_3dgs_ply", "write-splat", "write-ply"],
    )
    def test_what_is_written_reads_back(self, arrays, tmp_path, writer, suffix, tolerance):
        """Each writer returns its path, and the file holds the arrays to within the container's precision."""
        path = writer(tmp_path / f"scene{suffix}", **arrays)

        back = splat.read(path)

        assert path == tmp_path / f"scene{suffix}"
        for name, values in arrays.items():
            np.testing.assert_allclose(back[name], values, atol=tolerance, err_msg=name)

    @pytest.mark.parametrize("writer", [splat.write_splat, splat.write_3dgs_ply])
    def test_an_absent_attribute_is_named(self, arrays, tmp_path, writer):
        """An empty array means the cloud has none, which a splat container cannot store."""
        arrays["opacity"] = np.empty(0)

        with pytest.raises(MissingDimensionError, match=r"carries no \['opacity'\]"):
            writer(tmp_path / "scene", **arrays)

    def test_an_empty_splat_cloud_round_trips(self, arrays, tmp_path):
        """Zero splats is a valid file, and the columns keep their widths."""
        cloud = PointCloud(**arrays).clip(bbox=(90.0, 90.0, 99.0, 99.0))

        for suffix in (".splat", ".ply"):
            back = PointCloud.read_file(cloud.to_file(tmp_path / f"none{suffix}"))
            assert back.count == 0
            assert back.rotation.shape == (0, 4)


class TestReadersAndWriters:
    """What the classes add to the functions."""

    @pytest.mark.parametrize("suffix", [".splat", ".ply"])
    def test_a_part_of_the_columns_can_be_read(self, splat_cloud, tmp_path, suffix):
        """The positions always come along."""
        fmt = splat.GAUSSIAN_PLY if suffix == ".ply" else splat.SPLATS
        path = fmt.writer().write(splat_cloud.records, tmp_path / f"two{suffix}")

        records = fmt.reader(path).read(("opacity",))

        assert records.names == ("x", "y", "z", "opacity")
        np.testing.assert_allclose(records.column("opacity"), [0.25, 0.75], atol=1 / 255)

    def test_an_option_is_refused(self, splat_cloud, tmp_path):
        """There is one way to store a splat."""
        writer = splat.SplatWriter()

        with pytest.raises(TypeError, match=r"SplatWriter has no option\(s\) \['scales'\]; it takes none"):
            writer.write(splat_cloud.records, tmp_path / "out.splat", scales=(1, 1, 1))
        assert not (tmp_path / "out.splat").exists()
