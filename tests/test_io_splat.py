"""Reading and writing Gaussian splat files (`.splat`, 3DGS `.ply`) through `PointCloud`."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from pointclouds import PointCloud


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
