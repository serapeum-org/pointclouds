"""The exception hierarchy: one base class to catch, and no change for code written against the built-ins.

Each test raises the error through the public API rather than constructing it, because the contract is about the
raise sites: the same call must be catchable as `PointCloudError`, as its own class, and as the built-in type the
package raised before the hierarchy existed.
"""

from __future__ import annotations

import builtins

import numpy as np
import pytest

from pointclouds import PointCloud, PointCloudError
from pointclouds.errors import (
    MissingDimensionError,
    MissingExtraError,
    UnknownDimensionError,
    UnsupportedFormatError,
)
from pointclouds.io import copc, ept, las, splat
from pointclouds.schema import STANDARD


@pytest.fixture
def bare_cloud() -> PointCloud:
    """Two points and no attributes."""
    return PointCloud(x=np.zeros(2), y=np.zeros(2), z=np.zeros(2))


def _block(monkeypatch, prefix: str) -> None:
    """Make importing any module starting with `prefix` fail, as it does when an extra is not installed."""
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name.startswith(prefix):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)


class TestHierarchy:
    """Every class derives from the base and from the built-in it replaces."""

    @pytest.mark.parametrize(
        ("error", "builtin"),
        [
            (UnknownDimensionError, KeyError),
            (MissingDimensionError, ValueError),
            (UnsupportedFormatError, ValueError),
            (MissingExtraError, ModuleNotFoundError),
        ],
    )
    def test_each_class_is_both_a_package_error_and_its_builtin(self, error, builtin):
        """`except PointCloudError` and the legacy `except <builtin>` both catch it."""
        assert issubclass(error, PointCloudError)
        assert issubclass(error, builtin)

    def test_the_base_class_is_exported_from_the_package(self):
        """`pointclouds.PointCloudError` is the same class as `pointclouds.errors.PointCloudError`."""
        import pointclouds
        from pointclouds import errors

        assert pointclouds.PointCloudError is errors.PointCloudError


class TestUnknownDimension:
    """A name the package does not know."""

    def test_to_array_raises_it(self, bare_cloud):
        """A misspelt dimension in `to_array` is an `UnknownDimensionError`, still a `KeyError`."""
        with pytest.raises(UnknownDimensionError, match="unknown dimension"):
            bare_cloud.to_array(("X", "elevation"))

    def test_resolve_raises_it(self):
        """The record contract refuses a non-standard name the same way."""
        with pytest.raises(UnknownDimensionError, match="unknown standard dimension"):
            STANDARD.resolve(("x", "elevation"))

    def test_a_reader_surfaces_it(self, sample_laz):
        """The error reaches the caller of a reader unchanged."""
        with pytest.raises(UnknownDimensionError):
            las.read_points(sample_laz, dimensions=("elevation",))


class TestMissingDimension:
    """A known attribute this cloud does not carry."""

    def test_filter_raises_it(self, bare_cloud):
        """Filtering on an absent attribute."""
        with pytest.raises(MissingDimensionError, match="carries no classification"):
            bare_cloud.filter(classification=2)

    def test_to_array_raises_it(self, bare_cloud):
        """Stacking a standard dimension the cloud has none of."""
        with pytest.raises(MissingDimensionError, match="carries none of them"):
            bare_cloud.to_array(("X", "intensity"))

    def test_merge_raises_it(self, bare_cloud):
        """Merging a cloud that has an attribute with one that does not."""
        attributed = PointCloud(x=np.zeros(1), y=np.zeros(1), z=np.zeros(1), intensity=np.ones(1))

        with pytest.raises(MissingDimensionError, match="present on some clouds but not others"):
            PointCloud.merge([bare_cloud, attributed])

    def test_writing_a_splat_without_its_attributes_raises_it(self, bare_cloud, tmp_path):
        """A splat container needs the four splat attributes."""
        with pytest.raises(MissingDimensionError, match="carries no"):
            bare_cloud.to_file(tmp_path / "scene.splat")


class TestUnsupportedFormat:
    """A source that is not a format the package handles."""

    def test_read_file_raises_it_for_an_unknown_suffix(self):
        """No reader claims `.e57`."""
        with pytest.raises(UnsupportedFormatError, match="reads 'survey.e57'; .*'.laz', '.pcd', '.ply', '.splat'"):
            PointCloud.read_file("survey.e57")

    def test_to_file_raises_it_for_an_unknown_suffix(self, bare_cloud, tmp_path):
        """No writer claims `.e57`."""
        with pytest.raises(UnsupportedFormatError, match="write 'survey.e57'; .*'.laz', '.pcd', '.ply', '.splat'"):
            bare_cloud.to_file(tmp_path / "survey.e57")

    def test_a_plain_laz_is_not_a_copc(self, sample_laz):
        """A file with no octree cannot be windowed."""
        with pytest.raises(UnsupportedFormatError, match="carries no COPC octree"):
            copc.read_header(sample_laz)

    def test_an_uncompressed_las_is_never_a_copc(self, sample_las):
        """COPC is LAZ by definition, so the suffix alone rules `.las` out."""
        with pytest.raises(UnsupportedFormatError, match="not a COPC file"):
            copc.read_header(sample_las)

    def test_a_truncated_splat_file_is_refused(self, tmp_path):
        """A `.splat` whose size is not a whole number of 32-byte records is not a splat file."""
        path = tmp_path / "broken.splat"
        path.write_bytes(b"\x00" * 33)

        with pytest.raises(UnsupportedFormatError, match="not a valid .splat file"):
            splat.read_splat(path)

    def test_a_file_without_the_ply_magic_is_refused(self, tmp_path):
        """A `.ply` that does not start with `ply` is not a PLY file."""
        path = tmp_path / "broken.ply"
        path.write_bytes(b"not a ply at all")

        with pytest.raises(UnsupportedFormatError, match="not a PLY file"):
            splat.read_3dgs_ply(path)


class TestMissingExtra:
    """An optional dependency that is not installed."""

    def test_the_gis_guard_raises_it(self, monkeypatch):
        """With pyramids unimportable, the `[gis]` guard names the extra and is still a `ModuleNotFoundError`."""
        from pointclouds import convert

        _block(monkeypatch, "pyramids")

        with pytest.raises(MissingExtraError, match=r"pointclouds\[gis\]") as excinfo:
            convert.require_pyramids()

        assert isinstance(excinfo.value, ModuleNotFoundError)

    def test_the_cloud_guard_raises_it(self, monkeypatch):
        """With fsspec unimportable, opening a remote EPT names the `[cloud]` extra."""
        _block(monkeypatch, "fsspec")

        with pytest.raises(MissingExtraError, match=r"pointclouds\[cloud\]"):
            ept.read_header("https://example.com/data/ept.json")
