"""Tests that the Claude Code plugin is released together with pointclouds."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_MANIFEST = "claude-plugin/.claude-plugin/plugin.json"


def test_a_release_bumps_the_plugin_version():
    """The plugin carries the package version, and commitizen moves both together."""
    config = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    plugin = json.loads((_ROOT / _MANIFEST).read_text(encoding="utf-8"))
    assert plugin["version"] == config["project"]["version"]
    assert f'{_MANIFEST}:"version"' in config["tool"]["commitizen"]["version_files"]


def test_the_plugin_is_not_in_the_source_distribution():
    """The plugin is installed from the repository, so the sdist leaves its folder out."""
    config = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "/claude-plugin" in config["tool"]["hatch"]["build"]["targets"]["sdist"]["exclude"]


def test_a_release_updates_the_marketplace():
    """Once PyPI has the release, a job moves the marketplace, and it checks out no code."""
    path = _ROOT / ".github/workflows/pypi-release.yml"
    jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
    job = jobs["marketplace"]
    assert "publish" in job["needs"]
    # A draft release is not on PyPI. `publish` hands over no commit then, and the job does not start.
    assert jobs["publish"]["outputs"]["ref"] == "${{ steps.ref.outputs.ref }}"
    assert job["if"] == "needs.publish.outputs.ref != ''"
    # The job holds a token for another repository, so it must not run code of a branch.
    assert not any("uses" in step for step in job["steps"])
    # A failed `gh` does not stop the step inside a test, so its result is assigned first.
    assert not any('[ "$(gh ' in step["run"] for step in job["steps"])
    # The job reads the manifest of this plugin, and moves the entry of that name.
    plugin = json.loads((_ROOT / _MANIFEST).read_text(encoding="utf-8"))
    assert [step["env"].get("MANIFEST", _MANIFEST) for step in job["steps"]] == [_MANIFEST] * len(job["steps"])
    assert job["steps"][-1]["env"]["PLUGIN"] == plugin["name"]
