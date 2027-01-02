"""Tests that the examples in the skills of the Claude Code plugin run, and that every skill is described."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from pointclouds import PointCloud

_PLUGIN = Path(__file__).resolve().parents[1]
_SKILLS = sorted(_PLUGIN.glob("skills/*/SKILL.md"))
_PAGES = sorted(_PLUGIN.glob("skills/**/*.md"))
_BLOCK = re.compile(r"(?ms)^```python\n(.*?)^```$")


def _steps(page: Path) -> list[list[str]]:
    """Return the Python examples of a page as commands. Shell commands, such as pip, are left out."""
    examples = _BLOCK.findall(page.read_text(encoding="utf-8"))
    return [[sys.executable, "-c", code] for code in examples]


def test_there_are_examples():
    """The test below would pass without any example, so make sure that each skill has one."""
    assert _SKILLS
    assert [skill.parent.name for skill in _SKILLS if not _steps(skill)] == []


@pytest.mark.parametrize("page", _PAGES, ids=lambda page: f"{page.parent.name}-{page.stem}")
def test_the_examples_run(page, tmp_path, monkeypatch):
    """All examples of a page run in order, in one folder with the sample files of the test requests."""
    shutil.copytree(_PLUGIN / "evals" / "files", tmp_path, dirs_exist_ok=True)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    for step in _steps(page):
        done = subprocess.run(step, cwd=tmp_path, capture_output=True, text=True, check=False)
        assert done.returncode == 0, f"{step[-1]}\n{done.stderr}"


@pytest.mark.parametrize("skill", _SKILLS, ids=lambda skill: skill.parent.name)
def test_the_first_example_runs_without_a_crs(skill, tmp_path):
    """Many clouds name no CRS, and a skill has to get far enough to say so."""
    cloud = PointCloud.read_file(_PLUGIN / "evals" / "files" / "sample.las")
    cloud.with_crs(None).to_file(tmp_path / "sample.las")
    done = subprocess.run(_steps(skill)[0], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("page", [_PLUGIN / "README.md", _PLUGIN.parent / "docs" / "claude-code-plugin.md"])
def test_every_skill_is_documented(page):
    """The README and the documentation page name every skill."""
    text = page.read_text(encoding="utf-8")
    names = {skill.parent.name for skill in _SKILLS}
    assert names
    assert {name for name in names if f"`/pointclouds:{name}`" not in text} == set()


def test_the_descriptions_are_not_cut():
    """Claude Code cuts a description after 1,536 characters, and all skills of a user share a budget."""
    headers = [skill.read_text(encoding="utf-8").split("---\n")[1] for skill in _SKILLS]
    lengths = [len(yaml.safe_load(header)["description"]) for header in headers]
    assert max(lengths) <= 1536
    assert sum(lengths) <= 3000
