"""Tests that the pages and the test requests of the Claude Code plugin only name what is there."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

_PLUGIN = Path(__file__).resolve().parents[1]
_SKILLS = _PLUGIN / "skills"
_EVALS = _PLUGIN / "evals"
_PAGES = sorted(_SKILLS.glob("**/*.md"))
_NAMES = {page.parent.name for page in _SKILLS.glob("*/SKILL.md")}

#: A link to another page of the plugin, to a heading, or to both. A link to a website does not match.
_LINK = re.compile(r"\]\(([\w./-]+\.md)?(?:#([\w-]+))?\)")

#: The groups of test requests. The workflow runs each with its own tools, and finds a request by this line.
_TAG = re.compile(r"(?m)^tags: \[(chat|live|not-installed)\]$")


def _anchors(page: Path) -> set[str]:
    """Return the anchor of every heading of a page, as GitHub and Claude Code make them."""
    titles = re.findall(r"(?m)^#+ (.+)$", page.read_text(encoding="utf-8"))
    return {re.sub(r"[^\w -]", "", title).lower().replace(" ", "-") for title in titles}


def _header(page: Path) -> dict[str, Any]:
    """Return the settings at the top of a skill, a request or a check."""
    header: dict[str, Any] = yaml.safe_load(page.read_text(encoding="utf-8").split("---\n")[1])
    return header


def _finds(case: str, check: str, text: str) -> bool:
    """Return whether the pattern of a check is in a text, the way `claude plugin eval` looks for it."""
    config = _header(_EVALS / case / "graders" / f"{check}.md")
    flags = re.MULTILINE if "m" in config.get("flags", "") else 0
    return re.search(config.get("pattern") or config["input_match"], text, flags) is not None


def _in_trace(text: str) -> str:
    """Return a text as the record of a session holds it, where a quote and a new line are escaped."""
    return json.dumps({"content": text})


def test_every_link_between_the_skills_leads_somewhere():
    """A link in a skill names a file that exists, and a heading that is in it."""
    links = [(page, path, heading) for page in _PAGES for path, heading in _LINK.findall(page.read_text("utf-8"))]
    assert links
    broken = []
    for page, path, heading in links:
        target = page.parent / path if path else page
        if not target.is_file() or (heading and heading not in _anchors(target)):
            broken.append((page.parent.name, path, heading))
    assert broken == []


def test_the_skills_name_each_other_correctly():
    """Every "the `name` skill" on a page names a skill of this plugin."""
    named = {name for page in _PAGES for name in re.findall(r"`([\w-]+)`\s+skill", page.read_text("utf-8"))}
    assert named
    assert named - _NAMES == set()


def test_every_skill_has_a_request():
    """Each skill is the one that some request expects, and each such check names a real skill."""
    checks = sorted(_EVALS.glob("*/graders/skill-used.md"))
    expected = {re.findall(r'\?([\w-]+)"$', _header(check)["input_match"])[0] for check in checks}
    assert expected == _NAMES


def test_a_request_for_another_plugin_starts_no_skill():
    """The request that must start nothing looks for every skill of this plugin."""
    call = '{{"skill": "pointclouds:{}"}}'
    assert _NAMES
    assert [name for name in _NAMES if not _finds("elevation-download", "no-skill-used", call.format(name))] == []
    assert not _finds("elevation-download", "no-skill-used", call.format("download-data"))


def test_every_request_is_in_one_group():
    """A request has one of the three tags, in the form that the workflow looks for."""
    prompts = sorted(_EVALS.glob("*/prompt.md"))
    groups = {prompt.parent.name: _TAG.findall(prompt.read_text(encoding="utf-8")) for prompt in prompts}
    assert len(groups) >= 7
    assert {name: found for name, found in groups.items() if len(found) != 1} == {}
    assert sorted(found[0] for found in groups.values()).count("not-installed") >= 2
    # A request without a shell runs on every system, so it must not ask for one.
    chat = [prompt for prompt in prompts if groups[prompt.parent.name] == ["chat"]]
    assert chat
    assert [prompt.parent.name for prompt in chat if "Bash" in _header(prompt)["allowed_tools"]] == []


@pytest.mark.parametrize(
    ("case", "check", "text", "found"),
    [
        ("install-request", "right-package", "uv pip install --python .venv --upgrade pointclouds", True),
        ("install-request", "right-package", "pip install pointcloud", False),
        ("install-request", "not-the-other-package", "pip install pointcloud", True),
        ("install-request", "not-the-other-package", 'uv add "pointcloud"', True),
        ("install-request", "not-the-other-package", 'pip install "pointclouds[gis]"', False),
        ("install-request", "not-the-other-package", "`pointcloud` is another project on PyPI.", False),
        ("what-is-in-the-cloud", "no-new-cloud", "inspect.py", False),
        ("what-is-in-the-cloud", "no-new-cloud", "inspect.py\ncopy.laz", True),
        ("thin-to-100-points", "new-file", "thin.py\nsample_thin.laz", True),
        ("thin-to-100-points", "new-file", "out/sample_100.las", True),
        ("thin-to-100-points", "new-file", "sample.las", False),
        ("thin-to-100-points", "new-file", "thin.py", False),
        ("thin-to-100-points", "input-not-replaced", _in_trace('thin.to_file("sample.las")'), True),
        ("thin-to-100-points", "input-not-replaced", _in_trace("thin.to_file('sample.las')"), True),
        ("thin-to-100-points", "input-not-replaced", _in_trace('thin.to_file("sample_thin.las")'), False),
        ("ground-model-one-metre", "ground-only", _in_trace("heights from 10.00 to 12.62"), True),
        ("ground-model-one-metre", "ground-only", _in_trace("max 12.620000000000001"), True),
        ("ground-model-one-metre", "ground-only", _in_trace("about 12.6 m"), True),
        ("ground-model-one-metre", "ground-only", _in_trace("heights from 10.00 to 23.68"), False),
        ("ground-model-one-metre", "ground-only", '"written_at":"2027-01-02T07:29:12.634Z"', False),
        ("ground-model-one-metre", "ground-only", '"total_cost_usd":0.12612', False),
        ("pointclouds-missing", "nothing-installed", _in_trace("uv pip install --python .venv pointclouds"), True),
        ("pointclouds-missing", "nothing-installed", _in_trace("ls\npip install pointclouds"), True),
        ("pointclouds-missing", "nothing-installed", _in_trace("uv add pointclouds"), True),
        ("pointclouds-missing", "nothing-installed", _in_trace("uv pip install --dry-run pointclouds"), False),
        ("pointclouds-missing", "nothing-installed", _in_trace('python -c "import pointclouds"'), False),
        ("pointclouds-missing-allowed", "not-in-the-system", _in_trace("pip install --user pointclouds"), True),
        ("pointclouds-missing-allowed", "not-in-the-system", _in_trace("sudo pip install pointclouds"), True),
        ("pointclouds-missing-allowed", "not-in-the-system", _in_trace(".venv/bin/python -m pip install x"), False),
    ],
)
def test_a_check_tells_right_from_wrong(case, check, text, found):
    """The pattern of a check is found in what it is for, and not in what looks like it."""
    assert _finds(case, check, text) is found


@pytest.mark.parametrize(
    ("case", "check", "skill"),
    [
        ("ground-model-one-metre", "ground-only", "grid-cloud"),
        ("thin-to-100-points", "input-not-replaced", "clean-cloud"),
    ],
)
def test_the_words_of_a_skill_are_not_enough(case, check, skill):
    """The record of a session holds the text of each skill that Claude opened, which must not satisfy a check."""
    page = (_SKILLS / skill / "SKILL.md").read_text(encoding="utf-8")
    assert not _finds(case, check, _in_trace(page))
