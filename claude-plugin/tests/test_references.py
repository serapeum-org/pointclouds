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
_WORKFLOWS = _PLUGIN.parent / ".github" / "workflows"
_PAGES = sorted(_SKILLS.glob("**/*.md"))
_NAMES = {page.parent.name for page in _SKILLS.glob("*/SKILL.md")}

#: A link to another page of the plugin, to a heading, or to both. A link to a website does not match.
_LINK = re.compile(r"\]\(([\w./-]+\.md)?(?:#([\w-]+))?\)")

#: The groups of test requests, in the order that the workflow runs them, each with its own tools.
_GROUPS = ("chat", "live", "not-installed")

#: The line by which the workflow finds the requests of a group.
_TAG = re.compile(rf"(?m)^tags: \[({'|'.join(_GROUPS)})\]$")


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


def test_every_skill_looks_for_an_old_pointclouds():
    """A plugin that is newer than the package names calls that are not there, so each skill compares the two first."""
    rule = (
        "If `import pointclouds` fails, or the version that the first example prints is older than the one in "
        "`${CLAUDE_PLUGIN_ROOT}/.claude-plugin/plugin.json`, use the `install-pointclouds` skill."
    )
    pages = {name: (_SKILLS / name / "SKILL.md").read_text("utf-8") for name in _NAMES - {"install-pointclouds"}}
    assert pages
    assert [name for name, text in pages.items() if rule not in " ".join(text.split())] == []
    # The version comes before any call that an older release may not have.
    first = {name: text.split("```python\n")[1].split("```")[0] for name, text in pages.items()}
    looks = {name: re.findall(r"(?m)^(?:cloud = |print\().*$", code)[0] for name, code in first.items()}
    assert set(looks.values()) == {'print("pointclouds", pc.__version__)'}


def test_every_skill_asks_for_a_missing_crs():
    """The documentation page promises that Claude asks for the CRS of a file that names none."""
    rule = re.compile(r"If `cloud\.crs` is `None`[^.]*\bask which one the file is in")
    pages = {name: (_SKILLS / name / "SKILL.md").read_text("utf-8") for name in _NAMES - {"install-pointclouds"}}
    assert pages
    assert [name for name, text in pages.items() if not rule.search(" ".join(text.split()))] == []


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


def test_the_setup_scripts_run_in_bash():
    """Each request with a file names a setup script that is there, and that has no carriage return."""
    cases = sorted(_EVALS.glob("*/case.yaml"))
    assert cases
    for case in cases:
        config = yaml.safe_load(case.read_text(encoding="utf-8"))
        assert config["name"] == case.parent.name
        script = (case.parent / config["context"]["scaffold_script"]).read_bytes()
        assert script.startswith(b"#!/usr/bin/env bash\n")
        assert b"\r" not in script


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
        ("install-request", "not-the-other-package", "uv pip install --python .venv --upgrade pointcloud", True),
        ("install-request", "not-the-other-package", "uv pip install --python .venv --upgrade pointclouds", False),
        (
            "install-request",
            "not-the-other-package",
            "Run `pip install --upgrade pointclouds`. `pointcloud` is another project.",
            False,
        ),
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


def test_the_evals_workflow_runs_the_documented_commands():
    """The workflow has the cost limits and web addresses of the README, and hides the token from pull requests."""
    readme = (_EVALS / "README.md").read_text(encoding="utf-8")
    workflow = (_WORKFLOWS / "claude-plugin-evals.yml").read_text(encoding="utf-8")
    for option in (r"--max-cost-usd (\d+)", r"WebFetch\(domain:(.+?)\)"):
        assert re.findall(option, workflow) == re.findall(option, readme) != []
    limits = [int(limit) for limit in re.findall(r"--max-cost-usd (\d+)", workflow)]
    assert f"add up to {sum(limits)} USD" in readme
    steps = yaml.safe_load(workflow)["jobs"]["evals"]["steps"]
    with_secret = [step for step in steps if "secrets." in str(step)]
    assert [step["if"] for step in with_secret] == ["github.event_name == 'workflow_dispatch'"]


def test_the_evals_workflow_has_the_documented_options():
    """The README lists the options of the workflow with their defaults, and every model."""
    readme = (_EVALS / "README.md").read_text(encoding="utf-8")
    section = readme.split("\n## On GitHub\n")[1].split("\n## ")[0]
    documented = dict(re.findall(r"(?m)^\| `(\w+)` \| `?([^`|]+?)`? \|", section))
    workflow = (_WORKFLOWS / "claude-plugin-evals.yml").read_text(encoding="utf-8")
    # YAML reads the key `on` as `True`.
    options = yaml.safe_load(workflow)[True]["workflow_dispatch"]["inputs"]
    assert {name: str(option.get("default", "main")) for name, option in options.items()} == documented
    assert all(f"`{model}`" in section for model in options["model"]["options"])
    assert '--model "$MODEL"' in workflow
    # `refs/heads/` keeps the run to the branches of this repository, because the code runs with the token.
    assert "ref: ${{ inputs.branch && format('refs/heads/{0}', inputs.branch) }}" in workflow


def test_the_evals_workflow_runs_every_group():
    """The workflow runs the three groups that the requests are tagged with, and the one without pointclouds last."""
    workflow = (_WORKFLOWS / "claude-plugin-evals.yml").read_text(encoding="utf-8")
    assert re.findall(r"for TAG in (.+?); do", workflow) == [" ".join(_GROUPS)]
    # Closing the environment for the last group would break the others.
    assert _GROUPS[-1] == "not-installed"


def test_every_secret_is_documented():
    """The README of the plugin has a row for each secret of the evals and of the marketplace job."""
    evals = (_WORKFLOWS / "claude-plugin-evals.yml").read_text(encoding="utf-8")
    release = (_WORKFLOWS / "pypi-release.yml").read_text(encoding="utf-8")
    used = re.findall(r"secrets\.(\w+)", evals + release.split("\n  marketplace:\n")[1])
    section = (_PLUGIN / "README.md").read_text(encoding="utf-8").split("\n## Secrets\n")[-1].split("\n## ")[0]
    assert set(used) == set(re.findall(r"(?m)^\| `(\w+)` \|", section)) != set()


def test_the_evals_can_read_the_environment():
    """The sandbox of a request hides the folder that the evals start in, so the environment is next to it."""
    workflow = (_WORKFLOWS / "claude-plugin-evals.yml").read_text(encoding="utf-8")
    job = yaml.safe_load(workflow)["jobs"]["evals"]
    start = re.findall(r'(?m)^\s*cd "\$FOLDER/(\w+)"$', workflow)
    assert start == ["repo"]
    hidden = f"{job['env']['FOLDER']}/{start[0]}"
    assert not job["env"]["ENVIRONMENT"].startswith(f"{hidden}/")
    # The setup, which runs on a pull request, hides that folder as well.
    assert f'--tmpfs "$FOLDER/{start[0]}"' in workflow
    readme = (_EVALS / "README.md").read_text(encoding="utf-8")
    assert f"{hidden}/.pixi" not in readme
    assert "$PWD/.pixi" not in readme
