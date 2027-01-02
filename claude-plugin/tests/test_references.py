"""Tests that the pages of the Claude Code plugin only name skills and headings that are there."""

from __future__ import annotations

import re
from pathlib import Path

_PLUGIN = Path(__file__).resolve().parents[1]
_SKILLS = _PLUGIN / "skills"
_PAGES = sorted(_SKILLS.glob("**/*.md"))

#: A link to another page of the plugin, to a heading, or to both. A link to a website does not match.
_LINK = re.compile(r"\]\(([\w./-]+\.md)?(?:#([\w-]+))?\)")


def _anchors(page: Path) -> set[str]:
    """Return the anchor of every heading of a page, as GitHub and Claude Code make them."""
    titles = re.findall(r"(?m)^#+ (.+)$", page.read_text(encoding="utf-8"))
    return {re.sub(r"[^\w -]", "", title).lower().replace(" ", "-") for title in titles}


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
    names = {page.parent.name for page in _SKILLS.glob("*/SKILL.md")}
    named = {name for page in _PAGES for name in re.findall(r"`([\w-]+)`\s+skill", page.read_text("utf-8"))}
    assert named
    assert named - names == set()
