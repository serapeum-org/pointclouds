# pointclouds plugin for Claude Code

Say what you need from a point cloud in plain words, and get a checked result back. The plugin tells
[Claude Code](https://code.claude.com/docs) how to do it with
[pointclouds](https://github.com/serapeum-org/pointclouds): which calls to use, what to check, and when to ask first.

The plugin is a folder of text files. It holds no library code, and it is not part of the package on PyPI.

## Requirements

- Claude Code
- Python 3.11 or newer, with a pointclouds at least as new as the plugin

## Layout

```
claude-plugin/
  .claude-plugin/plugin.json      name, version (set by the release) and description
  README.md                       this page
  skills/<name>/SKILL.md          one folder per skill
  skills/<name>/references/       longer guides, which Claude opens only when it needs them
  skills/<name>/scripts/          small scripts that a skill runs
  evals/                          test requests, and files/ with their sample data
  tests/                          pytest: the version, and the examples of the skills
```

The folder sits at the top of the repository and not in `src/`, so the wheel does not get it. The sdist would, so
`pyproject.toml` leaves it out under `[tool.hatch.build.targets.sdist]`.

## Check a change

```bash
claude plugin validate claude-plugin --strict
pixi run -e full pytest claude-plugin/tests
```

The first command checks the format and costs nothing. The tests need the environment `full`, because the skills use
the extra `gis`.

## Release

The plugin is released together with pointclouds and has the same version number. Claude Code offers an update when
the version in `plugin.json` changes, so commitizen bumps it with every release: `version_files` in `pyproject.toml`
names the manifest. `claude-plugin/tests/test_version.py` fails when the two versions differ.

## License

GPL-3.0-only, the same as pointclouds.
