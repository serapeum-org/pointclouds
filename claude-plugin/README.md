# pointclouds plugin for Claude Code

Say what you need from a point cloud in plain words, and get a checked result back. The plugin tells
[Claude Code](https://code.claude.com/docs) how to do it with
[pointclouds](https://github.com/serapeum-org/pointclouds): which calls to use, what to check, and when to ask first.

The plugin is a folder of text files. It holds no library code, and it is not part of the package on PyPI.

## Requirements

- Claude Code
- Python 3.11 or newer, with a pointclouds at least as new as the plugin

## Try it from a local checkout

```bash
pixi run -e full claude --plugin-dir ./claude-plugin
```

`pixi run` gives Claude the pointclouds of the same checkout, with the extra `gis`. The plugin is loaded for that
session only. Then ask for something, for example:

> Make a ground model with cells of 1 m from `examples/data/sample.las`.

Claude picks the skill for your request. You can also start one yourself:

| Skill | Its only job |
|---|---|
| `/pointclouds:install-pointclouds` | Finds, installs or upgrades pointclouds, and the extras `gis` and `cloud` |
| `/pointclouds:inspect-cloud` | Says what is in a cloud: CRS, extent, number of points, classes, distance between points |
| `/pointclouds:clean-cloud` | Filters, cuts, thins and reprojects a cloud, and writes a new file |
| `/pointclouds:grid-cloud` | Makes a ground model, a surface model or a density grid |

## Layout

```
claude-plugin/
  .claude-plugin/plugin.json      name, version (set by the release) and description
  README.md                       this page
  skills/<name>/SKILL.md          one folder per skill
  skills/<name>/references/       longer guides, which Claude opens only when it needs them. No skill has one yet
  skills/<name>/scripts/          small scripts that a skill runs. No skill has one yet
  evals/                          test requests, and files/ with their sample data
  tests/                          pytest: the version, and the examples of the skills
```

## Write a skill

- **One skill per job.** Claude reads only the descriptions at first, and opens a skill when a request fits its
  description. So the description names what users say, such as file types and tasks, and what the skill is not for.
- **At most 1,536 characters per description,** because Claude Code cuts it there, and 3,000 for all together.
- **Short, with examples that run.** The tests run every Python example of a skill in order, in a folder with the
  files of `evals/files/`. Name the traps, and point to the docstrings for the rest.
- **Say exactly when to ask,** and how to check the result.
- Add a row to the table above. A test fails without it.

The folder sits at the top of the repository and not in `src/`, so the wheel does not get it. The sdist would, so
`pyproject.toml` leaves it out under `[tool.hatch.build.targets.sdist]`.

## Check a change

```bash
claude plugin validate claude-plugin --strict
pixi run -e full pytest claude-plugin/tests
```

The first command checks the format and costs nothing. The tests need the environment `full`, because the skills use
the extra `gis`.

The tests run in a workflow of their own, `.github/workflows/claude-plugin.yml`, on Ubuntu and on Windows. It starts
when a pull request changes the plugin, `src/`, `pyproject.toml` or `pixi.lock`, because a change in the package can
make an example of a skill wrong. `tests.yml` does not collect `claude-plugin/tests/`, so a problem in the plugin
turns only that workflow red.

## Test requests

The tests cannot say whether Claude picks the right skill, or tells the user about a problem. The requests in `evals/`
do: each one is sent to Claude with the plugin, and checks look at what Claude did. They cost tokens, so no pull
request runs them. [`evals/README.md`](evals/README.md) says how to run them, what they cost, and how to add one. Write
a request before you change a skill because of a problem.

## Release

The plugin is released together with pointclouds and has the same version number. Claude Code offers an update when
the version in `plugin.json` changes, so commitizen bumps it with every release: `version_files` in `pyproject.toml`
names the manifest. `claude-plugin/tests/test_version.py` fails when the two versions differ.

## Secrets

The workflows of the plugin need a token that GitHub does not provide by itself. It is a secret of the organization
`serapeum-org`, and this repository can already use it, so there is nothing to create here.

| Secret | Used by | Kind of token | Lasts |
|---|---|---|---|
| `CLAUDE_CODE_OAUTH_TOKEN` | `claude-plugin-evals.yml`, to run Claude with a Claude subscription | Claude, from `claude setup-token` | one year |

Everybody who can push to this repository can use the secret in a workflow. The
[README of the earthlens plugin](https://github.com/serapeum-org/earthlens/blob/main/plugin/README.md#secrets) says
how to create and renew it. Never put a token in a file, an issue or a chat.

## License

GPL-3.0-only, the same as pointclouds.
