---
name: install-pointclouds
description: Check, install or upgrade the Python package pointclouds, and its extras `gis` and `cloud`. Use when the user wants to install or update pointclouds, when `import pointclouds` fails with `No module named 'pointclouds'`, when it is older than this plugin, or when an error names a missing extra, such as `pip install pointclouds[gis]`.
---

# Install or upgrade pointclouds

- **The package is `pointclouds`, with an s.** `pointcloud` is another project on PyPI.
- **Ask before you install, upgrade or create anything**, and name the command. Go on without asking only if the user
  already said that you may install what you need.
- Never install into the system Python or conda's `base`. Never use `sudo`, `--user` or `--break-system-packages`.
- **Do not do the work in another way because pointclouds is missing,** not with another library and not with a script
  of your own. Offer to install it, and stop until the user answers.

## 1. Find the environment

Take the first one that the project has, and use the same one for every later command:

1. **A uv project:** it has `uv.lock`.
   - With a `.venv`: `uv run --no-sync python ...`.
   - With its environment in another folder, which `VIRTUAL_ENV` names: `uv run --active --no-sync python ...`. Add
     `--active` to `uv add` as well.
   - With neither, pointclouds is not installed. Do not look with `uv run`, because that creates a `.venv`, and without
     `--no-sync` it installs the whole project.
2. **A pixi project:** it has `pixi.toml`, or `[tool.pixi]` in `pyproject.toml`. Use `pixi run --as-is python ...`,
   which installs nothing.
3. **`.venv` or `venv`** in the project folder. Call its Python by its path: `.venv/bin/python`, or
   `.venv\Scripts\python.exe` on Windows.
4. **The active environment,** if `VIRTUAL_ENV` or `CONDA_PREFIX` is set. Do not use conda's `base`.

## 2. Check what is there

Run this with the Python of that environment. It changes nothing:

```python
from importlib.util import find_spec

import pointclouds

print(pointclouds.__version__)
print({extra: find_spec(module) is not None for extra, module in {"gis": "pyramids", "cloud": "fsspec"}.items()})
```

| Message | Meaning | What to do |
|---|---|---|
| `No module named 'pointclouds'` | Not installed in this environment | Install it |
| A version older than the one in `${CLAUDE_PLUGIN_ROOT}/.claude-plugin/plugin.json` | The guides of this plugin may not fit | Tell the user, and offer to upgrade |
| `gis` is `False`, or an error with `pip install pointclouds[gis]` | The extra for GeoTIFF and vector files is missing | Install `"pointclouds[gis]"` |
| `cloud` is `False`, or an error with `pip install pointclouds[cloud]` | The extra for files on a server is missing | Install `"pointclouds[cloud]"` |

Install an extra only when the request needs it. Reading, filtering, thinning and gridding to an array need none.

## 3. Check Python

pointclouds needs Python 3.11 or newer: `python --version`. If there is none, or only an older one, offer
[uv](https://docs.astral.sh/uv/getting-started/installation/), which brings its own Python, or link the
[Python downloads](https://www.python.org/downloads/). Let the user install either of them.

## 4. Ask, then install

Take the first row that fits:

| The project has | Command |
|---|---|
| `uv.lock` | `uv add pointclouds` |
| `pixi.toml`, or `[tool.pixi]` in `pyproject.toml` | `pixi add --pypi pointclouds`. If it has no Python yet, `pixi add python` first |
| `.venv`, `venv` or an active environment, with uv on this computer | `uv pip install --python .venv --upgrade pointclouds` |
| The same, without uv | `.venv/bin/python -m pip install --upgrade pointclouds` |
| No environment, or only conda's `base` | `uv venv --python 3.12`, or `python3 -m venv .venv`, and then as for `.venv` |

`.venv` stands for the folder of the environment: write `venv` or the path in `VIRTUAL_ENV` or `CONDA_PREFIX` where it
has another name.

- **Do not install into the `.venv` of a uv project directly.** The next `uv sync` removes it again.
- **With an extra:** write `"pointclouds[gis]"` in place of `pointclouds`.
- **To upgrade in a uv project:** `uv add --upgrade-package pointclouds pointclouds`. With pixi:
  `pixi upgrade pointclouds`.
- It takes about 200 MB on disk, and about 500 MB with the extra `gis`.

## 5. Check again

Repeat step 2. Then tell the user the version, and which environment has it. If this was part of another request, go on
with that request.
