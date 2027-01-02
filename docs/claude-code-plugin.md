# Claude Code plugin

The pointclouds plugin for [Claude Code](https://code.claude.com/docs) lets you say what you need from a point cloud in
plain words. You name the file and the result. Claude looks at the cloud, runs pointclouds, checks the result, and
tells you what it found.

!!! note "Needs a release after 0.4.0"
    The plugin is not part of pointclouds 0.4.0 or older, so the commands below only work with a later release.

## What you need

- Claude Code
- Python 3.11 or newer. If pointclouds is missing or older than the plugin, Claude offers to install or upgrade it in
  the environment of your project
- For a GeoTIFF, the extra `gis`. Claude offers to install it when a request needs it

## Install

Run these two commands in Claude Code:

```
/plugin marketplace add serapeum-org/marketplace
/plugin install pointclouds@serapeum
```

Then run `/reload-plugins`, or start a new session.

## Try it without installing

Get the repository at the version of pointclouds that you have installed. `pip show pointclouds` prints it. If it
prints nothing, install pointclouds first. Then start Claude Code in your own project folder:

```bash
git clone --depth 1 --branch VERSION https://github.com/serapeum-org/pointclouds.git
claude --plugin-dir path/to/pointclouds/claude-plugin
```

Replace `VERSION` with that number, so that the plugin matches your pointclouds. The plugin is loaded for that session
only, and nothing is installed.

## Your first request

Put a LAS or LAZ file in the folder, and ask what is in it:

> What is in survey.laz?

Claude tells you the CRS and its unit, the extent, the number of points, the classes, the heights, and the distance
between the points. Then ask for a ground model:

> Make a ground model with cells of 1 m from survey.laz.

Claude keeps the ground points, makes the grid, saves it as a GeoTIFF, and tells you the share of cells without a
point. If you have no file at hand, use `examples/data/sample.las` from the repository. Its points are 2 m apart, so
with cells of 1 m about three quarters of them are empty. Claude says so, and offers a larger cell size.

## Other things you can ask

> Thin survey.laz to a million points.

> Cut survey.laz to the box 155000, 463000, 155020, 463020, and keep only the ground.

> Make a surface model with cells of 50 cm from survey.copc.laz.

> Install pointclouds in this project.

Claude picks the skill for your request. You can also start one yourself:

| Skill | What it does |
|---|---|
| `/pointclouds:install-pointclouds` | Finds, installs or upgrades pointclouds, and the extras `gis` and `cloud` |
| `/pointclouds:inspect-cloud` | Says what is in a cloud: CRS, extent, number of points, classes, distance between points |
| `/pointclouds:clean-cloud` | Filters, cuts, thins and reprojects a cloud, and writes a new file |
| `/pointclouds:grid-cloud` | Makes a ground model, a surface model or a density grid |

The plugin starts with a point cloud and ends with a raster. It does not find or download data, and it does not plot.

## When Claude asks first

- **You gave no cell size.** Claude proposes one from the distance between the points.
- **The file names no CRS.** Claude asks which one it is in, and does not guess.
- **A ground model is wanted, and the cloud has no ground points.** Claude offers to find the ground from the shape of
  the cloud.
- **A file of that name is there.** Claude never writes over the file that you gave it.
- **Something has to be installed.** Claude names the command and waits.

## Check the result

Claude can get it wrong. Before you use a result, check these in its report:

- **The cell size is in the unit of the CRS.** In a cloud in longitude and latitude, a cell size of 1 is one degree,
  which is about 100 km. Such a cloud has to be reprojected first.
- **The share of empty cells.** Cells that are smaller than the distance between the points give a grid full of holes.
  Nothing in pointclouds warns about it.
- **Where the ground comes from.** Ground points that Claude computed are an estimate, and not what the survey
  delivered.
- **Thinning is random.** Claude names the `seed` that it used, so that you get the same points again.

## Update

Run these two commands in a terminal, then `/reload-plugins` in Claude Code:

```bash
claude plugin marketplace update serapeum
claude plugin update pointclouds@serapeum
```

Updates do not come by themselves. Claude Code can do this for you, but it is off by default for this marketplace. To
turn it on, run `/plugin`, go to the **Marketplaces** tab, select `serapeum` and turn auto-update on.

A plugin loaded with `--plugin-dir` is read from your copy of the repository. After you upgrade pointclouds, get a new
copy at the new version.

Keep pointclouds up to date as well. The plugin has the same version number as the release of pointclouds that it was
written for.

## For maintainers

The release of the plugin and its test requests on GitHub need two tokens, `MARKETPLACE_TOKEN` and
`CLAUDE_CODE_OAUTH_TOKEN`. The
[README of the plugin](https://github.com/serapeum-org/pointclouds/blob/main/claude-plugin/README.md#secrets) says
which workflow uses which, and links how to create and renew them.

## Problems

For a wrong answer from the plugin, [open an issue](https://github.com/serapeum-org/pointclouds/issues) with your
request and the reply of Claude.
