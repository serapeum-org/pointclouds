---
name: grid-cloud
description: Make a ground model, surface model or density grid from a lidar or photogrammetry point cloud. Use for LAS, LAZ, COPC and EPT files when the user wants a DTM, DSM, DEM, raster or GeoTIFF of a cloud. Not for plots, not for finding or downloading elevation data, and not for elevation models that are already a raster.
---

# Make a grid from a point cloud

Use the Python that has pointclouds. If `import pointclouds` fails, or the version that the first example prints is
older than the one in `${CLAUDE_PLUGIN_ROOT}/.claude-plugin/plugin.json`, use the `install-pointclouds` skill. Use it
as well when a message names `pointclouds[gis]`.

**Ask first** when the user gave no cell size, when the file names no CRS, when a ground model is wanted and the cloud
has no ground points, and before you replace a file that is there.

## 1. Look at the cloud

```python
import numpy as np
import pointclouds as pc

print("pointclouds", pc.__version__)
cloud = pc.PointCloud.read_file("sample.las")
xmin, ymin, xmax, ymax = cloud.bounds
classes, counts = np.unique(cloud.classification, return_counts=True)
print(cloud.crs, "in", cloud.crs.axis_info[0].unit_name if cloud.crs else "an unknown unit")
print(cloud.count, "points,", dict(zip(classes.tolist(), counts.tolist())))
print(f"about {((xmax - xmin) * (ymax - ymin) / cloud.count) ** 0.5:.1f} between the points")
```

- **The cell size is in the unit of the CRS.** In a cloud in degrees, a cell size of 1.0 is about 100 km, and the grid
  is one single cell. Reproject it to a CRS in metres first, with the `clean-cloud` skill.
- **If `cloud.crs` is `None`, ask which one the file is in**, and use `cloud.with_crs(...)`. Without it, the GeoTIFF has
  none either, and nothing warns.
- **Class 2 is ground.** If there is none, `cloud.filter(classification=2)` is empty, and making a grid then fails with
  `an empty cloud with no header has no bounds`. See [No ground points](#no-ground-points).
- **A cell smaller than the distance between the points stays empty most of the time**, and nothing warns. If the user
  gave no cell size, propose that distance or more, and ask.

## 2. Make the grid

| The user wants | Points | `aggregate` |
|---|---|---|
| A ground model (DTM) | `cloud.filter(classification=2)` | `"min"` |
| A surface model (DSM) | all of them | `"max"` |
| The number of points per cell | all of them | `"count"` |

```python
from pathlib import Path

import numpy as np
import pointclouds as pc
from pointclouds.convert import surface_to_dataset

ground = pc.PointCloud.read_file("sample.las").filter(classification=2)
surface = ground.to_grid(cell_size=2.0, aggregate="min")
empty = np.isnan(surface.array).mean()
print(f"{surface.array.shape[0]} rows, {surface.array.shape[1]} columns, {empty:.0%} of the cells have no point")
print(f"heights from {np.nanmin(surface.array):.2f} to {np.nanmax(surface.array):.2f}, in {surface.crs}")

Path("out").mkdir(exist_ok=True)
surface_to_dataset(surface).io.to_file("out/dtm.tif")
```

- Use the cell size that the user gave, also when it leaves holes. Step 3 says what to tell them.
- `to_grid` needs no extra. Only the GeoTIFF needs the extra `gis`.
- Writing does not make the folder, and it replaces a file of that name without a warning.
- With `"count"`, an empty cell holds 0 and not NaN, so count the zeros.
- For a folder of tiles, `pc.Catalog.from_directory("tiles")` has the same `to_grid`, and does not hold every point in
  memory.
- The docstring of `PointCloud.to_grid` has the other values of `aggregate`.

## 3. Check it, and report

Tell the user where the file is, and always these three:

1. **The share of empty cells.** Above about a quarter, say that the cells are smaller than the distance between the
   points, and offer a larger cell size. Offer `aggregate="tin"` as well, which fills the cells between the points
   from their neighbours, and say that such cells are estimates. Do not fill the holes unasked.
2. **The CRS**, and the cell size in its unit.
3. **The lowest and the highest value.**

## No ground points

`classify_ground` finds the ground from the shape of the cloud. It returns one class per point and leaves the cloud as
it is, so put the classes into a new cloud:

```python
import pointclouds as pc

cloud = pc.PointCloud.read_file("sample.las")
found = cloud.with_attributes(classification=cloud.classify_ground(cell_size=2.0))
print(found.filter(classification=2).count, "ground points of", found.count)
```

Its `cell_size` must be at least the distance between the points. With a smaller one it misses most of the ground, and
nothing warns. Tell the user that the ground was computed, and not read from the file.
