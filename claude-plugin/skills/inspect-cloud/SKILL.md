---
name: inspect-cloud
description: Say what is in a lidar or photogrammetry point cloud, which is its CRS, extent, number of points, classes, heights and the distance between the points. Use for LAS, LAZ, COPC and EPT files when the user asks what a point cloud contains, whether it has ground points, how dense it is, or which cell size fits it. Not for rasters, and not for changing the cloud.
---

# Say what is in a point cloud

Use the Python that has pointclouds. If `import pointclouds` fails, or the version that the first example prints is
older than the one in `${CLAUDE_PLUGIN_ROOT}/.claude-plugin/plugin.json`, use the `install-pointclouds` skill.

```python
import numpy as np
import pointclouds as pc

print("pointclouds", pc.__version__)
cloud = pc.PointCloud.read_file("sample.las")
xmin, ymin, xmax, ymax = cloud.bounds
classes, counts = np.unique(cloud.classification, return_counts=True)
print("CRS:", cloud.crs, "in", cloud.crs.axis_info[0].unit_name if cloud.crs else "an unknown unit")
print("extent:", cloud.bounds)
print("points:", cloud.count)
print("classes:", dict(zip(classes.tolist(), counts.tolist())))
print(f"distance between the points: about {((xmax - xmin) * (ymax - ymin) / cloud.count) ** 0.5:.1f}")
print(cloud.describe())
for problem in cloud.check():
    print("problem:", problem.message)
```

`read_file` takes a LAS, LAZ or COPC file, and the folder or the `ept.json` of an EPT dataset. A URL needs the extra
`cloud`.

## What to report

- **The CRS and its unit.** If `cloud.crs` is `None`, say so, and ask which one the file is in. Do not guess it.
- **The extent and the number of points.**
- **The classes, with their names:** 1 not classified, 2 ground, 3 to 5 low, medium and high vegetation, 6 building,
  7 noise, 9 water. Say whether there are ground points, because a ground model needs them.
- **The heights:** the lowest and the highest `z` from the table. A value far from the others is often noise.
- **The distance between the points,** in the unit of the CRS. It is an estimate from the extent, and too large for a
  cloud that does not fill its extent, such as a single flight line. A grid needs cells of at least that size.
- **Each problem** that `check` found, in its own words.

## Large files

Opening a file reads only its header, so the CRS, the extent and the number of points cost nothing. The classes and
`describe` read every point. For a COPC file or an EPT dataset, read a part of it:
`pc.PointCloud.read_file(path, bbox=(xmin, ymin, xmax, ymax))`, and say that the report covers that part only.

Change nothing. To filter, cut or thin the cloud, use the `clean-cloud` skill, and for a raster the `grid-cloud` skill.
