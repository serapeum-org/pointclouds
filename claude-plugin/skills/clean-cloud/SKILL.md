---
name: clean-cloud
description: Filter, cut, thin or reproject a lidar point cloud, and save the result as a new file. Use for LAS, LAZ, COPC and EPT files when the user wants to keep some classes, returns or heights, clip to a box, polygon or circle, decimate or thin to fewer points, change the CRS, or convert between LAS, LAZ and COPC. Not for making a raster.
---

# Filter, cut, thin or reproject a point cloud

Use the Python that has pointclouds. If `import pointclouds` fails, or the version that the first example prints is
older than the one in `${CLAUDE_PLUGIN_ROOT}/.claude-plugin/plugin.json`, use the `install-pointclouds` skill.

- Every step returns a new cloud. The file does not change until you write one.
- **Save under a new name, and never over the input.** Writing replaces a file of that name without a warning, so ask
  before you replace one.
- **If `cloud.crs` is `None`, ask which one the file is in** before you reproject or cut it, and use
  `cloud.with_crs(...)`. Do not guess it: a wrong one moves the points, and nothing warns.

```python
import pointclouds as pc

print("pointclouds", pc.__version__)
cloud = pc.PointCloud.read_file("sample.las")
ground = cloud.filter(classification=2)
part = ground.clip(bbox=(155000, 463000, 155020, 463020))
thin = part.decimate(target=50, seed=0)
print(cloud.count, ground.count, part.count, thin.count)

out = thin.to_file("sample_ground_thin.laz")
print(out, "has", pc.PointCloud.read_file(out).count, "points in", pc.PointCloud.read_file(out).crs)
```

## The steps

| Step | Call | Mind |
|---|---|---|
| Keep classes, returns or heights | `cloud.filter(classification=[2, 9], return_number=1, z=(0, 50))` | On whole numbers, `(2, 5)` means the values 2 and 5. Write `range(2, 6)` for 2 to 5 |
| Cut to a box, polygon or circle | `cloud.clip(bbox=(xmin, ymin, xmax, ymax))`, `polygon=` an array of x, y corners, or `circle=(x, y, radius)` | Give it in the CRS of the cloud. A result of 0 points mostly means another CRS |
| Thin | `cloud.decimate(target=1000, seed=0)`, or `fraction=0.1` | It is random. Without `seed`, each run keeps other points |
| Thin evenly | `cloud.decimate(method="voxel", voxel_size=1.0)` | One point per cube of that size, in the unit of the CRS |
| Reproject | `cloud.to_crs(32631)` | Only x and y change, and the heights stay. The unit can change, to degrees for 4326 |
| Write | `cloud.to_file("new.laz")` | The ending picks the format: `.las`, `.laz` or `.copc.laz`. The folder must be there |

The docstrings have the rest, for example of `PointCloud.decimate`.

For a folder of tiles, `pc.Catalog.from_directory("tiles")` writes one file from all of them with its own `to_file`,
and does not hold every point in memory. Its docstring says how to give it the steps.

## Check it, and report

Read the new file again, as the example does. Tell the user:

- where the new file is, and that the input did not change,
- the number of points before and after each step,
- the CRS of the new file,
- the `seed`, if the cloud was thinned at random.

If a step leaves 0 points, do not write a file. Say which step it was.
