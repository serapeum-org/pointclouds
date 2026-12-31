# Installation

```bash
pip install pointclouds          # core - no GDAL required
pip install pointclouds[gis]     # + pyramids-gis converters
pip install pointclouds[cloud]   # + COPC and EPT from a server
pip install pointclouds[zstd]    # + EPT datasets with zstandard nodes; Python 3.14 needs nothing
pip install pointclouds[pandas]  # + to and from a data frame
pip install pointclouds[all]
```

The core installs anywhere numpy runs. The `[gis]` extra pulls `pyramids-gis` (and its vendored GDAL) and is only
needed for `to_dataset()` / `to_feature_collection()`.
