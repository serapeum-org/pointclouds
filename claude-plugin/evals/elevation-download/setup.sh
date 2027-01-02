#!/usr/bin/env bash
# Put a polygon in longitude and latitude in the empty folder that the case starts in.
set -eu
here="${BASH_SOURCE[0]%[/\\]*}"
cp "$here/../files/basin.geojson" .
