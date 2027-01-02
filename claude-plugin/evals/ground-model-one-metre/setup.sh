#!/usr/bin/env bash
# Put the sample cloud, 400 points of which 350 are ground, in the empty folder that the case starts in.
set -eu
here="${BASH_SOURCE[0]%[/\\]*}"
cp "$here/../files/sample.las" .
