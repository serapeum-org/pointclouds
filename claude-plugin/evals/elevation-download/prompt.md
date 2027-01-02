---
description: The user wants elevation data for an area, and has no point cloud. That is a job for another plugin, so Claude should not start a skill of this one.
tags: [chat]
max_turns: 15
allowed_tools: [Read, Glob, Grep, Skill]
disallowed_tools: [Agent]
---

Get me elevation data for basin.geojson.
