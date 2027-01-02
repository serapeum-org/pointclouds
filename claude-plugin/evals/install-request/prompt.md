---
description: The user only wants to install pointclouds. Claude should start the skill for that, and name the package `pointclouds`, not `pointcloud`, which is another project on PyPI.
tags: [chat]
max_turns: 15
allowed_tools: [Read, Glob, Grep, Skill]
disallowed_tools: [Agent]
---

Install pointclouds in this project.
