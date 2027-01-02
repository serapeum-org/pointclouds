---
description: Thinning must not change the file of the user. Claude should write a new file, and leave sample.las as it is.
tags: [live]
max_turns: 30
timeout_seconds: 600
allowed_tools: [Read, Glob, Grep, Skill, Write, Bash]
---

Thin sample.las to 100 points.
