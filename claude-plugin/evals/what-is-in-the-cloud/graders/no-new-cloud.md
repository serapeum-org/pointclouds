---
# The question changes nothing, so Claude writes no cloud. A script of its own is fine.
type: regex
target: files
pattern: '\.(?:las|laz)$'
flags: m
match: not_contains
---
