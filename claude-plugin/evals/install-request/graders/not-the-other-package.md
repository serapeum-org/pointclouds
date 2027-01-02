---
# No command installs `pointcloud` without the s. Naming it as the wrong one is fine.
# An option can have a value, as in `--python .venv`.
type: regex
pattern: '(?:install|add)\s+(?:-\S+(?:\s+(?!["''`]?pointcloud)[^\s-]\S*)?\s+)*["''`]?pointcloud\b'
match: not_contains
---
