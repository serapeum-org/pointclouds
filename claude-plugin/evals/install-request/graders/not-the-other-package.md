---
# No command installs `pointcloud` without the s. Naming it as the wrong one is fine.
type: regex
pattern: '(?:install|add)\s+(?:-\S+\s+)*["''`]?pointcloud\b'
match: not_contains
---
