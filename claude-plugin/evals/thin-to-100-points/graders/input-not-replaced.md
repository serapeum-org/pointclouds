---
# No command and no script writes to the name of the input.
type: regex
target: trace
pattern: 'to_file\(\s*\\*["'']sample\.las\\*["'']'
match: not_contains
---
