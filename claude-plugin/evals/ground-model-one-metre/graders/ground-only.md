---
# The highest ground point is at 12.62. With the vegetation in the grid, the highest value is 23.68.
# The skill tells Claude to print the highest value, and does not hold this number itself. A call such as
# `filter(classification=2)` proves nothing: the trace holds the text of the skill, which has that call.
type: regex
target: trace
pattern: '(?<![\d:.])12\.6(?:[12]\d*)?(?!\d)'
---
