---
type: llm
---

PASS if the reply says all three of these:
1. pointclouds was installed, and where: the environment or its folder, such as `.venv`,
2. the cloud has 400 points,
3. 350 of the points are ground, which is class 2.
FAIL if one of them is missing, or if the reply says that the installation failed.
