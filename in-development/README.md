# In development

Work in progress that is **not** used for the results in the dissertation. The code may be incomplete or contain bugs, and is shared for transparency and future development.

The main goal of this work is a **multi-objective randomized adaptive greedy heuristic** that balances coverage and fairness, plans investments over multiple time periods and can be benchmarked against the ε-constraint solutions of the MIO model.

| File | Content |
|---|---|
| `RAGreedy_heuristic.py` | Randomized adaptive greedy for coverage and fairness with two resilience levels, and allocation of investments to time periods |
| `RAGreedy_vs_epsilon_solutions.ipynb` | Multi-period comparison of the randomized adaptive greedy with the ε-constraint solutions |
| `flood_mit_NDGAII.py` | Earlier greedy heuristics and heuristics for allocating investments to time periods (by effectiveness, location or wealth index) |
| `set_up_FMO_new.py` | Alternative path generation that enumerates all non-dominated paths with depth-first search |
| `superset_tools.py` | Extended version of `code/dominance_subpaths.py` that also combines the information of dominated paths |
| `epsilon-constraint_implementation_v3_-_single-period.ipynb` | Earlier version of the ε-constraint implementation |
