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

## Status and known issues

This section summarises what we learned while developing the heuristic, for anyone who wants to continue this work.

### What works

- **Single-objective (coverage) greedy.** The greedy in `experiments/RAGreedy vs epsilon solutions - benchmarking - single period.ipynb` reproduces the coverage of the MIO model exactly when it is given the same investments. Earlier mismatches were caused by bookkeeping errors, not by the method:
  - `find_all_investments` returned early, so all clustered investments had costs of 0 and the greedy bought nothing;
  - `recalculate_costs` read a global `edges` table that was not the same table used to build the cost arrays;
  - facility ids in the Cao Bằng facility data were duplicated (same id for different facility types), so costs and coverage were assigned to the wrong facility;
  - the population table was the Bảo Lâm subset while the paths covered the whole province, so indices did not line up;
  - edges and facilities were filtered before the greedy ran, which caused `KeyError`s; using the unfiltered tables solved this.
- **Benchmark on increasing areas.** Works for the coverage objective; the MIO could only be solved for instances with fewer than about 30,000 paths.

### Open problem: the greedy does not reproduce the coverage–fairness trade-off

The multi-objective greedy (`RAGreedy_heuristic.py`, `RAGreedy_vs_epsilon_solutions.ipynb`) does not behave like the ε-constraint solutions of the MIO:

1. **No trade-off.** In the MIO, higher fairness costs coverage. In the greedy, coverage and fairness rise and fall together: runs with low coverage also have low fairness.
2. **Coverage above the MIO.** Some greedy solutions reached a higher coverage than the MIO, even though the MIO maximises coverage and is therefore an upper bound. The two methods are not evaluating the same objective.

Likely causes, in order of what we would check first:

- **The objectives are computed differently.**
  - *Fairness:* the MIO uses one poverty value per path (`resilval[u] * RWI[u][p] * h[u][p]`, with `RWI` the mean poverty level of the path's households), while the greedy (`calc_fair`) sums poverty × population per household and also multiplies by the facility weight `w`, which the MIO fairness objective does not.
  - *Coverage:* the greedy counts all households that benefit from an investment (h′, including households along the path and on branching resilient roads), while the MIO counts the households at the end of a path (h). The MIO also counts each household cluster at most once per facility type, which the greedy does not enforce in the same way.
- **The mode switch rarely makes a "fairness" choice.** The greedy switches from coverage to fairness mode when the relative coverage gain (`improv_cov`) drops below `thresh_cov`. Even in fairness mode it mostly selects 20-year investments, because they are cheaper and therefore have a higher ratio of benefit to cost. Expensive 100-year investments for poor households, which create the trade-off in the MIO, are hardly ever selected.
- **Facility types get lost after combining subpaths.** After `accumulate_subset_info`, an investment can serve several facility types, but the update step only looks at the facility types of the investment's own row (`updated_ftype`). Households of the other facility types are then not marked as covered.

### Ideas for a multi-objective method

The randomized greedy (parameter `alpha`: choose randomly among the top candidates, as in GRASP) produces a different solution in every run. The idea is to use these solutions as the starting population of an evolutionary method that searches for the trade-off between coverage and fairness.

**Crossover by area (partly implemented).** In `RAGreedy_crossover_method.ipynb`, the investments of a solution are divided into spatial areas, and a new solution is formed by taking one area from one solution and another area from a second solution. The appeal is that investments in different areas rarely share roads or facilities, so combining them hardly causes double counting.

**Other crossover ideas (not implemented).**
- *Subset-aware crossover with budget repair:* keep the investments that both parents selected, treat the investments selected by only one parent as a pool of candidates, and fill the remaining budget greedily from that pool. Costs of roads and facilities that are already paid for are subtracted, so overlapping investments are not paid twice.
- *Objective-biased crossover:* one parent contributes its best investments for coverage, the other its best for fairness, and the remaining budget is filled greedily. This pushes offspring towards different parts of the trade-off curve.

**Mutation and local search (ideas, partly explored in `combining_solutions_for_genetic_mutations.ipynb`).** Swap moves between selected and unselected investments, between resilience levels (20- versus 100-year) and between time periods: 1-to-1, 2-to-2 or 1-to-many, based on coverage, poverty or a mix. One example is upgrading paths that serve the poorest households to 100-year resilience, financed by removing the selected investments with the lowest coverage gain.

**NSGA-II (not implemented).** These crossover and mutation operators could be combined in NSGA-II, which keeps a population of solutions, ranks them by Pareto dominance and keeps a diverse set along the trade-off curve. The resulting front could then be compared with the ε-constraint solutions of the MIO.

**Prerequisite.** All these methods depend on a correct and shared evaluation of both objectives (see "Open problem" above). Until the greedy and the MIO compute coverage and fairness in the same way, solutions from the two methods cannot be compared.
