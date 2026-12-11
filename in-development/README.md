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

### Suggested next steps

1. **Use one evaluation function for both methods.** Write a single function that computes coverage and fairness for a given set of upgraded roads and facilities, and use it for both the MIO solutions and the greedy solutions. Evaluate the MIO's investments with this function first: if the values differ from the MIO's objective values, the definitions differ.
2. **Align the definitions** of h versus h′, the per-path versus per-household poverty weighting, and the facility weight `w`, so that both methods solve the same problem.
3. **Replace the mode switch** by one ratio that combines both objectives, e.g. (coverage + λ · fairness) / cost, and vary λ to trace a trade-off curve. This is easier to compare with the ε-constraint solutions than switching on a threshold.
4. **Then add multiple periods.** The functions for allocating investments to time periods (`allocate_accoording_to_effectiveness`, `allocate_accoording_to_location`, `assign_accoording_to_RWI`) only make sense once the single-period, two-objective greedy matches the MIO.
