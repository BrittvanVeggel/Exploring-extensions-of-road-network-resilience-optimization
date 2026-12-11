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

### Ideas for a multi-objective method: NSGA-II

The intended solution method is the Non-Dominated Sorting Genetic Algorithm II (NSGA-II), an evolutionary algorithm designed for multi-objective problems that produces an approximation of the Pareto front. In each generation, it ranks the solutions into Pareto fronts (fast non-dominated sorting), computes a crowding distance within each front to keep the solutions diverse, selects parents by binary tournament on rank and crowding distance, creates offspring by crossover and mutation, and keeps the best solutions of parents and offspring combined. The resulting front can then be compared with the ε-constraint solutions of the MIO. **NSGA-II itself has not been implemented**; the building blocks below have been explored.

**Initial population: randomized adaptive greedy (implemented, see the open problem above).** The randomized adaptive greedy generates the initial solutions. The parameter `alpha` makes the greedy choose randomly among the top α% of candidates, so every run gives a different solution, and `thresh_cov` switches the selection between the coverage and the fairness objective. Ideas for making the greedy more adaptive:
- check after a few iterations how the solution performs on each objective and on the budget, and switch the selection criterion accordingly;
- prioritize cheaper or more expensive investments;
- prioritize costly investments with a high coverage.

**Crossover: combining solutions.** Three ideas:
1. *Split the solutions into areas and combine the areas* (partly implemented in `RAGreedy_crossover_method.ipynb`). The investments of each solution are divided into spatial clusters (`allocate_accoording_to_location`), and an offspring takes one area from one solution and another area from another.
2. *Order the investments of each solution from most to least impact,* for the different objectives, and combine the solutions based on this order.
3. *Randomly combine the solutions.*

**Local search and mutation: swaps (explored in `combining_solutions_for_genetic_mutations.ipynb`).** Local search can generate new solutions from the greedy solutions, and can serve as the mutation step:
- swap paths (clusters of edges), facilities or time periods;
- 1-to-1 or 2-to-2 swaps, between time periods, and between selected and not-selected paths;
- select the paths to swap out based on price, coverage, the ratio of coverage to costs, or another objective; compute the same values for the paths that were not selected;
- choose the replacement based on a criterion other than the original objective, randomly from the top x% for a given value, or as a combination of options that together score best on a criterion.

**Time periods.** The greedy selects investments but does not schedule them. Three strategies assign the selected investments to periods within each period's budget (including budget carried over from earlier periods): by the order in which the greedy selected them, by location (grouping nearby investments), or by relative wealth index (serving the most vulnerable populations first). These are implemented in `flood_mit_NDGAII.py` (`allocate_accoording_to_effectiveness`, `allocate_accoording_to_location`, `assign_accoording_to_RWI`).

**Prerequisite.** All these methods depend on a correct and shared evaluation of both objectives (see "Open problem" above). Until the greedy and the MIO compute coverage and fairness in the same way, the solutions of the two methods cannot be compared.
