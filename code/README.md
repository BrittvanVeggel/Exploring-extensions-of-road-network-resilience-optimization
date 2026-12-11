# Code

Python modules used for the results in Chapter 5.

| File | Description |
|---|---|
| `set_up_FMO.py` | Connects population and facilities to the road network, generates candidate paths (shortest paths for K = 4 weightings between distance and upgrade costs, as in Chapter 4), evaluates the flood risk and costs of paths, and analyses accessibility, with plotting functions for the results |
| `edit_data.py` | Data preparation, including interpolation of the poverty data to a grid (Kriging) and generation of upgrade costs |
| `split_edges_dataframe_with_proper_node_bookkeeping.py` | Splits roads into segments of at most `MAX_SIZE_ROADS` meters and updates the nodes accordingly |
| `dominance_subpaths.py` | Fast detection of paths whose set of at-risk edges is a subset of another path's (bitmask encoding with Numba) |
| `useful_functions.py` | General helper functions |
| `SETTINGS.py` | Settings: maximum travel distance per facility type, maximum distance to the road, maximum road segment length and coordinate reference system |

The greedy heuristic used in the dissertation is implemented in the notebook `experiments/RAGreedy vs epsilon solutions - benchmarking - single period.ipynb`.
