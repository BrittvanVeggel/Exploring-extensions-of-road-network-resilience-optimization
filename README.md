# Equitable and Flood-Resilient Access to Essential Services: Bảo Lâm, Vietnam

Code accompanying Chapter 5 of the PhD dissertation *Optimizing Large-Scale Geospatial Accessibility Problems in LMICs* (B. van Veggel, University of Amsterdam).

This chapter extends the road resilience optimization of Chapter 4 (see the [road resilience repository](https://github.com/BrittvanVeggel/Road-Network-Resilience-Optimization-Approach-to-Improve-Healthcare-Accessibility)) with multiple facility types (healthcare facilities, schools and markets), facility upgrades, two levels of flood resilience (20- and 100-year return periods), a fairness objective based on poverty levels and multi-period planning. The trade-off between coverage and fairness is explored with an ε-constraint method with bisection, and a greedy heuristic is compared with the exact model. The methods are applied to Bảo Lâm district in Cao Bằng province, Vietnam.

This chapter is exploratory, and the work continues in a collaboration with the University of Kent and AMDI.

## Repository structure

| Folder | Content |
|---|---|
| [`code/`](code/) | Python modules used for the results in the dissertation: data preparation, path generation and accessibility analysis. |
| [`experiments/`](experiments/) | Notebooks that prepare the data, analyse current accessibility and produce the results of Chapter 5. |
| [`in-development/`](in-development/) | Work in progress on a multi-objective randomized adaptive greedy heuristic and alternative methods. Not used for the results in the dissertation and not guaranteed to run. |

## Installation

The code uses Python 3.10 with geopandas, pandas, numpy, networkx, osmnx, shapely, numba, joblib, pandarallel, pykrige, scikit-learn and matplotlib. The optimization models require **Gurobi** with a valid license (free for academic use).

## Data

The data is not included in this repository. All datasets were clipped to Cao Bằng province or Bảo Lâm district using the GADM boundaries.

| Data | Source |
|---|---|
| Population | [WorldPop](https://www.worldpop.org), 100 m resolution (accessed November 2024) |
| Road network | [OpenStreetMap](https://www.openstreetmap.org) contributors (accessed November 2024) |
| Administrative boundaries | [GADM](https://gadm.org) version 4.1 |
| Flood hazard | [Fathom](https://www.fathom.global) flood hazard data (2022): 20- and 100-year return periods |
| Poverty levels | Poverty levels (1–4) published by Cao Bằng province, combined with GADM boundaries; collected by Ngoc Dao |
| Facilities (healthcare facilities, schools, markets) | Official government lists of facilities, geolocated and verified with Google Maps and other sources; collected by Ngoc Dao |

## License

This project is licensed under the MIT License.
