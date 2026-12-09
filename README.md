# MBH-TOPTW: Multi-Base Heterogeneous Team Orienteering Problem with Time Windows

Instances, code and raw results of the paper

> Canut-de-Bon, D. A., Catalán, A. H., Yuraszeck, F. J., Smith, A. E. *Multi-Base Heterogeneous Team Orienteering Problem with Time Windows for Aerial Surveillance*. Manuscript under review.

The problem routes a heterogeneous team of aircraft, stationed at several bases, over a set of scored surveillance
areas with time windows, so as to maximise the collected score. An aircraft may recover at a base different from the one
it departed from. Three methods are compared: a compact MILP, a column generation method with Tabu Search pricing
and exact certification (CG), and the same column generation with heuristic pricing only (CG-TS).

## Contents

```
instances/benchmark_het/     20 adapted Cordeau instances pr01..pr20 with a heterogeneous fleet (profiles A/B/C)
instances/scalability/       pr02 family, 3 aircraft, 20..90 areas
instances/scalability_hard/  pr06 family, 7 aircraft, 40..280 areas
instances/random/            100 random instances (20 scenarios x 5 replications; seed = 1000*scenario + replication)
instances/real/              case study: eight Chilean MPAs (real_chile) and all 28 Chilean MPAs (real_chile_large), files + metadata
instances_src/               the 20 original (homogeneous) adapted Cordeau files, for reference
code/mbh_core.py             model, route evaluation, MILP, column generation, Tabu Search
code/mbh_instances.py        instance generators (heterogeneous profiles, scalability, random, real instance)
code/mbh_experiments.py      campaign driver with checkpointing, statistics, LaTeX export
code/run_campaign.py         command-line campaign (PC with Gurobi)
code/MBH_Experiments_Colab.ipynb   benchmark, scalability and randomized campaigns, and the eight-MPA case study (Google Colab + Gurobi WLS licence)
code/MBH_case_studies_Colab.ipynb   rebuilds and solves both case studies (eight MPAs and all 28 Chilean MPAs) and computes the relaxation bound
code/MBH_cgts_seeds_Colab.ipynb     CG-TS with five random seeds (variability study)
code/mbh_enumerate.py        complete enumeration of the optimal plans of the case study
code/case_sensitivity.py     sensitivity analysis of the case study (Table 10 of the paper), by complete enumeration
code/real_chile_large_sectors.json  sectors of the extended case study (all 28 Chilean MPAs in the WDPA)
code/run_case_large.py       runs MILP, CG and CG-TS on the extended case study on a local computer
code/case_large_bound.py     relaxation bound of the extended case study (Table 11 of the paper)
code/test_*.py               tests against complete enumeration and a solver-free check of the model structure
results/runs_clean.csv       one row per run (411 runs): value, bound, gap, time, status, iterations, columns
results/routes/              the routes of every run (JSON)
results/real_instance/       the real instance as solved, its metadata, the enumeration of its optimal plans and the sensitivity analysis
results/paper_tables/        the LaTeX tables of the paper, generated from runs_clean.csv
results/real_instance_large/ the extended instance, its metadata and the relaxation bound
results/revision/            CG-TS with five seeds (cgts_seeds.csv) and the case-study runs under the strict daylight rule
results/SUMMARY.txt          summary printed by the notebook
```

## Instance file format

```
R V D                                   number of aircraft, areas, bases
T v w d                                 per aircraft: endurance (min), speed (km/h), detection width (km), departure base (0 = free)
id x y size score open close            per area: coordinates (km), size (hundreds of km2), score, time window (min)
id x y 0 1 0 1000                       per base (numbered after the areas)
```

The area lines may carry an optional eighth column `end`, the latest time (min) by which the surveillance must be
completed. Aircraft r must then start area i by min(close_i, end_i - surveillance time of r over i), and cannot visit
it if that time is earlier than open_i. The case-study instances use it for sunset. Without the column the model is the
one of earlier versions, so the benchmark, scalability and random instances are unaffected.

Travel time of aircraft r between two locations: Euclidean distance / speed. Surveillance time of an area: size * 100 * 60 / (w * v) minutes (exhaustive sweep). In the real instance the sizes stored are effective sizes A(-ln(1-Pmin))/200 and the widths are lateral detection ranges, so that the same rule reproduces the Koopman random-search time.

## Reproducing the experiments

Requirements: Python 3.10+, numpy, pandas, gurobipy 12+ with a licence that is not size-limited (an academic WLS licence is free).

```
cd code
python test_model_structure.py      # solver-free check of the MILP and pricing models
python test_cg_tiny.py              # CG and CG-TS against complete enumeration
python case_sensitivity.py ../results/real_instance   # sensitivity analysis of the case study (no solver needed, a few seconds)
python run_campaign.py --inst ../instances --out ../results_new --campaigns benchmark scalability random
```

The notebooks in `code/` run the same experiments on Google Colab with checkpointing to Google Drive. They download the code and the
instances from this repository, so they need only a Gurobi WLS licence (Colab Secrets or a `gurobi.lic` file in Drive).

## Changes in version 1.4.1

- The Colab notebooks are rewritten in English and are self-contained: they download the code and instances from this repository.
  The three earlier case-study notebooks are replaced by `MBH_case_studies_Colab.ipynb` (both case studies, complete enumeration,
  relaxation bound) and `MBH_cgts_seeds_Colab.ipynb` (five seeds), which run the final model of version 1.4.
- Labels in the summary files of `results/` are in English. No result changes.

## Changes in version 1.4 (revision)

- Strict daylight rule in the case studies: a pass over an area must end before sunset (optional eighth column of the
  instance file, see above). Code: `mbh_core.py` (route evaluation, Tabu Search, exact pricing and MILP use an
  aircraft-dependent latest start) and `mbh_instances.py`. Both case studies were rerun (`results/revision`,
  `results/routes`, `runs_clean.csv`): the values do not change (196 and 944/908); only the times differ.
- Variability of CG-TS: five seeds (0, 1000, 2000, 3000, 4000) on pr01-pr20 and on the first replicate of the
  even-numbered random scenarios (`results/revision/cgts_seeds.csv`). Seed 0 reproduces the reported values.
- The benchmark, scalability and random results are unchanged.

## Changes in version 1.3

Extended case study `real_chile_large`: every marine protected area of Chile in the WDPA (28 areas; the five largest
parks cut into 46 sectors of about 40,000 km2), 69 nodes, seven bases and nine aircraft of the three public classes
(an illustrative fleet). Instance, results of MILP, CG and CG-TS (`results/real_instance_large`, `results/routes`,
`runs_clean.csv`) and the relaxation bound used in the paper. The base case study is unchanged.

## Changes in version 1.2

Sensitivity analysis of the case study (`code/case_sensitivity.py`, results in `results/real_instance/sensitivity.csv`):
planning date, crew-duty limit, minimum detection probability, strategic importance, basing of the second P-3ACH and
unavailability of each aircraft. Every scenario is solved exactly by complete enumeration; the script checks that no
feasible route reaches the length cap of the enumeration. Nothing else changes.

## Changes in version 1.1 (case study)

The case-study instance (`real_chile`) now uses the areas of the creation decrees of the marine parks, rounded to the
nearest thousand km2: Rapa Nui with Motu Motiro Hiva 729,000; Nazca-Desventuradas 300,000; Juan Fernandez 286,000
(marine park 262,000 + multiple-use area 24,000); Diego Ramirez-Paso Drake 144,000. The Paso Drake sector is the southern
half of the austral park and its reference point is the centroid of that half (58.69 S, 70.30 W); in version 1.0 it lay
near Cape Horn, outside the park. The optimum is 196 of 228 (version 1.0: 188 of 218). `mbh_enumerate.py` enumerates its
optimal plans: 8 plans, 4 of them with the helicopter on the ground.
Benchmark, scalability and random campaigns are unchanged.

## Licence

Code: MIT. Instances and results: CC BY 4.0. The adapted Cordeau instances derive from the MDVRPTW instances of Cordeau, Laporte and Mercier (2001).
