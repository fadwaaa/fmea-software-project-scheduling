# Coordination-aware task assignment and scheduling

This repository accompanies the paper "FMEA-Based Multi-Objective Optimization for Coordination-Aware Task Assignment
and Scheduling in Software Projects". It contains the code and the instances needed to reproduce the paper's
experiments, together with their results.

## Repository contents

```
data/                         input instances: Excel files with the sheets teams, developers, tasks, dependencies
  additional/                   four more projects per main instance, with the same scale and coupling, generated
                                from other seeds
  exact/                        exact.xlsx: a small, manually defined instance (8 tasks, 3 developers) whose exact
                                Pareto front is found by evaluating every possible schedule
  main/                         six instances of the main experiment

results/                      one folder per experiment
  ablation/                     360 runs of NSGA-II on the six main instances, seeds 2000-2029, with the risk
                                objective removed or replaced by the number of coordination needs, compared with
                                the proposed model's NSGA-II runs in results/main/
    runs/                         one .npz file per run
    checks.csv                    checks of every run
    comparisons.csv               the schedule selected from each model at each makespan common to the three models
    fig3_gantt.png                Gantt charts of one example: each model's lowest-risk schedule at the
                                  same makespan; a link joins two dependent tasks scheduled in parallel and shows
                                  the risk of their dependency (the sum of both for cyclic tasks); a task has the
                                  color of the highest risk on its links
    fig3_comparison.csv           the comparison drawn in fig3_gantt.png and the rule that selected it
    runs.csv                      record of every run
    schedules.npz                 the selected schedules
    table7.csv                    risk, makespan and imbalance of each model, and how often the proposed model has
                                  lower, equal or higher risk; in these files, no_risk is the first variant of the
                                  paper (makespan and imbalance only) and count the second (number of coordination
                                  needs)
  additional/                   216 runs: the three algorithms on the 24 instances of data/additional, seeds 2000-2002
    runs/                         one .npz file per run
    checks.csv                    checks of every run
    hv_reference.csv              HV reference value
    metrics.csv                   HV and IGD of every run
    runs.csv                      record of every run
    summary.csv                   mean and SD of HV and IGD per scale and coupling combination, and algorithm
  baseline/                     60 runs: the constructive baseline on the six main instances, seeds 2000-2009
    runs/                         one .npz file per run
    checks.csv                    checks of every run
    hv_reference.csv              HV reference value
    metrics.csv                   HV and IGD of every run
    runs.csv                      record of every run
    summary.csv                   mean and SD of HV and IGD per instance and method
  exact/                        exact Pareto front of data/exact, and 30 runs: the three algorithms, seeds 2000-2009
    runs/                         one .npz file per run
    checks.csv                    checks of every run
    exact_front.npz               exact Pareto front, found by exhaustive search
    hv_reference.csv              HV reference value
    metrics.csv                   HV, HV as a percentage of the exact front's HV, and IGD of every run
    runs.csv                      record of every run
    summary.csv                   lowest and highest percentage per algorithm
  main/                         540 runs: the three algorithms on the six main instances, seeds 2000-2029
    fronts/                       final feasible front of every run
    reference_fronts/             reference front of every instance
    runs/                         one .npz file per run
    statistics/                   statistical tests, plots of HV and IGD and their values
    checks.csv                    checks of every run
    hv_reference.csv              HV reference value of each analysis
    metrics.csv                   HV and IGD of every run
    runs.csv                      record of every run
    sensitivity_reference.csv     ranking of the algorithms with each reference front built without one algorithm
    sensitivity_risk.csv          Kendall tau between the risk ranking under the default parameters and under
                                  each other setting
    table1.csv                    size, dependencies and average coupling of each instance
  theta/                        sensitivity to the overlap threshold: 540 runs of NSGA-II at threshold 1.25 (the
                                proposed model and the two ablation variants, seeds 2000-2029); threshold 0.75 uses
                                the saved schedules
    runs/                         one .npz file per run
    checks.csv                    checks of every run
    runs.csv                      record of every run
    instances.csv                 each instance verified feasible at each threshold
    feasibility.csv               share of the saved schedules feasible at each threshold, and runs entirely feasible
    ranking.csv                   Kendall tau of the risk ranking of the schedules feasible under 1.0 and each threshold,
                                  for the saved schedules and, at 1.25, also for those of the new runs; empty when no
                                  saved schedule is feasible
    ablation.csv                  ablation comparison table at each threshold

src/                          the model and the methods, used by the scripts below
  ablation.py                   ablation study
  algorithms.py                 sampling and the three algorithms with their settings
  baseline.py                   constructive baseline (serial schedule generation scheme)
  check_solutions.py            independent solution checker, from the input file only
  exact.py                      exact Pareto front of a small instance by exhaustive search
  fronts.py                     non-dominated points of a set of solutions
  generator.py                  instance generator and its two checks
  instance.py                   reads an instance
  metrics.py                    HV and IGD on normalised fronts
  problem.py                    objectives and constraints
  repair.py                     repair function; first rounds the developer values produced by crossover and
                                mutation to the nearest integer
  runner.py                     one run, the job list of each experiment, parallel execution
  scheduling_rules.py           sequential and parallel conditions of dependent tasks
  sensitivity.py                sensitivity of the risk
  statistics.py                 statistical tests, instance summary and plots
  theta.py                      sensitivity to the overlap threshold

tests/                        automated tests (pytest)

README.md                     this file
compute_metrics.py            fronts, reference fronts, HV and IGD of every run, from the saved runs only
config.py                     all experimental settings
generate_instances.py         builds data/main and data/additional; prints the accepted and skipped seeds
requirements.txt              exact package versions
run_ablation.py               ablation study: comparison table, schedules compared at the same makespan, Gantt chart;
                              --gantt INSTANCE SEED COMPARISON draws another comparison of comparisons.csv
run_checks.py                 independent check of every saved solution (feasibility and objectives); exits with
                              code 1 if a solution violates a constraint or a saved objective differs from the
                              recomputed one
run_experiments.py            runs one experiment and saves every run
run_sensitivity.py            sensitivity of the risk ranking to its parameters
run_statistics.py             instance summary, statistical tests, HV and IGD plots
run_theta.py                  sensitivity to the overlap threshold: feasibility, risk ranking and ablation comparison
```

### File contents

| File | Content |
|---|---|
| `runs/*.npz` | final solutions of one run: `X` (decision variables), `F` (objective values), `G` (constraint violations), with the settings and the record of the run |
| `fronts/*.npz` | distinct feasible non-dominated solutions of one run: `X`, `F` |
| `reference_fronts/*.npz` | distinct feasible non-dominated solutions of all runs of one instance: `X`, `F` |
| `runs.csv` | one row per run: instance, algorithm, seed, initial-population identifier (`init_fingerprint`), first generation with a feasible solution (`first_feasible_generation`; -1 marks a failed run; no run failed), feasible solutions, evaluations and run time |
| `checks.csv` | one row per run: number of solutions, how many violate a constraint, and largest difference between saved and recomputed objectives |
| `hv_reference.csv` | reference value r of the HV for each analysis, in all folders except `ablation/` and `theta/` |
| `statistics/` | Friedman, Wilcoxon with Holm correction and A12 results, HV and IGD plots and their values |

`F` holds the coordination risk, makespan and workload imbalance, in this order. In `ablation/` and `theta/`, the first variant
(`none`) has only the makespan and workload imbalance, and in the second (`count`) the number of coordination needs
replaces the risk.

## Install

Requires Python 3.13. The code was run on Windows 11. In PowerShell, from the repository folder:

```
py -3.13 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

The second command allows the activation script to run in the open PowerShell window only.

If py is not recognized, run python --version. If it shows Python 3.13, replace the first command with:

```
python -m venv .venv
```

## Run the tests

```
python -m pytest -q tests        # tests every part of the code, about 5 minutes
```

## Reproduce the results

The instances in `data/main` and `data/additional` are produced by the generator. To generate them again in a new
folder, `rerun_data/`, leaving `data/` unchanged:

```
python generate_instances.py all --data rerun_data
```

To generate them again and compare their content with the supplied files (prints MATCH or DIFFERENT for each file):

```
python generate_instances.py check
```

The commands below run all experiments and analyses again in a new folder, `rerun/`, leaving `results/` unchanged:

```
python run_experiments.py main --results rerun
python run_experiments.py ablation --results rerun
python run_experiments.py baseline --results rerun
python run_experiments.py exact --results rerun
python run_experiments.py additional --results rerun
python run_experiments.py theta --results rerun

python run_checks.py main --results rerun
python run_checks.py ablation --results rerun
python run_checks.py baseline --results rerun
python run_checks.py exact --results rerun
python run_checks.py additional --results rerun
python run_checks.py theta --results rerun

python compute_metrics.py --results rerun
python run_statistics.py --results rerun
python run_sensitivity.py --results rerun
python run_ablation.py --results rerun
python run_theta.py --results rerun
```

To recompute only the checks, tables and figures from the saved runs in `results/`, run the commands from
`run_checks.py` on, without `--results rerun`.

Each run is saved as soon as it ends and finished runs are skipped, so an interrupted experiment can be started
again.

The results in `results/` were produced on a laptop with an Intel Core i7-13620H processor (10 cores) and 16 GB of
memory, under Windows 11, with 8 runs in parallel, the default of `run_experiments.py`. Run time on that laptop:

| Experiment | Runs | Run time |
|---|---|---|
| main | 540 | 6 h |
| ablation | 360 | 4 h |
| baseline | 60 | 1.5 h |
| exact | 30 | 15 min |
| additional | 216 | 2.5 h |
| theta | 540 | 6 h |
| checks and analyses | - | 16 min |

About 20 hours in total.
