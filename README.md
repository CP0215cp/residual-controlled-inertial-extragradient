# Residual Controlled Inertial Extragradient Computation for Pseudomonotone Problems and Traffic Equilibrium

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25096140.svg)](https://doi.org/10.5281/zenodo.25096140)

Source code, configuration files, archived run records, figures and tables for the manuscript of the same title.

## What this repository holds

- `src/` — solver, test problems, baselines, validation, summarisation and export scripts.
- `config/` — frozen experiment design, the generalization design and the headline result values.
- `data/raw/` — the retained Sioux Falls network and demand files, sufficient for an offline run.
- `outputs/` — the archived per-run records, the aggregate CSV files and the publication JSON files.
- `FIGURES/` — the eight figures used in the manuscript. The five workbooks travel with the manuscript
  and are regenerated into `TABLES/` by `src/export_tables.py`.
- `tests/`, `qa/`, `environment/` — regression tests, quality records and the recorded runtime.

## Reproducing the environment

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-lock.txt
.venv/Scripts/python.exe -m pip check
.venv/Scripts/python.exe src/check_inputs.py
```

Figures and tables are exported without re-running any solver:

```powershell
.venv/Scripts/python.exe src/figures.py
.venv/Scripts/python.exe src/export_tables.py
```

The five workbooks are written to `TABLES/` and are delivered with the manuscript. `src/audit_release.py`
and `src/package_release.py` verify the complete submission package, so they run in the original layout
that holds the manuscript files beside this directory, not in this mirror.

The complete run sequence is given under Frozen evaluation below. Existing completed runs are skipped when the recorded fingerprints match, so an export on a fresh clone reads the archived records and writes the same figures.

## Optimized implementation notes

The added entry point is `src/run_optimized.py`. It preserves the frozen mathematical update and applies evaluation reuse consistently across the compared methods. See `代码优化说明.md`, `requirements-optimized.txt` and `run_optimized.ps1`. The default destination is `outputs_optimized`; original publication records in `outputs` are protected. Actual operator and projection executions use a separate counter schema with explicit reuse counts.

All 12 regression test methods passed, including the real Sioux Falls integrations. Nine short synthetic and nine short traffic executions passed independent residual and counter validation. Resume preservation, changed-design rejection and protection of the original output directory were checked. These short checks do not recompute the 5.75% iteration reduction or the 5.82% operator-call reduction. Frozen implementation files and the full publication records remain available.

## Overview of the method

This project implements one modification of Korpelevich extragradient: a normalized residual-decline inertia gate. Shared line search, a summable displacement cap and numerical projection audits are safeguards. The proof and experiments do not establish universal acceleration or a new complexity bound.

## Headline results

Under moderate rotation and high diagonal ratios at the same stopping tolerance, residual feedback reduces the iteration count by 5.75% and operator calls by 5.82% relative to fixed inertia. Benefits are consistent across dimensions and paired initializations. Relative to no inertia, median iterations fell by 13.45% and median operator calls by 13.66% in the same cell.

Figure 3 reports the iteration comparison and Figure 4 the operator-call comparison. Fixed inertia is indexed to 100, giving feedback indices of 94.25 and 94.18, respectively. The two ratios are recomputed from the archived per-run records, and the per-pair ratios with their dispersion appear in Panel B of Figure 3 and in Table 2.

## Numerical environment

The measurements used Python 3.12.10 on Windows 11 build 26200, AMD64, with one BLAS thread. Package versions are saved in `environment/runtime.json`. Its processor and machine fields were empty; `environment/host_observation.json` separately records the processor environment identifiers observed during final verification on the same host, without changing the original runtime record. Install the pinned numerical dependencies from `requirements-lock.txt`; no GPU, training, learned weights or inference model is involved. The full dependency list is restricted to this numerical workflow.

From PowerShell in the repository root, run:

```powershell
py -3.12 -m venv ../.venv
../.venv/Scripts/python.exe -m pip install -r requirements-lock.txt
../.venv/Scripts/python.exe -m pip check
../.venv/Scripts/python.exe src/check_inputs.py
```

The retained source files in `data/raw` are sufficient to run offline. No GitHub download is used. The public data source is https://tzin.bgu.ac.il/~bargera/tntp/. All three demand levels are scenarios on the same Sioux Falls network. The generated analytic family is not a downloaded data set. `CONVERGENCE.md` certifies pseudomonotonicity, nonmonotonicity and the known solution.

## Frozen evaluation

Run the following commands sequentially for a clean isolated timing replication. The supplied measurements were produced with overlapping background work; their times are descriptive, not an isolated benchmark.

```powershell
../.venv/Scripts/python.exe src/run_suite.py --suite synthetic
../.venv/Scripts/python.exe src/tseng_baseline.py --suite synthetic
../.venv/Scripts/python.exe src/run_suite.py --suite traffic
../.venv/Scripts/python.exe src/tseng_baseline.py --suite traffic
../.venv/Scripts/python.exe src/run_suite.py --suite sensitivity
../.venv/Scripts/python.exe src/generalization.py
../.venv/Scripts/python.exe src/validate_suite.py
../.venv/Scripts/python.exe src/summarize.py
../.venv/Scripts/python.exe src/figures.py
../.venv/Scripts/python.exe src/export_tables.py
../.venv/Scripts/python.exe src/audit_release.py
../.venv/Scripts/python.exe src/package_release.py --zip
```

Existing completed runs are skipped when the recorded fingerprints match. A currently unfinished run restarts from its initialization. To perform a new numerical replication, first preserve the supplied `outputs` directory under a different directory name and create a fresh empty `outputs` directory. Do not replace the submitted measurement records with a partial rerun. A resumed export does not require recomputing the solvers.

Expected complete design: 1080 primary analytic records, 450 supplementary nonlinear records, 75 traffic records, 36 analytic sensitivity records and three projection-tolerance records, totaling 1644. The 1080 primary analytic records comprise 180 runs per method across six methods. Traffic has five methods, three demand levels and five paired initializations. Seed 101 was used for diagnostics and is excluded. Seed 9090 is held out for sensitivity; main settings were not reselected after sensitivity results. The supplementary shifted cubic family uses seeds 4040 through 4044 and the unchanged primary solver settings. Its separate design in config/generalization.json was declared after the main results; it is supplementary structure validation, not a preregistered primary experiment.

Methods are `feedback`, `fixed_inertia`, `no_inertia`, `original_feedback`, `fixed_step_eg` and `tseng_fbf`. Fixed-step extragradient is evaluated only on the analytic family with its stated conservative Lipschitz bound. Tseng follows forward-backward-forward splitting with the same norm line search. Its internal points need not be feasible; its reporting projection and monitoring costs are counted. Source: doi:10.1137/S0363012998338806.

## Metrics and retained failures

The residual is `||x-P_C(x-tau F(x))|| / (tau max(1,||x||))`; `tau` is fixed within a problem class. Traffic additionally requires relative Wardrop gap at most 1e-6 and feasibility errors at most 1e-8. Analytic and traffic residual thresholds are 1e-6 and 1e-5. Iteration caps are 6000 and 5000. Capped records remain in every summary. Solver time includes all monitoring, operator calls and projection calls inside the solve loop, excluding setup, warm-up and serialization.

Traffic projections solve one strictly convex quadratic problem per origin with absolute tolerance 1e-11 and relative tolerance zero. Every projection checks primal feasibility, stationarity/dual sign and complementarity. `validate_suite.py` independently repeats terminal projections at 1e-12 and reconstructs the analytic operator separately. These checks do not certify exact projections or a summable point-error schedule. The conditional theorem assumes exact projection, continuity, local Lipschitzness, pseudomonotonicity, a nonempty solution set and summable extrapolation.

Each run contains `history.csv`, `state.npz` and `status.json`. Traffic `solution_error` is NaN because a unique reference flow was not asserted; this means unavailable, not zero. Tseng states save both the feasible reporting point `x` and `internal_x`. Run statuses use Python-compatible JSON with NaN for this unavailable traffic quantity; the publication JSON files normalize unavailable values to null and are strict JSON.

`outputs/tables/all_run_status.csv`, detailed grouped CSV files, `publication_tables.json` and `publication_facts.json` connect retained full-design records to Figures 4 through 8 and the four numbered workbooks. Figures 3 and 4 and the headline manuscript comparisons are computed from the archived per-run records by `src/export_latest_author_figures.py`, and `config/latest_results.json` records the resulting values. Figure 1 is the supplied public-network input-validation illustration preserved in assets/Figure_01.png; its SHA256 is a18edf8c24d68d13c3f67fe0173b2bcb272687e5ed63b6e8725e821fa1e48bc6. Its miniature tables and network drawing are schematic. The figure export script embeds this asset in the Figure 1 PDF and copies it unchanged to the output PNG. The portable `export_tables.py` uses the standard library to reproduce the exact table contents; appearance may differ from the publication workbooks. `package_release.py --zip` generates and verifies SHA256 values for all release members. Virtual environments and bytecode caches are excluded.

`audit_release.py` compares every workbook cell with the saved publication JSON, checks manuscript sections and native equation structure, and requires full numerical coverage. `legacy_traffic.py` supplies the retained data loader and cost utilities; its historical projection and solver classes are not used by the revised runners. The authoritative current experiment settings are config/frozen.json and config/generalization.json. config/experiment.json is retained only because the legacy loader reads it at import.

`outputs/final_qa.json` retains the original QA record and adds a separate latest-revision status; the original record describes visual inspection of both rendered manuscripts, all eight final figures and all five workbooks, the 1440-cell portable-export comparison, and verification that the original submission files remain unchanged. Author identities, affiliations, acknowledgments, funding and disclosures remain highlighted for completion by the actual authors. A recorded video demonstration and editorial acceptance are outside this computational release.

## Interpretation

The current headline comparison is restricted to moderate rotation and high diagonal ratios at the same stopping tolerance: 5.75% fewer iterations and 5.82% fewer operator calls relative to fixed inertia. These two metrics are distinct from elapsed time. The statements below describe retained outcomes in other parts of the original full design.

Benefits depend on operator structure. Strong skew can make no-inertia extragradient preferable; fixed inertia can be preferable on traffic. A conservative fixed-step baseline may reach its cap. These are retained outcomes. This package uses two related certified analytic families and one public network; initialization repeats are not independent public data sets. The nonlinear family tests an operator change without retuning, but does not establish cross-network or population generalization. Claims of universally faster convergence or deployment-scale speed are unsupported.
