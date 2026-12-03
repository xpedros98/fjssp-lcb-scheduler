# Scheduling Generic Tool — FJSSP-LCB

Constraint Programming (OR-Tools CP-SAT) scheduler for the **Flexible Job Shop Scheduling Problem with Limited-Capacity Buffers** (FJSSP-LCB). This is the software of the PhD thesis *Contributions to the Flexible Job Shop Scheduling Problem with Limited-Capacity Buffers* (J. Pedrosa Alias, Universitat Politècnica de Catalunya, 2026).

The tool schedules production orders on a shop of flexible lines connected by intermediate buffers of limited capacity. It decides routes, line assignment, start times, rates and buffer use, and it optimizes a weighted multi-objective function.

## Setup

Tested with Python 3.14.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

## Quick start

```bash
python main.py
```

By default `main.py` runs the demonstrative instance included in the repository (`fac_name = "demo_fac"`, `order_name = "demoo"`). All paths are relative to the repository root.

## Data

```
Data/Factories/demo_fac.json     demonstrative shop (lines, buffers, products, recipes)
Data/Orders/demoo.json           demonstrative orders
Data/Orders/demoo_n1..n8.json    subsets of the demonstrative orders (job-count sweep)
```

The input format (shop file and orders file) is described in the appendix of the thesis.

**Industrial case study.** The thesis also evaluates the tool on an industrial case. Those data are confidential and are **not** included in this repository. Any plant and its orders written in the same JSON format as the demonstrative instance can be scheduled in the same way.

## Methods and main settings

Settings are attributes of `Scheduler.__init__` (`src/classes/schedulerClass2.py`). Those read with `get_param` can also be overridden from an optional JSON file `Data/Parametrizations/<name>.json` (create the folder yourself; pass `<name>` as the Scheduler's `parametrization_name`).

| Thesis method | Code |
|---|---|
| Method 0: human-inspired heuristic (HIH) | `quick_schedule_flag = 1` |
| Method 1: buffer-free Foundational model + repair | `modelling_case = 0`, then AHA (`fix_schedule_quick`) or memetic GA (`ga_fixing_flag`) |
| Method 2: monolithic buffer-aware model | `modelling_case = 1`, `automatic_mode = 0` |
| Method 3: incremental buffer-aware model | `automatic_mode = 5` (fixed Ts) or `6` (adaptive Ts); groups of `n_orders_chained` jobs |
| FJSPLib benchmarks | `modelling_case = 3` |

Other settings:
- **Pre-processing:**
  - IJA (initial job assignment from stock): `serve_stock_flag`
  - JBLSH (job batching and lot streaming): `same_P_jobs_batch_flag`, `lot_streaming_from_S_bounds_flag`, `lot_streaming_flag` / `informed_lot_streaming_flag`
  - Buffers below `min_buff_q` are left out of the shop graph and of the lot-streaming bounds
  - OPR (optimized path reduction): `paths_optimization_flag`, `paths_limit`, `distribute_production`
  - KBFBA (buffer bounds): `kbfba_flag`
- **Task refinement (incremental method):** `live_fix_flag` (also `live_fix_max_passes`, `live_fix_time_cap_s`). After each iteration, committed tasks are sped up, moved earlier or re-assigned to another admitted buffer. Quantities never change, and a change is kept only if no constraint is violated (`validate/refine.py`).
- **Objective:** `weights` with keys `time` (or `makespan`), `cost`, `freshness`, `lines`, `starts`, `quantities`. Terms are normalized by their bounds and scaled to integers with a data-dependent factor, so that every active coefficient is at least 10⁴ (`cp/define_objective.py`; the coefficients used are logged).
- **Solver:** `solver_timeout_s` (per solve or sub-model), `workers_num` (default `cpu_count − 4`). Job order: `ascending_q_bool` (the thesis runs use descending order).

## Code layout

```
main.py                                   entry point
src/classes/schedulerClass2.py            Scheduler: settings, input reading, optimization loop
src/classes/schedulerClass2_methods/
  cp/              CP-SAT model: tasks, shared buffer layer (buffer_dynamics.py), objective, solve, hints
  pre_processing/  jobs (JBLSH, adaptive Ts), paths (OPR, HIH), buffers (KBFBA)
  validate/        buffer simulation, overlap check, AHA and GA repair, task refinement (refine.py)
  plot/            Gantt charts, buffer plots, shop graph
  Ts.py            rescaling of committed tasks between sampling times (incremental method)
```

Outputs (schedules, results database, GA population) are written to `Data/Outputs/`, which is created on demand.

## Citation

If you use this software, please cite the thesis:

```bibtex
@phdthesis{pedrosa2026fjssplcb,
  author = {Pedrosa Alias, J.},
  title  = {Contributions to the Flexible Job Shop Scheduling Problem with Limited-Capacity Buffers},
  school = {Universitat Polit{\`e}cnica de Catalunya},
  year   = {2026}
}
```

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). The thesis document itself is distributed separately by the university under its own terms.

## Status

Research prototype, not packaged for end-user deployment. Code comments are partly in Catalan.
