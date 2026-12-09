---
name: nekrs-ml-examples
description: How the nekRS-ML examples under examples/ are set up and run -- the gen_run_script -> setup_case -> nrsrun_<system> -> run.sh chain, which input files are templates that get overwritten, where the Python venv comes from, and parameters (polynomial order, mesh size) that are hard-coded outside the .par. Use before running, modifying or sweeping any nekRS-ML example (tgv_gnn_*, tgv_gt_*, turbChannel_srgnn, turbChannel_wallModel_ML, shooting_workflow_*, periodicHill_ensemble, alcf4).
---

# Setting up and running the nekRS-ML examples

Covers the examples listed in the "nekRS-ML examples" table of
`examples/README.md`. The plain nekRS examples (gabls1, hemi, ktauChannel, ...)
are kept for parity with upstream, use none of this machinery and are out of
scope.

Each example's `README.md` gives the exact `gen_run_script` invocation; this
skill covers what the READMEs leave implicit.

## 1. The script chain

```
./gen_run_script <system> <NEKRS_HOME> [args]
  -> $NEKRS_HOME/bin/ml/setup_case      (installed copy; args, venv, case name)
     -> ./nrsrun_<system> <case> <nodes> <time>   (example-local; writes run.sh)
```

- `gen_run_script` is a two-line wrapper that hard-codes the example's flavour
  (`--model dist-gnn|sr-gnn`, `--client posix|adios|smartredis`,
  `--deployment offline|colocated|clustered`, `--ml_task train|inference`,
  `--ensemble el`) and forwards the rest. `./gen_run_script <sys> <home> --help`
  lists the options.
- `nrsrun_<system>` is **per example**: ranks per node, CPU bind lists, queue
  defaults and all post-processing/training steps live there, and they differ
  between examples. Read it; do not assume another example's.
- Its tunables are `: ${VAR:=default}` lines at the top (`RANKS_PER_NODE`,
  `SIM_RANKS_PER_NODE`, `SIM_NODES`, `QUEUE`, `CPU_BIND_LIST`, ...). Override
  them by setting them in the environment of `gen_run_script`, e.g.
  `SIM_RANKS_PER_NODE=6 ./gen_run_script aurora $NEKRS_HOME ...`.
- If `--nodes` is omitted, `setup_case` takes the count from `$PBS_NODEFILE`,
  i.e. it expects to be inside a job.
- `setup_case` curls an external URL as a connectivity check and exits if it
  fails, so on compute nodes the ALCF proxy variables must be set.
- `./clean` in each example removes what the scripts generate.

## 2. Which files you may edit

`nrsrun_*` regenerates some inputs every time it runs, silently discarding
edits to the generated copy. Edit the source:

| Example style | Source you edit | Overwritten on each `gen_run_script` |
|---|---|---|
| Online (`--deployment colocated/clustered`: `tgv_gnn_online*`, `shooting_workflow_*`) | `<case>.par.safe` | `<case>.par` |
| Mesh sized by node count (`alcf4`, `shooting_workflow_adios`) | `<case>.par.safe`, `<case>.box.safe` (placeholders `NX NZ LX LZ`) | `<case>.par`, `<case>.box`, `<case>.re2` (genbox) |
| `--ml_task` (`turbChannel_wallModel_ML`) | `<case>_train.*` / `<case>_inference.*` | `<case>.{par,box,udf,usr,re2,oudf}` |
| Offline (`tgv_gnn_offline*`, `tgv_gt_offline_traj`, `turbChannel_srgnn`) | `<case>.par` directly | nothing -- but `.re2` is committed, see below |

- In offline mode `setup_case` finds the case with `ls *.par`, so **exactly one
  `.par` may be in the directory**. `alcf4` keeps a plain `turbChannel.par`
  next to the `.safe` only for this lookup.
- Offline examples ship a pre-built `.re2`; their `input.box` is **not** used by
  the scripts. Changing the mesh there means running genbox yourself:
  `$NEKRS_HOME/Nek5000/bin/genbox <file>.box <case>`.
- For box meshes: elements = nelx x nely x nelz; keep the total divisible by
  the rank count for an even rcb partition, and scale the matching
  `[CASEDATA]` length (`xLength`/`zLength`) with the element count if the
  resolution should stay fixed.

## 3. Parameters hard-coded outside the .par

Changing `polynomialOrder` in the `.par` is **not enough** for any example with
an ML stage. The order is also baked into `nrsrun_<system>`, and the run either
fails or silently compares against the wrong reference:

- dist-gnn / dist-gt: `create_halo_info_par.py --POLY 7`, output dirs
  `gnn_outputs_poly_7`, `traj_poly_7`, and the `ref/..._poly_7` paths used by
  `check_input_files.py`; also in `clean`.
- sr-gnn: snapshot names `turbChannel_p70.*` / `turbChannel_p10.*`,
  `--target_poly_order 7 --input_poly_order 1`, and the model file name
  `gnn_3_7_...tar`.

Grep the example for the old value (`grep -rn "poly\|POLY\|_p70" .`) before
assuming a change is complete. Rank counts are coupled the same way:
`ref/` trajectory data is stored per `data_rank_<r>_size_<n>`.

## 4. The Python venv

- Default path is `${PWD}/../_env`, with suffixes **always** appended:
  `_<model>` if set, then `_<client>` (default `posix`), then `_<ensemble>`.
  So `--venv_path /x/_env` resolves to e.g. `/x/_env_dist-gnn_posix`. Pass the
  prefix, not the venv itself.
- `examples/_env_dist-gnn_{posix,adios,smartredis}` are the shared venvs for
  examples run in place.
- If the resolved path does not exist, `setup_case` **builds a new venv** on
  whatever node it is running on (pip installs; for sr-gnn on Aurora it also
  compiles pyg-lib, and smartredis builds SmartSim). Point `--venv_path` at an
  existing one when running from a copy of the example outside `examples/`.

## 5. The generated run.sh

Two flavours; the README says which:

- **Run inside an existing job** (`./run.sh`): every example not listed below
  (all tgv_*, `turbChannel_wallModel_ML`, `shooting_workflow_*`) generates a
  plain `#!/bin/bash` script with no PBS header.
- **Submitted with `qsub run.sh`**: `alcf4`, `turbChannel_srgnn`,
  `periodicHill_ensemble` emit PBS directives and `cd $PBS_O_WORKDIR`.
  `turbChannel_srgnn` hard-codes `#PBS -A <project_name>` -- `--proj_id` does
  not reach it, edit run.sh. Queue defaults in the `nrsrun_*` scripts vary
  (`debug`, `prod`, `lustre_scaling`); check they fit the job size.

The first step is OCCA kernel precompilation (`nekrs --build-only`), typically a
few minutes. Its cache depends on the `.par` (polynomial order, solver
settings) and the mesh, so rebuild after changing either; several run.sh
variants delete `.cache` unconditionally for this reason.

To run several prepared cases inside **one** batch job, call each run.sh from
its own directory with `PBS_O_WORKDIR` set to that directory (the scripts `cd`
to it) and stdin from `/dev/null` -- see the mpiexec gotcha in the
hpc-compute-node skill.
