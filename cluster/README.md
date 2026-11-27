# Running on the PoliMi students cluster

Everything heavy runs as a PBS job; the login node only receives code pushes, submits jobs and copies files.
`cluster/env.sh` fixes the layout:

| Where | What |
| --- | --- |
| `/work/$USER/casmi26` | this repository, pushed from the laptop over ssh (`git push cluster master`) |
| `/work/$USER/casmi-data` | master copy of the data: `competition/` and `datasets/<owner>/<slug>/` |
| `/work/$USER/casmi-results` | job scripts, logs and every output that must outlive the job |
| `/scratch_local/$USER/casmi` | each node's fast copy of the data, its Python environment and temporary files (wiped after 30 days) |

Limits per user: CPU queue 4 jobs at once, each <= 28 cores and <= 48 h; GPU queue 1 job at a time,
<= 2 L4 and <= 112 cores, <= 16 h. `nvidia-smi` fails on both GPU nodes (driver/library mismatch),
but CUDA works: PyTorch sees the L4s.

## One-time setup

1. From the laptop (WSL), give the cluster your Kaggle credentials. The script finds them wherever
   the Kaggle CLI does (`KAGGLE_API_TOKEN`, `~/.kaggle/access_token`, `credentials.json`,
   `kaggle.json`) and copies them over ssh into `~/.kaggle` on the cluster, mode 600, without printing them:
   ```bash
   bash cluster/send_kaggle_token.sh
   ```
2. From the laptop, make the cluster a git remote and push the code to it over the same ssh you
   log in with (no GitHub credentials on the cluster; the cluster copy updates its files on every push):
   ```bash
   ssh cluster 'git init -q -b master /work/$USER/casmi26 && git -C /work/$USER/casmi26 config receive.denyCurrentBranch updateInstead'
   git remote add cluster cluster:/work/$USER/casmi26 && git push cluster master
   ```
   Afterwards, `git push cluster master` sends every new commit. Jobs write their outputs to
   `/work/$USER/casmi-results`, never into the repository, so a push never collides with them.
3. See what the data will cost before downloading it (a small job, on the login node):
   ```bash
   cd /work/$USER/casmi26 && bash cluster/submit.sh --name fetchlist --cpus 2 --hours 1 --no-stage -- bash cluster/fetch_data.sh list
   ```
4. Download it: the competition files (then the split, below) and, in a parallel job, every dataset
   E006 attaches (already present ones are skipped; it stops before passing 42 GB on /work):
   ```bash
   bash cluster/submit.sh --name fetchcomp --cpus 4 --hours 2 --no-stage -- bash cluster/fetch_data.sh competition
   bash cluster/submit.sh --name fetchsets --cpus 4 --hours 8 --no-stage -- bash cluster/fetch_data.sh datasets
   ```

## Running something

```bash
bash cluster/submit.sh [--gpus N] [--cpus N] [--hours H] [--mem GB] [--name NAME] [--no-stage] [--wait] -- <command ...>
qstat -u $USER                                   # follow
tail -f /work/$USER/casmi-results/logs/<name>.*.log  # the log, written as the job runs
```

Each job copies what changed in the master data to its node, builds that node's environment from
`uv.lock` (fast after the first time), points `data/` at the node's copy and runs the command from
the repository. GPU commands add their extra packages with `uv run --with torch ...`.

## The split (week 1)

```bash
bash cluster/submit.sh --name splitk --cpus 28 --hours 2 --no-stage -- uv run casmi26-splitk --data /work/$USER/casmi-data/competition --procs 28 --out /work/$USER/casmi-results/splits
```

It writes `splitk_eval.csv` and `splitk_manifest.json` (copy them to the laptop with
`scp cluster:/work/$USER/casmi-results/splits/splitk_{eval.csv,manifest.json} splits/` and commit
them there) and the full `splitk_assignment.parquet` (not committed).

## Week 1 gate: E006 from our side

`cluster/kaggle_nb.sh` runs the E006 notebook (public 0.440) on a GPU node, unchanged except for
its paths (`src/casmi26/kagglenb.py`): first on the visible test (`smoke`, the notebook's own
12-molecule run, which must match Kaggle's output), then on offline tests built from out-of-fold
gold molecules (`gold:c1`: their query spectra hidden; `gold:c2`: all their spectra hidden), each
scored list by list at the end. Outputs: `/work/$USER/casmi-results/runs/e006-<run>/`.

```bash
bash cluster/submit.sh --name e006 --gpus 1 --cpus 16 --mem 96 --hours 16 --no-stage -- bash cluster/kaggle_nb.sh smoke gold:c1 gold:c2
```

On the laptop, compare the smoke run with Kaggle's output of the same notebook:

```bash
scp -r cluster:/work/$USER/casmi-results/runs/e006-smoke kout-cluster-e006-smoke
uv run python -m casmi26.kagglenb compare kout-casmi26-e006 kout-cluster-e006-smoke
```
