"""Log results and push commits from a Kaggle notebook session (internet on).

Run the bootstrap cell first (kaggle/bootstrap_cell.py): it keeps the GitHub token in an
environment variable read through GIT_ASKPASS, never in a URL or .git/config, and clones the
repository to /tmp, which Kaggle does not save as notebook output.

    from casmi26.kaggle_git import log_result, commit_and_push
    log_result({"exp": "baseline", "mrr_gold": 0.41})
    commit_and_push("exp: baseline on gold")
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path

from casmi26.paths import run_type

DEFAULT_REPO = Path("/tmp/casmi26")


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{result.stderr.strip()}")
    return result.stdout.strip()


def log_result(
    record: dict, repo: Path = DEFAULT_REPO, file: str = "experiments/results.jsonl"
) -> Path:
    """Append one JSON line (with time, code commit and run type) to the results log."""
    path = Path(repo) / file
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "time": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "commit": _git(Path(repo), "rev-parse", "--short", "HEAD"),
        "run_type": run_type(),
        **record,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    return path


def commit_and_push(
    message: str,
    repo: Path = DEFAULT_REPO,
    paths: list[str] | None = None,
    allow_batch: bool = False,
) -> bool:
    """Stage, commit, rebase on the remote and push the current branch.

    Skipped in 'Save Version' runs (they replay every cell) unless allow_batch=True.
    """
    if run_type() == "Batch" and not allow_batch:
        print("Save Version / scoring run: skipping git push.")
        return False
    repo = Path(repo)
    _git(repo, "add", *(paths or ["-A"]))
    if not _git(repo, "diff", "--cached", "--name-only"):
        print("Nothing to commit.")
        return False
    branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    _git(repo, "commit", "-m", message)
    _git(repo, "pull", "--rebase", "origin", branch)
    _git(repo, "push", "origin", branch)
    print(f"Pushed to {branch}: {message}")
    return True
