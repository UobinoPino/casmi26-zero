"""The encoder E on Modal: the very `python -m casmi26.zero.encoder train` of the cluster, on a rented GPU.

What it reads   the bundle of cluster/zero_modal_pack.sh, put on the Modal volume VOLUME at /bundle: the encoder's
                data cache (cache/), the run of cluster/zero_enc.sh it is compared with (base/enc_fold.json), and,
                when they were packed, the substructure labels (subs/) and the split (folds/).
What it writes  the four files of a fold copy, as zero_ab.sh writes them on the cluster, in runs/enc-NAME of the same
                volume: enc_fold.pt, enc_fold.json, panel_pred_fold.npz, panel_ranks_fold.csv, and fold.log. Brought
                home into $CASMI_RESULTS/zero/enc-NAME, every tool of the cluster reads them as one of its own runs
                (the ZAB table, ZENC_RUN=NAME bash cluster/zero_bench.sh).
How long        as many steps as the base run made (its enc_fold.json says how many), whatever the GPU: a faster GPU
                gives the same training sooner, so the run is compared with the base run at equal work. --steps N or
                --minutes M (0 steps) decide otherwise.
Where           the code is this repository's src/, added to the container as it starts (a change of the code needs no
                new image); the image is built once, with the versions of the cluster's environment.

    modal run -e ENV cloud/modal_enc.py::rehearse [--args "..."]       # a minute: the image, the GPU, the bundle
    modal run --detach -e ENV cloud/modal_enc.py --name NAME --args "--unfold 4"
    modal volume get -e ENV casmi-enc runs/enc-NAME .                   # the results, to bring home

The run is spawned: `modal run --detach` returns at once and the training goes on in Modal's cloud, whatever happens to
the laptop's terminal or its connection (a training the laptop waited for was cancelled when its connection dropped).
Its log: modal app logs -e ENV APP_ID (modal app list -e ENV); its curves: python cloud/watch.py NAME. --wait keeps
the terminal attached to the run as before (and the run then dies with the connection).
A run cut short (its container cancelled, its time out) keeps on the volume its best checkpoint and its curves:
    modal run --detach -e ENV cloud/modal_enc.py --name NAME --finish --args "...the run's own..."
scores that checkpoint as the end of a run does (the margin, the panel, enc_fold.json, zab.txt), in a few minutes.

While it trains   runs/enc-NAME/metrics.csv on the volume grows a row at every log line and every evaluation (the
                  volume is committed every minute): python cloud/watch.py NAME draws it on the laptop. The run stops
                  early, keeping its best checkpoint and scoring the panel with it, when the Modal dict CONTROL says
                  "stop" under its name (python cloud/watch.py NAME --stop), or on --patience in its --args.
DreaMS            --args "--body dreams --dreams BUNDLE/dreams/dreams_ssl.pt ...": DreaMS's pretrained transformer
                  fine-tuned with our heads (casmi26.zero.encoder, --body dreams); the bundle then holds
                  dreams/dreams_ssl.pt (python -m casmi26.zero.dreams convert, on the cluster).

In --args the word BUNDLE stands for the bundle's folder in the container: --subs BUNDLE/subs, --folds BUNDLE/folds.
The GPU is the line GPU below (Modal reads it when the file is loaded, so it is a line of the file, not an option).
"""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

APP = "casmi-enc"
VOLUME = "casmi-enc"
CONTROL = "casmi-ctl"             # a Modal dict: CONTROL[NAME] = "stop" stops the run NAME (python cloud/watch.py NAME --stop)
POLL, COMMIT_EVERY = 20.0, 60.0   # seconds: how often the dict is read, how often the volume is committed while a run trains
GPU = "A100-40GB"                 # or "L4" (the cluster's), "L40S", "A100-80GB", "H100"
CPUS, MEMORY_MB, WORKERS = 16, 65536, 12
PRICE_PER_HOUR = {"T4": 0.54, "L4": 0.74, "L40S": 1.99, "A100-40GB": 2.19, "A100-80GB": 2.69, "H100": 4.29}
# the GPU alone, in dollars an hour, as Modal's page gave them on 2026-12-07; the cores and the memory are billed on top

ROOT = Path(__file__).resolve().parent.parent      # the repository (on the laptop: where `modal run` is called from)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.10.0", "numpy==2.5.5", "pandas==3.1.1", "pyarrow", "rdkit==2026.3.3")
    .env({"PYTHONPATH": "/root/src", "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "2"})
    .add_local_dir(ROOT / "src", remote_path="/root/src")
)
volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
app = modal.App(APP, image=image)

VOL = Path("/vol")
LOCAL = Path("/tmp/bundle")                       # the bundle copied to the container's own disk: memory maps read it fast


def _bundle() -> dict:
    """The bundle copied to the container's disk, checked; what it holds."""
    src = VOL / "bundle"
    if not (src / "cache" / "meta.json").exists():
        raise SystemExit(f"MODAL FAILED: no bundle on the volume {VOLUME} (no bundle/cache/meta.json): "
                         f"modal volume put -e ENV {VOLUME} ./modal-bundle /bundle")
    t0 = time.time()
    if not (LOCAL / "cache" / "meta.json").exists():
        shutil.copytree(src, LOCAL, dirs_exist_ok=True)
    size = sum(f.stat().st_size for f in LOCAL.rglob("*") if f.is_file())
    base = LOCAL / "base" / "enc_fold.json"
    have = {name: (LOCAL / name).exists() for name in ("subs", "folds")}
    print(f"bundle: {size / 2**30:.2f} GB copied to the container's disk in {time.time() - t0:.0f} s; "
          + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in have.items()) + f", base run {'yes' if base.exists() else 'no'}", flush=True)
    return {**have, "base": json.loads(base.read_text()) if base.exists() else None}


def _command(out: Path, args: str, minutes: float, steps: int, eval_minutes: float, select: int, stop_file: Path | None = None) -> list[str]:
    extra = shlex.split(args.replace("BUNDLE", str(LOCAL)))
    return [sys.executable, "-m", "casmi26.zero.encoder", "train", "--cache", str(LOCAL / "cache"), "--out", str(out),
            "--copy", "fold", "--minutes", f"{minutes:g}", "--steps", str(steps), "--workers", str(WORKERS),
            "--eval-minutes", f"{eval_minutes:g}", "--select", str(select), *(["--stop-file", str(stop_file)] if stop_file else []), *extra]


class _Watch:
    """While the run trains: the volume committed every `commit` seconds (so that metrics.csv can be read from the
    laptop), and the dict CONTROL read every `poll` seconds; "stop" under the run's name makes `stop_file`, which the
    training reads at its next log line."""

    def __init__(self, name: str, stop_file: Path):
        self.name, self.stop_file, self.commit, self.poll = name, stop_file, COMMIT_EVERY, POLL
        self.done = threading.Event()
        try:
            self.ctl = modal.Dict.from_name(CONTROL, create_if_missing=True)
            self.ctl.pop(name, None)                           # a stop left from an earlier run of this name
        except Exception as e:                                 # no dict: the run trains, it cannot be stopped from outside
            print(f"MODAL warning: the dict {CONTROL} cannot be read ({type(e).__name__}): this run can only stop on its time or --patience", flush=True)
            self.ctl = None
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        last_commit = time.time()
        while not self.done.wait(self.poll):
            if self.ctl is not None and not self.stop_file.exists():
                try:
                    if self.ctl.get(self.name) == "stop":
                        self.stop_file.write_text("asked from the laptop\n")
                        print(f"MODAL stop asked for {self.name}: the training ends at its next log line, with its best checkpoint", flush=True)
                except Exception:
                    pass
            if time.time() - last_commit >= self.commit:
                try:
                    volume.commit()
                except Exception:
                    pass
                last_commit = time.time()

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.thread.join(timeout=5)
        if self.ctl is not None:
            try:
                self.ctl.pop(self.name, None)
            except Exception:
                pass


def _run(cmd: list[str], log: Path | None) -> int:
    """The command, its every line in Modal's log and in `log` (on the volume)."""
    print("$ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    sink = log.open("a") if log else None
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="", flush=True)
        if sink:
            sink.write(line)
            sink.flush()
    rc = proc.wait()
    if sink:
        sink.close()
    return rc


def _gpu() -> str:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("MODAL FAILED: torch sees no GPU in the container")
    p = torch.cuda.get_device_properties(0)
    return f"{p.name}, {p.total_memory / 2**30:.0f} GB, torch {torch.__version__}"


def table(base: dict | None, res: dict, name: str) -> list[str]:
    """The ZAB lines of cluster/zero_ab.sh for this run next to the base run."""
    roles = ("gold", "silver", "bronze", "every")
    out = ["ZAB the panel, never trained on: answer first / MRR@25 / in the first 25 (the score `both`)",
           f"ZAB {'run':10} {'steps':>8} {'chosen':>8} {'margin':>7} | " + " | ".join(f"{r:^17}" for r in roles)]
    every = {}
    for who, r in (("base", base), (name, res)):
        if not r:
            out.append(f"ZAB {who:10} no result")
            continue
        panel = r.get("panel") or {}
        cells = []
        for role in roles:
            d = (panel.get(role) or {}).get("both_all")
            cells.append(f"{d['top1']:.3f} {d['mrr25']:.3f} {d['hit25']:.3f}" if d else f"{'-':^17}")
        every[who] = (panel.get("every") or {}).get("both_all")
        out.append(f"ZAB {who:10} {r.get('steps', 0):>8,} {r.get('best_step', 0):>8,} {r.get('best_score', 0):>7.4f} | " + " | ".join(cells))
    a, b = every.get("base"), every.get(name)
    if a and b:
        out.append(f"ZAB {name:10} against the base run, every panel molecule: MRR@25 {b['mrr25'] - a['mrr25']:+.4f}, "
                   f"first {b['top1'] - a['top1']:+.4f}, in the first 25 {b['hit25'] - a['hit25']:+.4f}")
    return out


@app.function(gpu=GPU, cpu=CPUS, memory=MEMORY_MB, timeout=3600, volumes={str(VOL): volume})
def rehearse(args: str = "") -> dict:
    """A minute of training with the run's arguments, into the container's own disk: what breaks, breaks now, and the
    speed says how long the real run will take."""
    print(f"GPU: {_gpu()}", flush=True)
    try:
        shm = shutil.disk_usage("/dev/shm").total / 2**30
        print(f"/dev/shm: {shm:.1f} GB (the data loader's workers pass their batches through it)", flush=True)
    except OSError:
        print("/dev/shm: none (the data loader's workers may fail: --args \"--workers 0\" then)", flush=True)
    have = _bundle()
    out = Path("/tmp/rehearsal")
    rc = _run(_command(out, args, 1.0, 0, 0.4, 300), None)
    if rc:
        raise SystemExit(f"MODAL FAILED: the rehearsal (exit {rc}): nothing was trained")
    res = json.loads((out / "enc_fold.json").read_text())
    rate = res["steps"] / max(res["minutes"], 1e-6)               # steps a minute, the first minute's (warm-up included)
    base = have["base"]
    if base:
        need = base["steps"] / rate
        cost = need / 60 * PRICE_PER_HOUR.get(GPU, 0.0)
        print(f"MODAL rehearsal: {res['steps']} steps in {res['minutes']:.1f} min, {rate:.0f} steps a minute on {GPU}. The base run made "
              f"{base['steps']:,} steps: at this speed about {need:.0f} minutes, about ${cost:.2f} of GPU (the first minute is the slowest: "
              "it is less)", flush=True)
    else:
        print(f"MODAL rehearsal: {res['steps']} steps in {res['minutes']:.1f} min; no base/enc_fold.json in the bundle: say --steps or --minutes", flush=True)
    return {"steps": res["steps"], "rate": rate}


@app.function(gpu=GPU, cpu=CPUS, memory=MEMORY_MB, timeout=23 * 3600, volumes={str(VOL): volume})
def train(name: str, args: str = "", minutes: float = 0.0, steps: int = 0, eval_minutes: float = 8.0, select: int = 1500,
          again: bool = False) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_]+", name) or name == "base":
        raise SystemExit(f"MODAL FAILED: {name!r} is not a run name (letters, digits, _; not base)")
    run = VOL / "runs" / f"enc-{name}"
    if (run / "enc_fold.json").exists() and not again:
        raise SystemExit(f"MODAL FAILED: runs/enc-{name} is already whole on the volume (--again to train it once more)")
    print(f"GPU: {_gpu()}", flush=True)
    have = _bundle()
    base = have["base"]
    if not steps and not minutes:
        if not base:
            raise SystemExit("MODAL FAILED: no base/enc_fold.json in the bundle to take the steps from: say --steps or --minutes")
        steps = int(base["steps"])
        print(f"as many steps as the base run: {steps:,}", flush=True)
    if run.exists():
        shutil.rmtree(run)
    run.mkdir(parents=True)
    (run / "modal.json").write_text(json.dumps({"name": name, "args": args, "gpu": GPU, "steps": steps, "minutes": minutes,
                                                "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    volume.commit()
    stop_file = Path("/tmp") / f"stop-{name}"
    stop_file.unlink(missing_ok=True)
    with _Watch(name, stop_file):
        rc = _run(_command(run, args, minutes, steps, eval_minutes, select, stop_file), run / "fold.log")
    volume.commit()
    if rc:
        raise SystemExit(f"MODAL FAILED: the training (exit {rc}); its log is runs/enc-{name}/fold.log on the volume")
    res = json.loads((run / "enc_fold.json").read_text())
    lines = table(base, res, name)
    (run / "zab.txt").write_text("\n".join(lines) + "\n")
    volume.commit()
    for line in lines:
        print(line, flush=True)
    why = {"asked": ", stopped from the laptop", "patience": ", stopped on --patience"}.get(res.get("stopped"), "")
    print(f"MODAL done: runs/enc-{name} on the volume {VOLUME} ({res['steps']:,} steps in {res['minutes']:.0f} minutes{why}; "
          f"best checkpoint at step {res.get('best_step', 0):,})", flush=True)
    return {"name": name, "steps": res["steps"], "minutes": res["minutes"], "best_score": res.get("best_score")}


@app.function(gpu=GPU, cpu=CPUS, memory=MEMORY_MB, timeout=3600, volumes={str(VOL): volume})
def finish_run(name: str, args: str = "", select: int = 1500) -> dict:
    """A run cut short: its best checkpoint (runs/enc-NAME/enc_fold.pt) scored as the end of the run, nothing trained."""
    if not re.fullmatch(r"[A-Za-z0-9_]+", name) or name == "base":
        raise SystemExit(f"MODAL FAILED: {name!r} is not a run name (letters, digits, _; not base)")
    run = VOL / "runs" / f"enc-{name}"
    if (run / "enc_fold.json").exists():
        raise SystemExit(f"MODAL FAILED: runs/enc-{name} is already whole on the volume: nothing to finish")
    if not (run / "enc_fold.pt").exists():
        raise SystemExit(f"MODAL FAILED: runs/enc-{name} has no checkpoint (enc_fold.pt): the run never reached its first evaluation")
    print(f"GPU: {_gpu()}", flush=True)
    have = _bundle()
    rc = _run(_command(run, args, 0.0, 0, 8.0, select) + ["--finish"], run / "fold.log")
    volume.commit()
    if rc:
        raise SystemExit(f"MODAL FAILED: the scoring (exit {rc}); its log is runs/enc-{name}/fold.log on the volume")
    res = json.loads((run / "enc_fold.json").read_text())
    lines = table(have["base"], res, name)
    (run / "zab.txt").write_text("\n".join(lines) + "\n")
    volume.commit()
    for line in lines:
        print(line, flush=True)
    print(f"MODAL done: runs/enc-{name} finished from its checkpoint of step {res.get('best_step', 0):,}", flush=True)
    return {"name": name, "best_step": res.get("best_step"), "best_score": res.get("best_score")}


@app.local_entrypoint()
def main(name: str, args: str = "", minutes: float = 0.0, steps: int = 0, eval_minutes: float = 8.0, again: bool = False,
         wait: bool = False, finish: bool = False):
    fn, call_args = (finish_run, (name, args, 1500)) if finish else (train, (name, args, minutes, steps, eval_minutes, 1500, again))
    if wait:                                       # attached: the run lives as long as this terminal's connection
        print(fn.remote(*call_args))
        return
    call = fn.spawn(*call_args)
    print(f"MODAL spawned: {name} {'is finished' if finish else 'trains'} in Modal's cloud (call {call.object_id}); this terminal may be closed. Its curves: "
          f"python cloud/watch.py {name}; its log: modal app logs -e ENV APP_ID (modal app list -e ENV); its results, at the "
          f"end: runs/enc-{name}/ on the volume {VOLUME} (zab.txt, fold.log)", flush=True)
