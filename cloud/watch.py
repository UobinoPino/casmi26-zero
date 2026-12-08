"""The curves of a run on Modal, while it trains, on the laptop; and the way to stop it.

    python cloud/watch.py NAME                 # every minute: a line here, and the page ~/casmi-modal/watch-NAME.html
    python cloud/watch.py NAME --once          # once
    python cloud/watch.py NAME --stop          # the run ends at its next log line, with its best checkpoint
    python cloud/watch.py NAME --file metrics.csv   # a metrics.csv already on the disk (a run brought home, the cluster's)

It reads runs/enc-NAME/metrics.csv of the volume (cloud/modal_enc.py; casmi26.zero.encoder writes it: a `train` row
at every log line, an `eval` row at every evaluation) with `modal volume get`, and draws two things: the training
loss, and the MRR@25 of the margin (molecules it never trains on: the checkpoint is chosen on it) next to the same on
training molecules (--train-eval N of the run). The page reloads itself every minute.

What to read: the run learns while the margin's MRR rises. When the training molecules' MRR keeps rising and the
margin's has not beaten its best for several evaluations, the model is learning the training molecules and not
spectra: that is overfitting, and nothing after it will be chosen (the checkpoint is the margin's best). The verdict
line says which of the three it sees; --stop ends the run then (the time not trained is not paid).
"""

from __future__ import annotations

import argparse
import csv
import html
import io
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

VOLUME = "casmi-enc"
CONTROL = "casmi-ctl"      # cloud/modal_enc.py's dict
STALE = 3                  # evaluations without a better margin before the verdict says so


def fetch(name: str, env: str) -> str | None:
    """metrics.csv of the run, as text; None while there is none."""
    path = f"runs/enc-{name}/metrics.csv"
    got = subprocess.run(["modal", "volume", "get", "-e", env, VOLUME, path, "-"], capture_output=True, text=True)
    if got.returncode == 0 and got.stdout.startswith("kind,"):
        return got.stdout
    with tempfile.TemporaryDirectory() as tmp:                  # the older way: into a folder of its own
        got = subprocess.run(["modal", "volume", "get", "-e", env, VOLUME, path, tmp], capture_output=True, text=True)
        f = Path(tmp) / "metrics.csv"
        return f.read_text() if got.returncode == 0 and f.exists() else None


def parse(text: str) -> tuple[list[dict], list[dict]]:
    num = lambda v: float(v) if v not in ("", None) else None  # noqa: E731
    train, evals = [], []
    for r in csv.DictReader(io.StringIO(text)):
        row = {k: (r[k] if k == "kind" else num(r[k])) for k in r}
        (train if r["kind"] == "train" else evals).append(row)
    return train, evals


def verdict(evals: list[dict]) -> tuple[str, str]:
    """(state, sentence): learning, flat, overfitting, or waiting."""
    pts = [e for e in evals if e.get("margin") is not None]
    if len(pts) < 2:
        return "waiting", "Not enough evaluations yet to say anything (one every --eval-minutes)."
    best_i = max(range(len(pts)), key=lambda i: pts[i]["margin"])
    best, last = pts[best_i], pts[-1]
    since = len(pts) - 1 - best_i
    head = f"best margin {best['margin']:.4f} at step {best['step']:,.0f}; {since} evaluation{'s' if since != 1 else ''} since."
    if since < STALE:
        return "learning", f"Learning: {head} Let it run."
    t_best, t_last = best.get("train"), last.get("train")
    if t_best is not None and t_last is not None and t_last - t_best > 0.01:
        return ("overfitting", f"Overfitting: {head} The training molecules went from {t_best:.4f} to {t_last:.4f} while the margin "
                f"is at {last['margin']:.4f}. Nothing after step {best['step']:,.0f} will be chosen: stop it (--stop).")
    return "flat", (f"Flat: {head} The margin no longer improves" + ("" if t_last is None else " and neither do the training molecules")
                    + ". More time buys little: stop it unless the learning rate is still high.")


def _svg(series: list[tuple[str, str, list[tuple[float, float]]]], title: str, best: tuple[float, float] | None = None,
         w: int = 760, h: int = 260) -> str:
    pts = [p for _, _, s in series for p in s]
    if not pts:
        return f"<p class='muted'>{html.escape(title)}: nothing yet.</p>"
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
    if x1 == x0:
        x1 = x0 + 1
    pad = (y1 - y0) * 0.08 or 0.01
    y0, y1 = y0 - pad, y1 + pad
    L, R, T, B = 56, 120, 16, 30
    X = lambda x: L + (x - x0) / (x1 - x0) * (w - L - R)  # noqa: E731
    Y = lambda y: T + (y1 - y) / (y1 - y0) * (h - T - B)  # noqa: E731
    out = [f"<svg viewBox='0 0 {w} {h}' role='img' aria-label='{html.escape(title)}'>"]
    for i in range(5):
        v = y0 + (y1 - y0) * i / 4
        out.append(f"<line x1='{L}' x2='{w - R}' y1='{Y(v):.1f}' y2='{Y(v):.1f}' class='grid'/>"
                   f"<text x='{L - 6}' y='{Y(v) + 4:.1f}' class='tick' text-anchor='end'>{v:.3f}</text>")
    for i in range(5):
        v = x0 + (x1 - x0) * i / 4
        out.append(f"<text x='{X(v):.1f}' y='{h - 8}' class='tick' text-anchor='middle'>{v:,.0f}</text>")
    for label, color, s in series:
        if not s:
            continue
        d = " ".join(f"{'M' if j == 0 else 'L'}{X(x):.1f},{Y(y):.1f}" for j, (x, y) in enumerate(s))
        out.append(f"<path d='{d}' fill='none' stroke='{color}' stroke-width='2'/>")
        if len(s) <= 60:
            out += [f"<circle cx='{X(x):.1f}' cy='{Y(y):.1f}' r='3' fill='{color}'><title>step {x:,.0f}: {y:.4f}</title></circle>" for x, y in s]
        lx, ly = s[-1]
        out.append(f"<text x='{X(lx) + 8:.1f}' y='{Y(ly) + 4:.1f}' class='lab'>{html.escape(label)} {ly:.3f}</text>")
    if best:
        out.append(f"<line x1='{X(best[0]):.1f}' x2='{X(best[0]):.1f}' y1='{T}' y2='{h - B}' class='best'/>"
                   f"<text x='{X(best[0]) + 4:.1f}' y='{T + 10}' class='tick'>best, step {best[0]:,.0f}</text>")
    out.append("</svg>")
    return "".join(out)


def page(name: str, train: list[dict], evals: list[dict], when: str) -> str:
    state, sentence = verdict(evals)
    loss = [(r["step"], r["loss"]) for r in train if r.get("loss") is not None]
    margin = [(e["step"], e["margin"]) for e in evals if e.get("margin") is not None]
    tr = [(e["step"], e["train"]) for e in evals if e.get("train") is not None]
    best = max(margin, key=lambda p: p[1]) if margin else None
    last = train[-1] if train else {}
    facts = (f"step {last.get('step', 0):,.0f} · {last.get('minutes', 0):.0f} min · lr {last.get('lr') or 0:.2e}" if train else "no step yet")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="60">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Run {html.escape(name)}</title>
<style>
:root{{--bg:#fbfaf7;--fg:#1f2328;--muted:#6b6f76;--grid:#e6e3dc;--val:#1f6feb;--trn:#c2410c;--loss:#57606a;--ok:#1a7f37;--warn:#9a6700;--bad:#cf222e}}
@media (prefers-color-scheme: dark){{:root{{--bg:#16181c;--fg:#e6e6e6;--muted:#9aa0a6;--grid:#2d3139;--val:#6ea8fe;--trn:#f0883e;--loss:#adb5bd;--ok:#3fb950;--warn:#d29922;--bad:#f85149}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0;padding:20px 16px;max-width:820px;margin:auto}}
h1{{font-size:20px;margin:0 0 4px}} .muted{{color:var(--muted)}} svg{{width:100%;height:auto;display:block;margin:6px 0 18px}}
.grid{{stroke:var(--grid)}} .tick{{fill:var(--muted);font-size:11px}} .lab{{fill:var(--fg);font-size:12px}} .best{{stroke:var(--muted);stroke-dasharray:4 4}}
.v{{padding:10px 14px;border-radius:8px;border-left:4px solid var(--muted);background:color-mix(in srgb,var(--fg) 5%,transparent);margin:12px 0 18px}}
.learning{{border-color:var(--ok)}} .flat{{border-color:var(--warn)}} .overfitting{{border-color:var(--bad)}}
.key span{{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 12px;vertical-align:middle}}
code{{font-size:13px}}
</style></head><body>
<h1>Run {html.escape(name)}</h1><div class="muted">{html.escape(facts)} · read {html.escape(when)} · reloads every minute</div>
<div class="v {state}"><b>{state.capitalize()}.</b> {html.escape(sentence.split(': ', 1)[-1] if ': ' in sentence else sentence)}</div>
<h2 style="font-size:16px;margin:0">MRR@25: margin (never trained on) and training molecules</h2>
<div class="key muted"><span style="background:var(--val)"></span>margin, validation<span style="background:var(--trn)"></span>training molecules</div>
{_svg([("margin", "var(--val)", margin), ("train", "var(--trn)", tr)], "MRR@25 by step", best)}
<h2 style="font-size:16px;margin:0">Training loss</h2>
{_svg([("loss", "var(--loss)", loss)], "training loss by step")}
<p class="muted">The checkpoint kept is the margin's best. Stop the run: <code>python cloud/watch.py {html.escape(name)} --stop</code></p>
</body></html>"""


def line(name: str, train: list[dict], evals: list[dict]) -> str:
    last = train[-1] if train else {}
    ev = [e for e in evals if e.get("margin") is not None]
    cell = ""
    if ev:
        b = max(ev, key=lambda e: e["margin"])
        e = ev[-1]
        cell = f" | margin {e['margin']:.4f} (best {b['margin']:.4f} at {b['step']:,.0f})" + (f" | train {e['train']:.4f}" if e.get("train") is not None else "")
    return (f"[{time.strftime('%H:%M:%S')}] {name}: step {last.get('step', 0):,.0f}, {last.get('minutes', 0):.0f} min, "
            f"loss {last.get('loss') or 0:.3f}{cell} | {verdict(evals)[1]}")


def stop(name: str, env: str) -> None:
    os.environ["MODAL_ENVIRONMENT"] = env                    # the run's environment, before modal reads its settings
    import modal

    try:
        d = modal.Dict.from_name(CONTROL, environment_name=env, create_if_missing=True)
    except TypeError:
        d = modal.Dict.from_name(CONTROL, create_if_missing=True)
    d[name] = "stop"
    print(f"asked: {name} stops at its next log line (within a minute), keeps its best checkpoint and scores the panel with it; "
          f"the terminal of `modal run` (or the app's page on modal.com) shows the end")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--env", default="casmi26")
    ap.add_argument("--every", type=float, default=60.0, help="seconds between two reads")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--stop", action="store_true", help="ask the run to stop")
    ap.add_argument("--file", default=None, help="a metrics.csv on the disk instead of the volume's")
    ap.add_argument("--page", default=None, help="where the page goes (default ~/casmi-modal/watch-NAME.html)")
    a = ap.parse_args(argv)
    if a.stop:
        stop(a.name, a.env)
        return 0
    out = Path(a.page or Path.home() / "casmi-modal" / f"watch-{a.name}.html").expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    said = False
    while True:
        text = Path(a.file).read_text() if a.file else fetch(a.name, a.env)
        if text is None:
            print(f"[{time.strftime('%H:%M:%S')}] {a.name}: no metrics.csv on the volume yet (the run writes it as it starts)", flush=True)
        else:
            train, evals = parse(text)
            out.write_text(page(a.name, train, evals, time.strftime("%H:%M:%S")))
            print(line(a.name, train, evals), flush=True)
            if not said:
                print(f"the page: {out}  (in WSL: explorer.exe \"$(wslpath -w {out})\")", flush=True)
                said = True
        if a.once or a.file:
            return 0
        time.sleep(max(5.0, a.every))


if __name__ == "__main__":
    sys.exit(main())
