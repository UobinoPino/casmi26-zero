"""Mirror the Kaggle datasets of one notebook version into their own master folder on the cluster,
reusing the files the existing master already holds instead of downloading them again (on /work,
whose quota is tight; on a node's scratch, whole datasets are downloaded as Kaggle serves them).

A notebook only sees the datasets attached to it, and its globs pick the first match: running it
offline against a master that also holds other datasets (or other versions of these) can make it
read different files. So each base notebook gets its own master (datasets/<owner>/<slug>/...),
sharing the competition folder with the old master. A file is reused (symlinked) from the old
master when the dataset's own manifest gives its SHA-256 and an old file with the same relative
path tail, size and hash exists; files over --big-gb without a manifest hash are reused on size and
path alone (and reported). Everything else is downloaded file by file, stopping before /work would
pass --limit-gb.

    uv run --group dev python -m casmi26.mirror --old /work/$USER/casmi-data --new /work/$USER/casmi-data-dg16 \
        dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets ...
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

HEX64 = re.compile(r"^[0-9a-f]{64}$")


def parse_listing(text: str) -> tuple[list[tuple[str, int]], str | None]:
    """`kaggle datasets files --csv` output -> ([(name, size)], next page token or None)."""
    token = None
    lines = []
    for line in text.splitlines():
        if line.startswith("Next Page Token"):
            token = line.split("=", 1)[1].strip()
        elif line.strip() and not line.startswith(("Uninstalled", "Installed", "Warning")):
            lines.append(line)
    rows = []
    for r in csv.DictReader(io.StringIO("\n".join(lines))):
        if r.get("name") and str(r.get("size", "")).strip().isdigit():
            rows.append((r["name"], int(r["size"])))
    return rows, token


def manifest_hashes(obj, prefix: str = "") -> dict[str, str]:
    """Every (path -> sha256) pair a manifest spells, whatever its layout: {"path": .., "sha256": ..}
    records, or {path: sha256} maps."""
    out: dict[str, str] = {}
    if isinstance(obj, dict):
        sha = next((v for k, v in obj.items() if "sha256" in k.lower() and isinstance(v, str) and HEX64.match(v)), None)
        path = next((v for k in ("path", "file", "name", "relpath") if isinstance(v := obj.get(k), str)), None)
        if sha and path:
            out[path] = sha
        for k, v in obj.items():
            if isinstance(v, str) and HEX64.match(v) and ("/" in k or "." in k):
                out[k] = v
            elif isinstance(v, (dict, list)):
                out.update(manifest_hashes(v, prefix))
    elif isinstance(obj, list):
        for v in obj:
            out.update(manifest_hashes(v, prefix))
    return out


def sha256(path: Path, n: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()


def old_index(old: Path) -> dict[tuple[str, int], list[Path]]:
    """(file name, size) -> files of the old master's datasets."""
    idx: dict[tuple[str, int], list[Path]] = {}
    for p in (old / "datasets").rglob("*"):
        if p.is_file() and not p.is_symlink():
            idx.setdefault((p.name, p.stat().st_size), []).append(p)
    return idx


def find_reusable(rel: str, size: int, idx, hashes: dict[str, str], big: int) -> tuple[Path | None, str]:
    cands = idx.get((Path(rel).name, size), [])
    if not cands:
        return None, "absent"
    tail = Path(rel).parts
    cands = sorted(cands, key=lambda p: -sum(a == b for a, b in zip(reversed(p.parts), reversed(tail))))
    want = next((h for k, h in hashes.items() if k == rel or k.endswith("/" + rel) or rel.endswith("/" + k)), None)
    if want:
        for c in cands:
            if sha256(c) == want:
                return c, "hash"
        return None, "hash differs"
    if size >= big:
        return cands[0], "size only"
    return None, "no hash"


def kaggle(*args: str) -> str:
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, check=False)
    if r.returncode:
        raise RuntimeError(f"kaggle {' '.join(args)}: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout


def list_files(ds: str) -> list[tuple[str, int]]:
    rows, token = [], None
    while True:
        out = kaggle("datasets", "files", ds, "--csv", "--page-size", "200", *(["--page-token", token] if token else []))
        page, token = parse_listing(out)
        rows += page
        if not token or not page:
            return rows


def download(ds: str, rel: str, dest: Path, tmp_root: Path) -> None:
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
        kaggle("datasets", "download", ds, "-f", rel, "-p", tmp, "--quiet")
        got = [p for p in Path(tmp).iterdir()]
        if len(got) != 1:
            raise RuntimeError(f"{ds}/{rel}: download gave {got}")
        g = got[0]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if g.name == Path(rel).name + ".zip" and zipfile.is_zipfile(g):
            with zipfile.ZipFile(g) as z:
                inner = [n for n in z.namelist() if not n.endswith("/")]
                if len(inner) != 1:
                    raise RuntimeError(f"{ds}/{rel}: zip holds {inner}")
                with z.open(inner[0]) as s, open(dest, "wb") as d:
                    shutil.copyfileobj(s, d)
        else:
            shutil.move(str(g), dest)


def used_gb(path: Path) -> float:
    r = subprocess.run(["du", "-s", "--block-size=1", str(path)], capture_output=True, text=True, check=False)
    try:
        return int(r.stdout.split()[0]) / 1e9
    except (IndexError, ValueError):
        return 0.0


def mirror(old: Path, new: Path, datasets: list[str], limit_gb: float, big_gb: float, plan_only: bool, log=print):
    (new / "datasets").mkdir(parents=True, exist_ok=True)
    if not (new / "competition").exists():
        (new / "competition").symlink_to(old / "competition")
    idx = old_index(old)
    tmp_root = new / ".tmp"
    on_work = str(new.resolve()).startswith("/work/")
    if on_work:      # /work has a per-user quota: count what we use there
        used = used_gb(Path("/work") / os.environ.get("USER", ""))
        log(f"/work in use: {used:.1f} GB (limit {limit_gb} GB)")
    else:            # a node's scratch: no quota, keep 10 GB of the disk free
        used = 0.0
        free = shutil.disk_usage(new).free / 1e9
        limit_gb = free - 10.0
        log(f"{new}: {free:.0f} GB free, downloading up to {limit_gb:.0f} GB")
    tot = {"reused": 0, "downloaded": 0, "to_download": 0}
    if not on_work and not plan_only:
        # a node's scratch has room: whole datasets, exactly as Kaggle serves them (single-file downloads
        # also break on some JSON files, whose content the Kaggle client mistakes for an error reply).
        # Where Kaggle refuses the whole download, file by file, skipping (and listing) files that fail.
        for ds in datasets:
            dest = new / "datasets" / ds
            mark = dest / ".whole"
            if mark.exists():
                log(f"have {ds}")
                continue
            shutil.rmtree(dest, ignore_errors=True)
            dest.mkdir(parents=True)
            log(f"get {ds} (whole)")
            try:
                kaggle("datasets", "download", ds, "-p", str(dest), "--unzip", "--quiet")
            except RuntimeError as e:
                log(f"   whole download refused ({str(e)[-120:]}): file by file")
                failed = []
                for rel, _size in list_files(ds):
                    try:
                        download(ds, rel, dest / rel, tmp_root)
                    except RuntimeError:
                        failed.append(rel)
                if failed:
                    log(f"   {len(failed)} files could not be downloaded: {failed[:20]}")
            size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
            tot["downloaded"] += size
            mark.touch()
            log(f"   {size / 1e9:.2f} GB")
        log(f"downloaded {tot['downloaded'] / 1e9:.2f} GB")
        return tot
    for ds in datasets:
        files = list_files(ds)
        dest = new / "datasets" / ds
        dest.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for rel, size in files:
            if rel.lower().endswith("manifest.json") and size < 5_000_000:
                p = dest / rel
                if not p.exists():
                    download(ds, rel, p, tmp_root)
                try:
                    hashes.update(manifest_hashes(json.loads(p.read_text())))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    pass
        log(f"== {ds}: {len(files)} files, {sum(s for _, s in files) / 1e9:.2f} GB, {len(hashes)} manifest hashes")
        for rel, size in files:
            p = dest / rel
            if p.exists() or p.is_symlink():
                continue
            src, why = find_reusable(rel, size, idx, hashes, int(big_gb * 1e9))
            if src is not None:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.symlink_to(src)
                tot["reused"] += size
                if why == "size only":
                    log(f"   reused on size and path only: {rel} <- {src}")
                continue
            tot["to_download"] += size
            if size > 200e6:
                log(f"   to download ({why}): {rel} {size / 1e9:.2f} GB")
            if plan_only:
                continue
            if used + size / 1e9 > limit_gb:
                log(f"   STOP: {rel} ({size / 1e9:.2f} GB) would pass the {limit_gb} GB limit")
                return tot
            download(ds, rel, p, tmp_root)
            used += size / 1e9
            tot["downloaded"] += size
        (dest / ".complete").touch()
    more = f", would download {tot['to_download'] / 1e9:.2f} GB" if plan_only else ""
    log(f"reused {tot['reused'] / 1e9:.2f} GB, downloaded {tot['downloaded'] / 1e9:.2f} GB{more}")
    return tot


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", required=True, help="existing master (its datasets/ are reused)")
    ap.add_argument("--new", required=True, help="the new master")
    ap.add_argument("--limit-gb", type=float, default=42.0)
    ap.add_argument("--big-gb", type=float, default=1.0, help="reuse files this large on size and path alone")
    ap.add_argument("--plan", action="store_true", help="only list and reuse, download nothing")
    ap.add_argument("datasets", nargs="+")
    a = ap.parse_args(argv)
    mirror(Path(a.old), Path(a.new), a.datasets, a.limit_gb, a.big_gb, a.plan)


if __name__ == "__main__":
    cli()
