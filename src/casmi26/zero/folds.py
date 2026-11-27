"""Split Z: who is judged and who may train on what in the new pipeline.

Everything is decided per molecule = wide key (casmi26.zero.keys), so twins never sit on both sides.

The panel is the set of training molecules that are ever judged offline:
  gold    every molecule with spectra in enveda-np-examples (the test's instrument, real natural products)
  silver  every other molecule that only Enveda measured (no public library holds it) and whose structure looks like a
          natural product (RDKit NP-likeness > 0): the test's instrument, structures PubChem mostly lists and COCONUT
          does not (September: 1,900 structures, 95% in PubChem, 0.2% in COCONUT)
  bronze  natural products of the public libraries (COCONUT lists them, no Enveda spectra), --bronze N of them drawn
          by a stable hash (the draw of split K3): other instruments, the right chemistry, enough ranker groups
Every base model has two copies. The `fold` copy trains on role `train` only: never on a panel molecule and never on
its margin (every other molecule with Morgan r=2 / 2048-bit Tanimoto >= --margin to a panel molecule), so one training
is honest for the whole panel and its scores there are out of fold. The `all` copy trains on everything: Kaggle only.
The rankers are cross-validated over the panel: panel molecules linked at Tanimoto >= --margin form a group and a group
gets one fold (crc32 of its smallest wide key % 5). Fold -1 is the sealed part, read once before the finals: the groups
an earlier split sealed (--prev DIR with its splitk_eval.csv), then groups in hash order until --sealed-gold molecules,
--sealed-silver and --sealed-bronze shares are reached.

Written to OUT:
  molecules.parquet  every training structure (inchikey14): smiles, n_spec, libs, metric_key, wide_key, mol (its
                     molecule id = wide key), parent, canon (the form the metric compares: fingerprints and model
                     targets come from it), formula, mass, np_score, in_coconut, role, fold, group, trainable (the
                     `fold` copy may train on it)
  panel.csv          one row per panel molecule: mol, role, fold, group, query_lib (the library whose spectra play the
                     query), n_query, structures, in_coconut, np_score, formula, mass, smiles
  margin_keys.txt    inchikey14 of the margin
  manifest.json      parameters, counts, the checks of `check`

    uv run python -m casmi26.zero.folds build --data data --coconut coconut.csv --out OUT [--prev splits-k3] [--procs 28]
    uv run python -m casmi26.zero.folds check --out OUT [--sample 400] [--procs 28]
    uv run python -m casmi26.zero.folds summary --out OUT
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26.data import TRAIN, load_meta
from casmi26.zero import keys as zkeys

GOLD_LIB = "enveda-np-examples"
ENVEDA_LIBS = ("enveda-np-examples", "enveda-180")
PANEL_ROLES = ("gold", "silver", "bronze")
BRONZE_SALT = "k3-bronze-v1"  # split K3's draw, so the two bronze sets mostly coincide
SEAL_SALT = "zero-seal-v1"
FOLDS = 5
NOT_PANEL = -2  # fold of a structure that is not in the panel


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


def _crc(text: str) -> int:
    return zlib.crc32(text.encode())


# ---- training structures ------------------------------------------------------------------------
def structures(train_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per training structure: inchikey14, smiles, n_spec, libs; spectra per structure and library)."""
    meta = load_meta(train_path, ["inchikey14", "normalized_smiles", "smiles", "ingest_lib"])
    smi = meta["normalized_smiles"] if "normalized_smiles" in meta else meta["smiles"]
    if "normalized_smiles" in meta and "smiles" in meta:
        smi = smi.astype(object).where(smi.notna(), meta["smiles"].astype(object))
    df = pd.DataFrame({
        "inchikey14": meta["inchikey14"].astype(object).to_numpy(),
        "smiles": np.asarray(smi, dtype=object),
        "lib": meta["ingest_lib"].astype(object).to_numpy(),
    }).dropna(subset=["inchikey14"])
    per_lib = df.groupby(["inchikey14", "lib"], sort=True).size().rename("n").reset_index()
    g = df.groupby("inchikey14", sort=True)
    s = pd.DataFrame({"smiles": g["smiles"].first(), "n_spec": g.size()})
    s["libs"] = per_lib.groupby("inchikey14")["lib"].agg(";".join)
    return s.reset_index(), per_lib


def coconut_keys(path: str | Path) -> set[str]:
    """InChIKey first blocks of a COCONUT file: its CSV export (csv, csv.gz, zip) or our coconut.parquet."""
    path = Path(path).expanduser()
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        names = pq.ParquetFile(path).schema_arrow.names
        col = "key14" if "key14" in names else next(c for c in names if "inchi" in c.lower() and "key" in c.lower())
        return set(pd.read_parquet(path, columns=[col])[col].dropna().astype(str).str[:14])
    if path.suffix == ".txt":
        return {x.strip()[:14] for x in path.read_text().splitlines() if x.strip() and not x.startswith("#")}
    from casmi26.databases import _read_csv_any

    cols = list(_read_csv_any(path, nrows=0).columns)
    kcol = next((c for c in cols if "inchi" in c.lower() and "key" in c.lower()), None)
    if kcol is None:
        raise SystemExit(f"no InChIKey column in {path}: {cols}")
    return set(_read_csv_any(path, usecols=[kcol])[kcol].dropna().astype(str).str[:14])


# ---- similarity ---------------------------------------------------------------------------------
_PANEL_FPS: list = []
_OTHER_FPS: list = []


def _fp_text(smi):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    try:
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
        if m is None:
            return None
        return DataStructs.BitVectToBinaryText(rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(m))
    except Exception:  # noqa: BLE001
        return None


def fingerprints(smiles: list, procs: int = 1) -> list:
    """Morgan r=2 / 2048-bit fingerprints (None for an unreadable SMILES). Pass each molecule's canon, so that one
    molecule has one fingerprint whatever tautomer it was drawn as."""
    from multiprocessing import get_context

    from rdkit import DataStructs

    if procs > 1 and len(smiles) > 2000:
        with get_context("fork").Pool(procs) as pool:
            txt = pool.map(_fp_text, smiles, chunksize=1000)
    else:
        txt = [_fp_text(s) for s in smiles]
    return [DataStructs.CreateFromBinaryText(t) if t else None for t in txt]


def _near_chunk(args) -> tuple[np.ndarray, np.ndarray]:
    """(indices of the others at >= margin to a panel molecule of [lo, hi), the highest similarity of each other)."""
    from rdkit import DataStructs

    lo, hi, margin = args
    best = np.zeros(len(_OTHER_FPS), np.float32)
    for f in _PANEL_FPS[lo:hi]:
        if f is not None:
            np.maximum(best, np.asarray(DataStructs.BulkTanimotoSimilarity(f, _OTHER_FPS), np.float32), out=best)
    hit = np.flatnonzero(best >= margin)
    return hit, best[hit]


def nearest_panel(panel_fps: list, other_fps: list, margin: float, procs: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """For every other molecule, whether a panel molecule is at Tanimoto >= margin: (indices into other_fps, their
    highest similarity). A None fingerprint (unreadable structure) is never near anything."""
    from multiprocessing import get_context

    global _PANEL_FPS, _OTHER_FPS
    ok = [i for i, f in enumerate(other_fps) if f is not None]
    _PANEL_FPS, _OTHER_FPS = list(panel_fps), [other_fps[i] for i in ok]
    try:
        if not _OTHER_FPS or not _PANEL_FPS:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        step = max(1, min(64, len(_PANEL_FPS) // max(1, procs * 4) + 1))
        jobs = [(lo, min(lo + step, len(_PANEL_FPS)), margin) for lo in range(0, len(_PANEL_FPS), step)]
        if procs > 1 and len(jobs) > 1:
            with get_context("fork").Pool(procs) as pool:
                parts = pool.map(_near_chunk, jobs)
        else:
            parts = [_near_chunk(j) for j in jobs]
        best = np.zeros(len(_OTHER_FPS), np.float32)
        for hit, sim in parts:
            np.maximum.at(best, hit, sim)
        hit = np.flatnonzero(best >= margin)
        return np.asarray(ok, np.int64)[hit], best[hit]
    finally:
        _PANEL_FPS, _OTHER_FPS = [], []


def panel_groups(ids: list[str], fps: list, margin: float) -> dict[str, str]:
    """Connected components of the panel at Tanimoto >= margin: {molecule: group id = its smallest molecule id}."""
    from rdkit import DataStructs

    parent = {k: k for k in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ok = [(k, f) for k, f in zip(ids, fps) if f is not None]
    only = [f for _, f in ok]
    for i, (k, f) in enumerate(ok[:-1]):
        sim = np.asarray(DataStructs.BulkTanimotoSimilarity(f, only[i + 1 :]))
        for j in np.flatnonzero(sim >= margin):
            a, b = find(k), find(ok[i + 1 + j][0])
            if a != b:
                parent[max(a, b)] = min(a, b)
    return {k: find(k) for k in ids}


# ---- the split ----------------------------------------------------------------------------------
def molecules_of(s: pd.DataFrame, per_lib: pd.DataFrame) -> pd.DataFrame:
    """One row per molecule (wide key) from the structure table with keys: its structures, libraries, spectra, and the
    structure with the most spectra as its representative."""
    s = s.sort_values(["mol", "n_spec", "inchikey14"], ascending=[True, False, True])
    rep = s.drop_duplicates("mol").set_index("mol")
    g = s.groupby("mol", sort=True)
    lib_sets = (
        per_lib.merge(s[["inchikey14", "mol"]], on="inchikey14").groupby(["mol", "lib"], sort=True)["n"].sum().reset_index()
    )
    m = pd.DataFrame({
        "structures": g.size(),
        "n_spec": g["n_spec"].sum(),
        "libs": lib_sets.groupby("mol")["lib"].agg(";".join),
        "in_coconut": g["in_coconut"].any(),
    })
    for col in ("inchikey14", "smiles", "parent", "canon", "metric_key", "formula", "mass", "np_score"):
        m[col] = rep[col]
    return m.reset_index(), lib_sets


def assign_roles(m: pd.DataFrame, bronze: int) -> pd.DataFrame:
    libs = m["libs"].str.split(";")
    has_gold = libs.map(lambda x: GOLD_LIB in x)
    enveda_any = libs.map(lambda x: any(v in ENVEDA_LIBS for v in x))
    enveda_only = libs.map(lambda x: all(v in ENVEDA_LIBS for v in x))
    role = np.where(has_gold, "gold", np.where(enveda_only & (m["np_score"] > 0), "silver", "train"))
    cand = m[(role == "train") & ~enveda_any & m["in_coconut"] & m["canon"].notna()]
    order = sorted(cand["mol"], key=lambda k: (_crc(f"{BRONZE_SALT}:{k}"), k))
    picked = set(order[: max(0, bronze)])
    m = m.copy()
    m["role"] = np.where(m["mol"].isin(picked), "bronze", role)
    m.attrs["bronze_candidates"] = len(order)
    return m


def seal(panel: pd.DataFrame, prev_sealed: set[str], sealed_gold: int, sealed_silver: float, sealed_bronze: float) -> dict:
    """{group: fold}: -1 for the sealed groups, else crc32(group) % FOLDS."""
    by_group = panel.groupby("group")
    sealed = set(panel.loc[panel["mol"].isin(prev_sealed), "group"])
    targets = {"gold": int(sealed_gold), "silver": sealed_silver, "bronze": sealed_bronze}
    for role in PANEL_ROLES:
        of_role = panel[panel["role"] == role]
        want = targets[role] if role == "gold" else round(targets[role] * len(of_role))
        want = min(want, len(of_role))
        have = int(of_role["group"].isin(sealed).sum())
        sizes = of_role.groupby("group").size()
        for g in sorted(sizes.index, key=lambda k: (_crc(f"{SEAL_SALT}:{k}"), k)):
            if have >= want:
                break
            if g not in sealed:
                sealed.add(g)
                have += int(sizes[g])
    return {g: (-1 if g in sealed else _crc(str(g)) % FOLDS) for g in by_group.groups}


def build(data, out, coconut, prev=None, bronze: int = 3000, margin: float = 0.8, sealed_gold: int = 50,
          sealed_silver: float = 0.2, sealed_bronze: float = 0.15, procs: int = 1) -> dict:
    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    train = Path(data) / TRAIN if Path(data).is_dir() else Path(data)
    s, per_lib = structures(train)
    _log(f"{len(s):,} training structures, {int(s.n_spec.sum()):,} spectra with a key; computing the keys", start)
    k = zkeys.key_table(s["smiles"].tolist(), procs)
    s = pd.concat([s, k], axis=1)
    unreadable = int(s["metric_key"].isna().sum())
    s["metric_key"] = s["metric_key"].fillna(s["inchikey14"])  # an unreadable SMILES is its own molecule
    s["wide_key"] = s["wide_key"].fillna(s["metric_key"])
    s["mol"] = s["wide_key"]
    npk = coconut_keys(coconut)
    s["in_coconut"] = s["inchikey14"].isin(npk)
    _log(f"keys done ({unreadable} unreadable SMILES); COCONUT lists {len(npk):,} keys, {int(s.in_coconut.sum()):,} of ours", start)

    m, lib_sets = molecules_of(s, per_lib)
    m = assign_roles(m, bronze)
    bronze_candidates = m.attrs["bronze_candidates"]
    panel = m[m["role"].isin(PANEL_ROLES)].copy()
    others = m[m["role"] == "train"]
    _log(f"{len(m):,} molecules; panel {panel.role.value_counts().to_dict()}; fingerprints", start)
    p_fps = fingerprints(panel["canon"].tolist(), procs)
    o_fps = fingerprints(others["canon"].tolist(), procs)
    near, near_sim = nearest_panel(p_fps, o_fps, margin, procs)
    margin_mols = set(others["mol"].to_numpy()[near])
    _log(f"margin: {len(margin_mols):,} molecules at Tanimoto >= {margin} to the panel", start)
    grp = panel_groups(panel["mol"].tolist(), p_fps, margin)
    panel["group"] = panel["mol"].map(grp)

    prev_sealed: set[str] = set()
    prev_info = None
    if prev and (Path(prev) / "splitk_eval.csv").exists():
        e = pd.read_csv(Path(prev) / "splitk_eval.csv")
        key_to_mol = dict(zip(s["inchikey14"], s["mol"]))
        e["mol"] = e["inchikey14"].map(key_to_mol)
        prev_sealed = set(e.loc[e["fold"] == -1, "mol"].dropna())
        in_panel = e["mol"].isin(set(panel["mol"]))
        prev_info = {"folder": str(prev), "queries": int(len(e)), "in_the_panel": int(in_panel.sum()),
                     "sealed": int((e["fold"] == -1).sum()),
                     "not_in_the_panel_by_role": e.loc[~in_panel, "role"].value_counts().to_dict()}
    gfold = seal(panel, prev_sealed, sealed_gold, sealed_silver, sealed_bronze)
    panel["fold"] = panel["group"].map(gfold).astype(int)

    # the library whose spectra play the query: the test's instrument when Enveda measured the molecule
    ql = lib_sets[lib_sets["mol"].isin(set(panel["mol"]))].copy()
    ql["rank"] = ql["lib"].map({GOLD_LIB: 0, "enveda-180": 1}).fillna(2)
    ql = ql.sort_values(["mol", "rank", "n", "lib"], ascending=[True, True, False, True]).drop_duplicates("mol").set_index("mol")
    panel["query_lib"] = panel["mol"].map(ql["lib"])
    panel["n_query"] = panel["mol"].map(ql["n"]).astype(int)

    m["role"] = np.where(m["mol"].isin(margin_mols), "margin", m["role"])
    role_of = dict(zip(m["mol"], m["role"]))
    fold_of = dict(zip(panel["mol"], panel["fold"]))
    group_of = dict(zip(panel["mol"], panel["group"]))
    s["role"] = s["mol"].map(role_of)
    s["fold"] = s["mol"].map(fold_of).fillna(NOT_PANEL).astype("int8")
    s["group"] = s["mol"].map(group_of)
    s["trainable"] = s["role"] == "train"
    cols = ["inchikey14", "smiles", "n_spec", "libs", "metric_key", "wide_key", "mol", "parent", "canon", "formula",
            "mass", "np_score", "in_coconut", "role", "fold", "group", "trainable"]
    s[cols].to_parquet(out / "molecules.parquet", index=False)
    pcols = ["mol", "role", "fold", "group", "query_lib", "n_query", "structures", "n_spec", "libs", "in_coconut",
             "np_score", "formula", "mass", "inchikey14", "metric_key", "smiles", "canon"]
    panel[pcols].sort_values(["role", "mol"]).to_csv(out / "panel.csv", index=False)
    (out / "margin_keys.txt").write_text("\n".join(sorted(s.loc[s["role"] == "margin", "inchikey14"])) + "\n")

    spectra_by_role = s.groupby("role")["n_spec"].sum()
    twins = m[m["structures"] > 1]
    man = {
        "schema": "zero-folds-1",
        "params": {"bronze": bronze, "margin": margin, "sealed_gold": sealed_gold, "sealed_silver": sealed_silver,
                   "sealed_bronze": sealed_bronze, "folds": FOLDS, "prev": str(prev) if prev else None,
                   "coconut": str(coconut)},
        "rdkit": __import__("rdkit").__version__,
        "structures": int(len(s)),
        "metric_keys": int(s["metric_key"].nunique()),
        "molecules": int(len(m)),
        "unreadable_smiles": unreadable,
        "molecules_with_several_structures": int(len(twins)),
        "structures_in_them": int(twins["structures"].sum()),
        "wide_key_differs_from_metric_key": int((s["wide_key"] != s["metric_key"]).sum()),
        "metric_key_equals_file_key": round(float((s["metric_key"] == s["inchikey14"]).mean()), 4),
        "molecules_by_role": m["role"].value_counts().to_dict(),
        "structures_by_role": s["role"].value_counts().to_dict(),
        "spectra_by_role": {r: int(v) for r, v in spectra_by_role.items()},
        "share_of_spectra_the_fold_copy_trains_on": round(float(spectra_by_role.get("train", 0) / max(1, s.n_spec.sum())), 4),
        "share_of_molecules_the_fold_copy_trains_on": round(float((m["role"] == "train").mean()), 4),
        "panel_by_role_and_fold": {r: {str(f): int(n) for f, n in g.groupby("fold").size().items()}
                                   for r, g in panel.groupby("role")},
        "panel_in_coconut": {r: round(float(g["in_coconut"].mean()), 3) for r, g in panel.groupby("role")},
        "panel_query_libs": {r: g["query_lib"].value_counts().head(6).to_dict() for r, g in panel.groupby("role")},
        "groups": int(panel["group"].nunique()),
        "largest_group": int(panel.groupby("group").size().max()),
        "bronze_candidates": int(bronze_candidates),
        "previous_split": prev_info,
        "seconds": round(time.time() - start, 1),
    }
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    _log(f"wrote {out}/molecules.parquet, panel.csv, margin_keys.txt, manifest.json", start)
    return man


class Split:
    """The written split: which training rows a copy may use, and the panel."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.molecules = pd.read_parquet(self.folder / "molecules.parquet")
        self.panel = pd.read_csv(self.folder / "panel.csv")

    def trainable_keys(self, copy: str = "fold") -> set[str]:
        """inchikey14 of the structures a model copy may train on: `fold` (role train only) or `all`."""
        if copy == "all":
            return set(self.molecules["inchikey14"])
        if copy != "fold":
            raise ValueError(f"copy is 'fold' or 'all', not {copy!r}")
        return set(self.molecules.loc[self.molecules["trainable"], "inchikey14"])

    def panel_molecules(self, roles=PANEL_ROLES, sealed: bool = False) -> pd.DataFrame:
        """The panel's molecules; the sealed part only when asked for."""
        p = self.panel[self.panel["role"].isin(roles)]
        return p[p["fold"] == -1] if sealed else p[p["fold"] != -1]


# ---- the exit check of phase 0 ------------------------------------------------------------------
def _metric_chunk(smiles: list) -> list:
    from casmi26.metric import metric_key

    return [metric_key(x) for x in smiles]


def _metric_keys(smiles: list, procs: int = 1, chunk: int = 500) -> list:
    from concurrent.futures import ProcessPoolExecutor

    if procs <= 1 or len(smiles) <= chunk:
        return _metric_chunk(smiles)
    with ProcessPoolExecutor(procs) as ex:
        return [k for part in ex.map(_metric_chunk, [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]) for k in part]


def check(out, sample: int = 400, procs: int = 1, seed: int = 0, keys_sample: int = 10_000) -> dict:
    """Read the written files again and look for a twin or a relative on both sides. Returns the findings; `ok` is
    True when every count is 0."""
    start = time.time()
    out = Path(out)
    s = pd.read_parquet(out / "molecules.parquet")
    man = json.loads((out / "manifest.json").read_text())
    margin = float(man["params"]["margin"])
    panel = s[s["role"].isin(PANEL_ROLES)]
    train = s[s["trainable"]]
    res = {
        "molecules_with_two_roles": int((s.groupby("mol")["role"].nunique() > 1).sum()),
        "molecules_with_two_folds": int((s.groupby("mol")["fold"].nunique() > 1).sum()),
        "groups_with_two_folds": int((panel.groupby("group")["fold"].nunique() > 1).sum()),
        "train_structures_sharing_a_wide_key_with_the_panel": int(train["wide_key"].isin(set(panel["wide_key"])).sum()),
        "train_structures_sharing_a_metric_key_with_the_panel": int(train["metric_key"].isin(set(panel["metric_key"])).sum()),
        "train_structures_sharing_a_file_key_with_the_panel": int(train["inchikey14"].isin(set(panel["inchikey14"])).sum()),
        "margin_structures_marked_trainable": int((s["trainable"] & (s["role"] != "train")).sum()),
    }
    # relatives: a random sample of panel molecules against every trainable molecule, fingerprints computed again
    pm = panel.drop_duplicates("mol")
    pick = pm.sample(min(sample, len(pm)), random_state=seed) if len(pm) else pm
    tm = train.drop_duplicates("mol")
    near, sim = nearest_panel(fingerprints(pick["canon"].tolist(), procs), fingerprints(tm["canon"].tolist(), procs), margin, procs)
    res["train_molecules_at_or_above_the_margin_to_a_sampled_panel_molecule"] = int(len(near))
    res["panel_molecules_sampled"] = int(len(pick))
    # the stored metric keys against casmi26.metric.metric_key computed again, one structure at a time
    ks = s[s["canon"].notna()]
    ks = ks.sample(min(keys_sample, len(ks)), random_state=seed) if len(ks) else ks
    again = _metric_keys(ks["smiles"].tolist(), procs)
    res["metric_keys_differing_from_the_metric"] = int(sum(a != b for a, b in zip(again, ks["metric_key"])))
    res["structures_sampled_for_the_metric"] = int(len(ks))
    counts = [v for k, v in res.items() if k not in ("panel_molecules_sampled", "structures_sampled_for_the_metric")]
    res["rdkit"] = __import__("rdkit").__version__
    res["rdkit_is_the_metric_version"] = res["rdkit"] == "2026.03.3"
    res["ok"] = all(v == 0 for v in counts)
    res["seconds"] = round(time.time() - start, 1)
    man["check"] = res
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return res


def summary(out) -> list[str]:
    """The lines to read at the end of the job's log, from manifest.json and (when it is there) dups.json."""
    out = Path(out)
    man = json.loads((out / "manifest.json").read_text())
    roles, pf = man["molecules_by_role"], man["panel_by_role_and_fold"]
    lines = [
        f"split: {man['structures']:,} structures, {man['metric_keys']:,} metric keys, {man['molecules']:,} molecules "
        f"(wide key); {man['molecules_with_several_structures']:,} molecules gather {man['structures_in_them']:,} structures",
        "panel: " + ", ".join(f"{r} {roles.get(r, 0):,}" for r in PANEL_ROLES) + f" | margin {roles.get('margin', 0):,} | "
        f"the fold copy trains on {100 * man['share_of_molecules_the_fold_copy_trains_on']:.1f}% of the molecules and "
        f"{100 * man['share_of_spectra_the_fold_copy_trains_on']:.1f}% of the spectra",
        "sealed: " + ", ".join(f"{r} {pf.get(r, {}).get('-1', 0)} of {sum(pf.get(r, {}).values())}" for r in PANEL_ROLES)
        + f" | groups {man['groups']:,}, largest {man['largest_group']}"
        + " | in COCONUT: " + ", ".join(f"{r} {100 * v:.1f}%" for r, v in man["panel_in_coconut"].items()),
    ]
    if man.get("previous_split"):
        pv = man["previous_split"]
        lines.append(f"split K3: {pv['in_the_panel']:,} of its {pv['queries']:,} queries are in the panel, its {pv['sealed']:,} sealed stay sealed"
                     + (f"; not in the panel: {pv['not_in_the_panel_by_role']}" if pv["not_in_the_panel_by_role"] else ""))
    c = man.get("check")
    if c:
        lines.append(
            f"check: {'OK' if c['ok'] else 'FAILED'} | twins trainable {c['train_structures_sharing_a_wide_key_with_the_panel']}, relatives "
            f"trainable {c['train_molecules_at_or_above_the_margin_to_a_sampled_panel_molecule']} (on {c['panel_molecules_sampled']} "
            f"sampled panel molecules), {c['metric_keys_differing_from_the_metric']} of {c['structures_sampled_for_the_metric']:,} keys "
            f"differ from the metric | rdkit {c['rdkit']}" + ("" if c["rdkit_is_the_metric_version"] else " (NOT the metric's 2026.03.3)"))
    if (out / "dups.json").exists():
        d = json.loads((out / "dups.json").read_text())
        q = d["spectra_per_molecule"]
        lines += [
            f"spectra per molecule: median {q['median']:.0f}, p90 {q['p90']:.0f}, p99 {q['p99']:.0f}, max {q['max']:.0f}; the top 1% of the "
            f"molecules hold {100 * d['share_of_spectra_in_the_top_1pct_molecules']:.1f}% of the spectra; {d['molecules_with_one_spectrum']:,} "
            f"molecules have one spectrum",
            f"twins: {d['molecules_with_several_structures']:,} molecules under several structures ({d['of_them_with_several_metric_keys']:,} "
            f"with several metric keys: salts, charges; {d['of_them_tautomers_only']:,} tautomers only) | {d['molecules_in_several_libraries']:,} "
            f"molecules in several libraries",
            f"gold: {d['gold_molecules']} molecules, {d['gold_with_public_spectra']} with public spectra {d['gold_by_public_library']}, "
            f"{d['gold_also_in_enveda_180']} also in enveda-180 | enveda-180: {d['enveda_180_with_public_spectra']:,} of "
            f"{d['enveda_180_molecules']:,} molecules have public spectra",
            f"exact copies: {d['exact_copies']:,} spectra ({100 * d['share_of_spectra_that_are_exact_copies']:.1f}%) repeat an earlier spectrum "
            f"of their molecule: {d['exact_copies_within_one_library']:,} within one library, {d['exact_copies_across_libraries']:,} across "
            f"libraries {d['library_pairs_sharing_exact_copies']}",
            f"label conflicts: {d['peak_lists_filed_under_two_molecules']:,} peak lists are filed under two molecules "
            f"({d['of_them_between_isomers']:,} between isomers), {d['molecules_touched_by_them']:,} molecules touched",
        ]
    return lines


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data", default="data", help="folder with train.parquet")
    b.add_argument("--coconut", required=True, help="COCONUT CSV export (csv, csv.gz, zip) or our coconut.parquet")
    b.add_argument("--out", required=True)
    b.add_argument("--prev", default=None, help="an earlier split's folder (splitk_eval.csv): its sealed part stays sealed")
    b.add_argument("--bronze", type=int, default=3000)
    b.add_argument("--margin", type=float, default=0.8)
    b.add_argument("--sealed-gold", type=int, default=50)
    b.add_argument("--sealed-silver", type=float, default=0.2)
    b.add_argument("--sealed-bronze", type=float, default=0.15)
    b.add_argument("--procs", type=int, default=1)
    c = sub.add_parser("check")
    c.add_argument("--out", required=True)
    c.add_argument("--sample", type=int, default=400)
    c.add_argument("--procs", type=int, default=1)
    sm = sub.add_parser("summary")
    sm.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        man = build(a.data, a.out, a.coconut, a.prev, a.bronze, a.margin, a.sealed_gold, a.sealed_silver, a.sealed_bronze, a.procs)
        print("ZFOLDS", json.dumps({k: v for k, v in man.items() if k not in ("params",)}, indent=1))
    elif a.cmd == "summary":
        for line in summary(a.out):
            print("ZSUMMARY", line)
    else:
        res = check(a.out, a.sample, a.procs)
        print("ZCHECK", json.dumps(res, indent=1))
        if not res["ok"]:
            raise SystemExit("ZCHECK FAILED: a twin or a relative of the panel is trainable (see the counts above)")


if __name__ == "__main__":
    cli()
