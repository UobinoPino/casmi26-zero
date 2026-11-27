# casmi26 K3 cell, appended after the V16 notebook's last cell (scripts/ship_k3.sh): stage 1 + the learned merge.
# The notebook's final list is replaced by ONE XGBoost ranker over the union of its stage lists (Engine 1, Engine 2, the
# PubChem channel listing 100, the pre-fusion list). Features, exactly as in cluster/k3_rank_proto.py: where each list
# puts a candidate, and the scores of our own two-tower spectrum model (tt.py) for every candidate, whatever list
# proposed it. Model, feature list and tt.py come from the private dataset robertomanea/casmi26-k3.
# Any failure stops the notebook: this run must never be scored as the plain V16 list by accident.
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
_K3 = next(p.parent for p in Path("/kaggle/input").rglob("k3_ranker.json"))
sys.path.insert(0, str(_K3))
import tt as _tt

_spec = json.loads((_K3 / "k3_features.json").read_text())
_taut = rdMolStandardize.TautomerEnumerator()
_kc = {}


def _key(s):
    """The metric's identity (src/casmi26/metric.py): stereo removed, tautomer canonical, InChIKey first block."""
    if s not in _kc:
        k = None
        try:
            m = Chem.MolFromSmiles(s.strip()) if isinstance(s, str) and s.strip() else None
            if m is not None:
                Chem.RemoveStereochemistry(m)
                k = (Chem.MolToInchiKey(_taut.Canonicalize(m)) or "")[:14] or None
        except Exception:
            k = None
        _kc[s] = k
    return _kc[s]


def _as_list(v):
    if isinstance(v, str):
        return [x for x in v.split(";") if x]
    if isinstance(v, dict):
        for k in ("smiles", "pc", "list", "cands"):
            if k in v:
                return _as_list(v[k])
        return []
    if isinstance(v, (list, tuple)):
        return [x if isinstance(x, str) else (x[0] if x else "") for x in v]
    return []


def k3_rows(mid, stage, lists):
    """One molecule's candidates: a row per distinct key with rank_/rr_/len_ per list and n_lists (k3_rank_proto.rows_of_run)."""
    ranks, smi = {}, {}
    for n in lists:
        seen = set()
        for s in _as_list(stage.get(n, {}).get(mid, [])):
            k = _key(s)
            if k is None or k in seen:
                continue
            seen.add(k)
            ranks.setdefault(k, {})[n] = len(seen)
            smi.setdefault(k, s)
    rows = []
    for k, r in ranks.items():
        row = dict(key=k, smi=smi[k], n_lists=len(r))
        for n in lists:
            row[f"rank_stage_{n}"] = r.get(n, np.nan)
            row[f"rr_stage_{n}"] = 1.0 / r[n] if n in r else 0.0
            row[f"len_stage_{n}"] = len(_as_list(stage.get(n, {}).get(mid, [])))
        rows.append(row)
    return pd.DataFrame(rows)


def k3_merge(sub, stage, test, models, booster, spec, dev):
    out, stats = [], dict(molecules=0, no_candidates=0, first_changed=0, candidates=0)
    by = {str(m): g for m, g in test.groupby(test.molecule_id.astype(str))}
    for mid, old in zip(sub.molecule_id.astype(str), sub.smiles):
        old_list = [x for x in str(old).split(";") if x]
        d = k3_rows(mid, stage, spec["lists"])
        stats["molecules"] += 1
        if d.empty:
            stats["no_candidates"] += 1
            out.append(old); continue
        g = by.get(mid)
        packed, ok = _tt.packed_bits(d.smi.tolist())
        for name, model in models.items():
            fp = np.full(len(d), np.nan, np.float32); cs = np.full(len(d), np.nan, np.float32)
            if g is not None and len(g):
                mz, it, prec = _tt.spectra_arrays(g.head(16))
                f, c = _tt.molecule_scores(model, mz, it, prec, packed, dev)
                fp[ok], cs[ok] = f[ok], c[ok]
            d[f"{name}_fp"], d[f"{name}_cos"] = fp, cs
        for c in spec["scores"]:
            d[c + "_z"] = (d[c] - d[c].mean()) / max(float(d[c].std()) if len(d) > 1 else float("nan"), 1e-6)
            d[c + "_rank"] = d[c].rank(ascending=False, method="min")
        score = booster.predict(xgb.DMatrix(d[spec["features"]].astype(np.float32), feature_names=spec["features"]))
        order = d.assign(score=score).sort_values("score", ascending=False, kind="stable")
        new, seen = order.smi.tolist()[:25], set(order.key.tolist()[:25])
        for s in old_list:                              # short union: the notebook's own candidates fill the tail
            if len(new) >= 25:
                break
            k = _key(s)
            if k is not None and k not in seen:
                new.append(s); seen.add(k)
        stats["candidates"] += len(d)
        stats["first_changed"] += int(not old_list or _key(old_list[0]) != _key(new[0]))
        out.append(";".join(new))
    res = sub.copy(); res["smiles"] = out
    return res, stats


if __name__ == "__main__" and "K3_ON" in globals():
    _dev = "cuda" if torch.cuda.is_available() else "cpu"
    _comp = next(p.parent for p in Path("/kaggle/input").rglob("test.parquet") if (p.parent / "sample_submission.csv").is_file())
    _test = pd.read_parquet(_comp / "test.parquet", columns=["molecule_id"] + _tt.SPEC_COLS)
    _stage = json.load(open("e004_candidate_inputs.json"))
    assert all(n in _stage for n in _spec["lists"]), (list(_stage), _spec["lists"])
    _names = sorted({c.rsplit("_", 1)[0] for c in _spec["scores"]})
    _models = {n: _tt.load(_K3 / f"{n}_best.pt", _dev) for n in _names}
    _bst = xgb.Booster(); _bst.load_model(str(_K3 / "k3_ranker.json"))
    _sub = pd.read_csv("submission.csv", dtype=str, keep_default_na=False)
    _sub.to_csv("submission_before_k3.csv", index=False)
    _new, _st = k3_merge(_sub, _stage, _test, _models, _bst, _spec, _dev)
    assert len(_new) == len(_sub) and (_new.smiles.str.count(";") < 25).all() and (_new.smiles != "").all()
    _new.to_csv("submission.csv", index=False)
    _st["mean_candidates"] = round(_st.pop("candidates") / max(_st["molecules"] - _st["no_candidates"], 1), 1)
    _st["pubchem_list_len"] = int(np.median([len(_as_list(v)) for v in _stage.get("pubchem", {}).values()] or [0]))
    print("K3 MERGE", json.dumps(_st), "| models", _names, "| xgboost", xgb.__version__, flush=True)
