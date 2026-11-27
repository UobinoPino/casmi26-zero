"""First rung of the one-ranker pipeline, from runs that already exist: can a learned merge of the stage lists beat
the notebook's hand-written merge?

Input: finished offline runs of the V16 base on the honest cases (dg16chk-...-gold-silver-<case>-f<k>: fold models,
PubChem channel listing 100). For every molecule the candidates are the union of the stage lists the run left
(Engine 1, Engine 2, the PubChem channel, the pre-fusion list); features are only where each list puts the candidate
(rank, reciprocal rank, listed or not, list length, how many lists hold it). One XGBoost ranker, cross-validated
over molecules (a molecule keeps one fold across all cases), trained on all cases together.
Reported per case and role, out of fold: MRR@25 of the ranker against the notebook's own final list, the share
answered first, and whether the answer is in the union at all. No heavy feature, no model score: this measures the
merge alone. If it does not beat the hand merge on the PubChem-only case, the gain has to come from better scores
for the PubChem candidates, not from re-weighting the lists.
    uv run python cluster/k3_rank_proto.py RUN_DIR [RUN_DIR ...] [--lists stage_base_tail,stage_engine2,stage_pubchem,stage_prefusion]
"""
from __future__ import annotations

import argparse
import json
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from casmi26 import kagglenb
from casmi26.metric import metric_key


def rows_of_run(run: Path, lists: list, cache: dict):
    truth = pd.read_csv(run / "truth.csv", dtype=str)
    L = kagglenb.run_lists(run)
    use = [n for n in lists if n in L]
    m = re.search(r"-(c[12][pe]*)-f", run.name)
    case = m.group(1) if m else "?"

    def key(s):
        if s not in cache:
            cache[s] = metric_key(s)
        return cache[s]
    out = []
    for mid, ans, role in zip(truth.molecule_id, truth.metric_key, truth.role):
        ranks, smi = {}, {}
        for n in use:
            seen = set()
            for pos, s in enumerate(L[n].get(mid, []), start=1):
                k = key(s)
                if k is None or k in seen:
                    continue
                seen.add(k)
                ranks.setdefault(k, {})[n] = len(seen)
                smi.setdefault(k, s)
        base = [key(s) for s in L.get("submission", {}).get(mid, [])]
        base_rank = base.index(ans) + 1 if ans in base else 0
        for k, r in ranks.items():
            row = dict(case=case, role=role, mol=ans, qid=f"{case}|{ans}", y=int(k == ans), base_rank=base_rank, n_lists=len(r), smi=smi[k])
            for n in use:
                row[f"rank_{n}"] = r.get(n, np.nan)
                row[f"rr_{n}"] = 1.0 / r[n] if n in r else 0.0
                row[f"len_{n}"] = len(L[n].get(mid, []))
            out.append(row)
        if not ranks:
            out.append(dict(case=case, role=role, mol=ans, qid=f"{case}|{ans}", y=0, base_rank=base_rank, n_lists=0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--lists", default="stage_base_tail,stage_engine2,stage_pubchem,stage_prefusion")
    ap.add_argument("--out", default="")
    ap.add_argument("--save-model", default="", help="folder: the ranker fitted on every row (k3_ranker.json) and what it reads "
                    "(k3_features.json), for the Kaggle cell scripts/cells/k3_merge_cell.py")
    ap.add_argument("--rows-cache", default="", help="parquet of the candidate rows (written once, then read: the structure keys take minutes)")
    ap.add_argument("--dump-cands", default="", help="write the candidates (molecule_id = the answer's metric key, smiles) and stop")
    ap.add_argument("--extra", default="", help="parquet with molecule_id, smiles and score columns (cluster/tt.py score): "
                    "each column becomes a feature, with its z-score and rank inside the molecule's candidates")
    ap.add_argument("--fp-npz", default="", help="fpnet2 predict output (.npz logits) of the model that never saw the queries")
    ap.add_argument("--fp-csv", default="", help="its .csv (metric_key per row)")
    ap.add_argument("--fp-code", default="", help="the fingerprint code folder (fpnet2 code --dest)")
    ap.add_argument("--fp-bits", default="", help="fp_bits.npy of the pool")
    ap.add_argument("--case-weights", default="c2e=0.45,c2=0.03,c2pe=0.03,c2p=0.17",
                    help="share of the board each case stands for (training weight of its groups, and the weighted total)")
    a = ap.parse_args()
    import xgboost as xgb
    if a.rows_cache and Path(a.rows_cache).is_file():
        d = pd.read_parquet(a.rows_cache)
        print("candidate rows read from", a.rows_cache, len(d), flush=True)
    else:
        cache, rows = {}, []
        for r in map(Path, a.runs):
            if (r / "truth.csv").is_file():
                rows += rows_of_run(r, a.lists.split(","), cache)
                print("read", r.name, len(rows), flush=True)
        d = pd.DataFrame(rows).sort_values("qid", kind="stable").reset_index(drop=True)
        if a.rows_cache:
            d.to_parquet(a.rows_cache, index=False)
    if a.dump_cands:
        c = d.dropna(subset=["smi"])[["mol", "smi"]].drop_duplicates().rename(columns={"mol": "molecule_id", "smi": "smiles"})
        c.to_parquet(a.dump_cands, index=False)
        print(f"CANDIDATES {len(c)} of {c.molecule_id.nunique()} molecules -> {a.dump_cands}")
        return
    feats = [c for c in d.columns if c.startswith(("rank_", "rr_", "len_"))] + ["n_lists"]
    if a.fp_npz:                                   # one score for every candidate, whatever list it came from
        from casmi26 import fpnet2
        Z = np.load(a.fp_npz)["logits"].astype(np.float32); meta = pd.read_csv(a.fp_csv)
        zrow = {k: i for i, k in enumerate(meta.metric_key) if np.isfinite(Z[i]).all()}
        fpnet2._fp_worker_init(a.fp_code, None, a.fp_bits)
        nb = Z.shape[1]; fpc = {}
        def bits(s):
            if s not in fpc:
                p = fpnet2._packed(s) if isinstance(s, str) else None
                fpc[s] = None if p is None else np.unpackbits(p)[:nb].astype(np.float32)
            return fpc[s]
        sc = np.full(len(d), np.nan, np.float32)
        for i, (mol, s) in enumerate(zip(d.mol, d.get("smi", pd.Series([None] * len(d))))):
            b = bits(s)
            if b is not None and mol in zrow:
                sc[i] = float(b @ Z[zrow[mol]])
        d["fp_score"] = sc
        g = d.groupby("qid").fp_score
        d["fp_z"] = (d.fp_score - g.transform("mean")) / g.transform("std").clip(lower=1e-6)
        d["fp_rank"] = g.rank(ascending=False, method="min")
        d["fp_gap"] = g.transform("max") - d.fp_score
        feats += ["fp_score", "fp_z", "fp_rank", "fp_gap"]
        print(f"fingerprint score for {np.isfinite(sc).mean():.3f} of the candidates; queries with logits {len(zrow)}", flush=True)
    if a.extra:
        x = pd.read_parquet(a.extra).rename(columns={"molecule_id": "mol", "smiles": "smi"}).drop_duplicates(["mol", "smi"])
        cols = [c for c in x.columns if c not in ("mol", "smi")]
        d = d.merge(x, on=["mol", "smi"], how="left").sort_values("qid", kind="stable").reset_index(drop=True)
        for c in cols:
            g = d.groupby("qid")[c]
            d[c + "_z"] = (d[c] - g.transform("mean")) / g.transform("std").clip(lower=1e-6)
            d[c + "_rank"] = g.rank(ascending=False, method="min")
            feats += [c, c + "_z", c + "_rank"]
        print(f"extra scores {cols}: present for {float(d[cols[0]].notna().mean()):.3f} of the candidates", flush=True)
    W = {k: float(v) for k, v in (x.split("=") for x in a.case_weights.split(","))}
    d["fold"] = d.mol.map(lambda k: zlib.crc32(f"k3proto:{k}".encode()) % 5)
    d["score"] = np.nan
    for k in range(5):
        tr, te = d[d.fold != k], d[d.fold == k]
        tr = tr[tr.groupby("qid").y.transform("max") > 0]            # a group without its answer teaches nothing
        m = xgb.XGBRanker(objective="rank:ndcg", n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, min_child_weight=5, reg_lambda=2.0, random_state=0, tree_method="hist")
        gs = tr.groupby("qid", sort=False)
        m.fit(tr[feats], tr.y, group=gs.size().to_numpy(), sample_weight=gs.case.first().map(W).fillna(0.01).to_numpy())
        d.loc[te.index, "score"] = m.predict(te[feats])
    d["new_rank"] = d.groupby("qid").score.rank(ascending=False, method="first")
    q = d.groupby("qid").agg(case=("case", "first"), role=("role", "first"), base_rank=("base_rank", "first"),
                             in_union=("y", "max")).reset_index()
    hit = d[d.y == 1].set_index("qid").new_rank
    q["new_rank"] = q.qid.map(hit).fillna(0)
    rr = lambda r: np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)
    q["rr_new"], q["rr_base"] = rr(q.new_rank), rr(q.base_rank)
    t = q.groupby(["case", "role"]).agg(molecules=("qid", "size"), in_union=("in_union", "mean"), mrr_notebook=("rr_base", "mean"),
                                        mrr_ranker=("rr_new", "mean"), top1_notebook=("base_rank", lambda r: (r == 1).mean()),
                                        top1_ranker=("new_rank", lambda r: (r == 1).mean())).round(4).reset_index()
    t["change"] = (t.mrr_ranker - t.mrr_notebook).round(4)
    print("\nPROTO features:", feats)
    print(t.to_string(index=False))
    for role, g in t.groupby("role"):                 # what the cases add up to at the assumed shares of the board
        w = g.case.map(W).fillna(0.0)
        print(f"WEIGHTED {role}: notebook {float((w * g.mrr_notebook).sum()):.4f} -> ranker {float((w * g.mrr_ranker).sum()):.4f} "
              f"(change {float((w * g.change).sum()):+.4f}; shares {a.case_weights})")
    if a.out:
        Path(a.out).write_text(json.dumps(t.to_dict("records"), indent=1))
    if a.save_model:
        sm = Path(a.save_model); sm.mkdir(parents=True, exist_ok=True)
        tr = d[d.groupby("qid").y.transform("max") > 0]
        m = xgb.XGBRanker(objective="rank:ndcg", n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, min_child_weight=5, reg_lambda=2.0, random_state=0, tree_method="hist")
        gs = tr.groupby("qid", sort=False)
        m.fit(tr[feats], tr.y, group=gs.size().to_numpy(), sample_weight=gs.case.first().map(W).fillna(0.01).to_numpy())
        m.get_booster().save_model(str(sm / "k3_ranker.json"))
        extra_cols = [c for c in feats if c.endswith("_z") and c[:-2] in feats and not c.startswith("fp_")]
        (sm / "k3_features.json").write_text(json.dumps(dict(
            features=feats, lists=[n[len("stage_"):] for n in a.lists.split(",")], scores=[c[:-2] for c in extra_cols],
            case_weights=W, cv=t.to_dict("records"), xgboost=xgb.__version__), indent=1))
        print(f"MODEL saved in {sm}: {len(feats)} features, {len(tr)} rows of {tr.qid.nunique()} groups, xgboost {xgb.__version__}")


if __name__ == "__main__":
    main()
