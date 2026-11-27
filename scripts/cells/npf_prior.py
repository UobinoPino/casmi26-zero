# ===== ours: NPF - natural-product FAMILY prior (which biosynthetic families the test's natural products come from) =====
# NPX says "natural or synthetic". NPF says which natural families are likely. natural_products.parquet gives each
# structure a biosynthetic pathway (np_pathway: alkaloids, terpenoids, shikimates and phenylpropanoids, polyketides,
# fatty acids, amino acids and peptides, carbohydrates). The 250 enveda-np-examples answers are natural products from
# the same organisers; their family mix is the closest thing we have to the test's. For family k:
#     ratio_k = P(k | examples, smoothed toward the table) / P(k | table)
# A candidate in the table has its own family; any other candidate gets p(k | structure) from a LightGBM multiclass model
# trained on the table (stereo-free NPX features). Its family score is ln(sum_k p_k ratio_k), clipped to [-2, 2].
#   ranks 2-25 only: score = -1.5 ln(rank) + 0.35 * family score, stable sort. Rank 1 never moves.
# Gate: >= 100 examples with a known family, holdout family accuracy >= 0.6, and a non-flat ratio (max |ln ratio| >= 0.25);
# otherwise nothing changes. Runs after NPX, before E180X. Fails closed.
_NPF_ON = True
_NPF_LAM, _NPF_GAMMA, _NPF_CLIP = 0.35, 1.5, 2.0
_NPF_SMOOTH = 20.0          # pseudo-examples drawn from the table's own family mix
_NPF_N = 30000              # table structures for the family model
_NPF_CAP_S = 1200.0
_NPF_VERSION = "1.0.0"


def npf_family(v):
    """First family of an np_pathway value (string, list or array); None when unknown."""
    import re
    if v is None:
        return None
    if not isinstance(v, str):
        try:
            v = list(v)
            v = v[0] if v else None
        except TypeError:
            v = str(v)
    if v is None:
        return None
    v = str(v).strip()
    if not v or v.lower() in ("nan", "none", "unknown", "[]"):
        return None
    v = re.split(r"[|;,]", v.strip("[]'\" "))[0].strip(" '\"")
    return v or None


def npf_train(train_path, inp, n=_NPF_N, deadline=None, seed=0):
    import time, math
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from pathlib import Path
    t0 = time.monotonic()
    npt = sorted(Path(inp).rglob("natural_products.parquet"), key=lambda p: len(str(p)))
    if not npt:
        raise FileNotFoundError("natural_products.parquet not found")
    cols = pq.read_schema(npt[0]).names
    if "np_pathway" not in cols:
        raise KeyError("natural_products.parquet has no np_pathway column")
    nat = pd.read_parquet(npt[0], columns=["ik14", "smiles", "np_pathway"]).dropna(subset=["ik14", "smiles"])
    nat["fam"] = nat["np_pathway"].map(npf_family)
    nat = nat.dropna(subset=["fam"]).drop_duplicates("ik14")
    fam_of = dict(zip(nat["ik14"], nat["fam"]))
    table_p = nat["fam"].value_counts(normalize=True)
    fams = [f for f in table_p.index if table_p[f] >= 0.005]           # families with >= 0.5 % of the table
    tr = pq.read_table(train_path, columns=["ingest_lib", "inchikey14"]).to_pandas()
    ex_keys = set(tr.loc[tr["ingest_lib"] == "enveda-np-examples", "inchikey14"].dropna())
    ex_f = pd.Series([fam_of[k] for k in ex_keys if k in fam_of and fam_of[k] in fams])
    ex_c = ex_f.value_counts()
    tp = table_p[fams] / table_p[fams].sum()
    ratio = {f: ((ex_c.get(f, 0) + _NPF_SMOOTH * tp[f]) / (len(ex_f) + _NPF_SMOOTH)) / tp[f] for f in fams}
    # family model on table structures (the examples stay out)
    pool = nat[nat["fam"].isin(fams) & ~nat["ik14"].isin(ex_keys)]
    pool = pool.sample(min(n, len(pool)), random_state=seed)
    feats = npx_featurizer()
    X, y = [], []
    idx = {f: i for i, f in enumerate(fams)}
    for s, f in zip(pool["smiles"], pool["fam"]):
        v = feats(s)
        if v is not None:
            X.append(v); y.append(idx[f])
        if deadline is not None and len(X) % 2000 == 0 and time.monotonic() > deadline:
            raise TimeoutError("NPF featurisation over budget")
    X, y = np.stack(X), np.asarray(y)
    hold = min(3000, len(y) // 5)
    import lightgbm as lgb
    model = lgb.LGBMClassifier(objective="multiclass", n_estimators=200, learning_rate=0.08, num_leaves=63,
                               min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                               random_state=seed, n_jobs=4, verbose=-1).fit(X[hold:], y[hold:])
    acc = float((model.predict(X[:hold]) == y[:hold]).mean())
    lr = {f: round(math.log(ratio[f]), 3) for f in fams}
    info = dict(families=fams, ln_ratio=lr, examples_with_family=int(len(ex_f)),
                example_mix={k: int(v) for k, v in ex_c.items()}, holdout_acc=round(acc, 3),
                train=int(len(y) - hold), train_s=round(time.monotonic() - t0, 1))
    info["gate_ok"] = bool(len(ex_f) >= 100 and acc >= 0.6 and max(abs(v) for v in lr.values()) >= 0.25)
    return model, feats, fams, ratio, fam_of, info


def npf_score(p_vec, fams, ratio):
    import math
    s = sum(float(p) * ratio[f] for p, f in zip(p_vec, fams))
    return max(-_NPF_CLIP, min(_NPF_CLIP, math.log(max(s, 1e-9))))


def npf_reorder(cands, fs, lam=_NPF_LAM, gamma=_NPF_GAMMA):
    """fs: family score per candidate (None = unknown, counts 0). Rank 1 fixed; ranks 2-25 stable re-sort."""
    import math
    if len(cands) < 3:
        return list(cands)
    rest = sorted(range(1, len(cands)), key=lambda i: (-(-gamma * math.log(i + 1) + lam * (fs[i] or 0.0)), i))
    return [cands[0]] + [cands[i] for i in rest]


def npf_run(work, inp, pipeline_done, enabled=True, cap_s=_NPF_CAP_S):
    import csv, io, json, os, time, uuid
    from pathlib import Path
    started = time.monotonic()
    audit = dict(version=_NPF_VERSION, status="started", lam=_NPF_LAM)
    target = Path(work) / "submission.csv"
    try:
        if not enabled:
            audit["status"] = "disabled"
        elif not pipeline_done:
            audit["status"] = "fast commit: original bytes kept"
        else:
            deadline = started + float(cap_s)
            before = target.read_bytes()
            rows = list(csv.reader(io.StringIO(before.decode("utf-8"), newline="")))
            if not rows or rows[0] != ["molecule_id", "smiles"]:
                raise ValueError("invalid submission header")
            lists = {r[0]: r[1].split(";") for r in rows[1:]}
            train = sorted(Path(inp).rglob("train.parquet"), key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))))[0]
            model, feats, fams, ratio, fam_of, info = npf_train(train, inp, deadline=started + 0.7 * float(cap_s))
            audit.update(info)
            if not info["gate_ok"]:
                audit["status"] = "gate failed: original bytes kept"
            else:
                import numpy as np
                from rdkit import Chem, RDLogger
                RDLogger.DisableLog("rdApp.*")
                kc = {}

                def key(s):
                    if s not in kc:
                        try:
                            m = Chem.MolFromSmiles(s); kc[s] = Chem.MolToInchiKey(m)[:14] if m else None
                        except Exception:
                            kc[s] = None
                    return kc[s]
                uniq = sorted({s for c in lists.values() for s in c[1:]})
                FS, need = {}, []
                for s in uniq:
                    k = key(s)
                    if k in fam_of and fam_of[k] in fams:
                        FS[s] = npf_score([1.0 if f == fam_of[k] else 0.0 for f in fams], fams, ratio)
                    else:
                        need.append(s)
                F = []
                for s in need:
                    if time.monotonic() > deadline:
                        raise TimeoutError("NPF scoring over budget")
                    F.append(feats(s))
                ok = [(s, f) for s, f in zip(need, F) if f is not None]
                if ok:
                    P = model.predict_proba(np.stack([f for _, f in ok]))
                    for (s, _), pv in zip(ok, P):
                        FS[s] = npf_score(pv, fams, ratio)
                output = {m: npf_reorder(c, [None] + [FS.get(s) for s in c[1:]]) for m, c in lists.items()}
                changed = sum(output[m] != lists[m] for m in lists)
                assert all(output[m][0] == lists[m][0] for m in lists), "rank 1 moved"
                audit.update(molecules=len(lists), changed_lists=changed, scored=len(FS), from_table=len(FS) - len(ok))
                if changed:
                    stream = io.StringIO(newline="")
                    w = csv.writer(stream, lineterminator="\n")
                    w.writerow(["molecule_id", "smiles"])
                    w.writerows((m, ";".join(output[m])) for m in lists)
                    after = stream.getvalue().encode("utf-8")
                    check = {r[0]: r[1].split(";") for r in list(csv.reader(io.StringIO(after.decode("utf-8"), newline="")))[1:]}
                    if list(check) != list(lists) or any(sorted(check[m]) != sorted(lists[m]) for m in lists):
                        raise ValueError("candidate permutation check failed")
                    if target.read_bytes() != before:
                        raise RuntimeError("submission changed concurrently")
                    (Path(work) / "submission_pre_npf.csv").write_bytes(before)
                    tmp = target.with_name("submission.csv.npf_" + uuid.uuid4().hex)
                    with tmp.open("xb") as h:
                        h.write(after); h.flush(); os.fsync(h.fileno())
                    os.replace(tmp, target)
                audit["status"] = "applied"
    except Exception as error:
        audit.update(status="failed closed: original bytes kept", exception=repr(error)[:500])
    audit["elapsed_s"] = round(time.monotonic() - started, 1)
    try:
        (Path(work) / "npf_audit.json").write_text(json.dumps(audit, indent=2, default=str) + "\n")
    except Exception:
        pass
    return audit


if "ROOT" in globals():
    import time as _npf_t, json as _npf_json
    _npf_left = 8.7 * 3600 - (_npf_t.time() - float(globals().get("NB_T0", _npf_t.time())))
    if bool(globals().get("PIPELINE_DONE")):
        if _npf_left < 600:
            print("[npf] skipped: session time guard, %.0f s left" % _npf_left, flush=True)
        else:
            _npf_audit = npf_run(str(ROOT), str(INPUT), True, enabled=_NPF_ON, cap_s=min(_NPF_CAP_S, _npf_left - 400))
            print("[npf]", _npf_json.dumps(_npf_audit), flush=True)
    else:
        try:   # commit: self-test, then the family statistics and gate on a small model
            _t0 = _npf_t.monotonic()
            assert npf_family("Alkaloids|Terpenoids") == "Alkaloids" and npf_family(["Polyketides"]) == "Polyketides"
            assert npf_family(None) is None and npf_family("nan") is None
            assert npf_reorder(list("abcd"), [None, 0.0, 0.0, 0.0]) == list("abcd")
            assert npf_reorder(list("abcd"), [None, -2.0, 2.0, 0.0], lam=0.35)[0] == "a"
            assert npf_reorder(list("abc"), [None, -2.0, 2.0], lam=0.35) == list("acb")
            _tr = sorted(INPUT.rglob("train.parquet"), key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))))[0]
            _r = npf_train(_tr, INPUT, n=4000)
            print("[npf] commit dry run ok:", _npf_json.dumps(_r[-1]), "| %.1f s" % (_npf_t.monotonic() - _t0), flush=True)
        except Exception as _e:
            print("[npf] commit dry run FAILED:", repr(_e)[:400], flush=True)
