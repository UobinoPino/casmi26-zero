# ===== Ours: E180X 1.1 - synthetic-library structures are not the answers of a natural-product test =====
# The hidden test comes from biological extracts. The train set's enveda-180 library (182,941 structures, same timsTOF
# campaign) is a synthetic-compound library: it holds 4 of the 151,885 LOTUS natural products, 46 COCONUT structures and
# none of the 250 enveda-np-examples, while all 250 examples have public spectra in at least 2 other train libraries and
# 233 of them are COCONUT structures. This cell moves candidates to the end of their list, order otherwise unchanged,
# nothing dropped:
#   tier A - enveda-180 structures that are not natural products (not COCONUT / LOTUS / NPAtlas), and (new in 1.1)
#            non-natural-product structures recorded ONLY by pluskal_ms2 (MSnLib, commercial screening libraries) or
#            ONLY by drug_plus: every rank, rank 1 too;
#   tier B - other train-only structures that are not natural products: ranks 2-25 only.
#   new in 1.1, common-compound exemption: a structure recorded by >= 2 public libraries other than enveda-180 is never
#            moved. All 250 examples have >= 2 such libraries; 8 of them are not natural-product-table structures
#            (steroids, rapalogs, ranitidine...) and E180X 1.0 pushed them down when they sat on ranks 2-25.
# Runs last, after APRIOR and UNIQ. Fails closed: any error keeps the original file.
_EX_ON = True
_EX_TIER_B = True
_EX_CAP_S = 900.0
_EX_VERSION = "1.1.0"
_EX_COMMON_MIN = 2          # libraries other than enveda-180 / np-examples
_EX_SOLO_A = ("pluskal_ms2", "drug_plus")


def ex_sets(train_path, inp, deadline=None):
    """(tier A keys, tier B keys, info): InChIKey-14 sets from the train file minus natural-product keys."""
    import time
    from pathlib import Path
    import pyarrow.parquet as pq
    t0 = time.monotonic()
    tbl = pq.read_table(train_path, columns=["ingest_lib", "inchikey14"]).to_pandas().drop_duplicates()
    e180 = set(tbl.loc[tbl["ingest_lib"] == "enveda-180", "inchikey14"].dropna())
    other = set(tbl.loc[~tbl["ingest_lib"].isin(["enveda-180", "enveda-np-examples"]), "inchikey14"].dropna())
    nat, found = set(), []

    def find(name):
        hits = sorted(Path(inp).rglob(name), key=lambda p: len(str(p)))
        return hits[0] if hits else None
    pool = find("pool_meta.parquet")
    if pool is not None:
        pm = pq.read_table(pool, columns=["key", "src"]).to_pandas()
        nat |= set(pm.loc[pm["src"] >= 2, "key"])          # src 2: COCONUT only, 3: COCONUT and train
        found.append("pool_meta")
    npt = find("natural_products.parquet")
    if npt is not None:
        cols = pq.read_schema(npt).names
        df = pq.read_table(npt, columns=[c for c in ("ik14", "scorer_key") if c in cols]).to_pandas()
        for c in df.columns:
            nat |= set(df[c].dropna())
        found.append("natural_products")
    if not found:
        raise FileNotFoundError("no natural-product key table found")
    if deadline is not None and time.monotonic() > deadline:
        raise TimeoutError("E180X sets over budget")
    o = tbl.loc[~tbl["ingest_lib"].isin(["enveda-180", "enveda-np-examples"])].dropna(subset=["inchikey14"])
    nlib = o.groupby("inchikey14")["ingest_lib"].nunique()
    common = set(nlib.index[nlib >= _EX_COMMON_MIN])
    solo = set(o.loc[o["ingest_lib"].isin(_EX_SOLO_A) & o["inchikey14"].isin(set(nlib.index[nlib == 1])), "inchikey14"])
    tier_a = ((e180 - nat) | ((solo - e180) - nat)) - common
    tier_b = ((other - e180) - nat) - common - tier_a
    info = dict(e180=len(e180), other=len(other), natural=len(nat), tier_a=len(tier_a), tier_b=len(tier_b),
                common_exempt=len(common - nat), solo_to_a=len((solo - e180) - nat), tables=found,
                sets_s=round(time.monotonic() - t0, 1))
    return tier_a, tier_b, info


def ex_keyer():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    cache = {}

    def key(smi):
        if smi not in cache:
            k = None
            try:
                m = Chem.MolFromSmiles(smi)
                if m is not None:
                    k = Chem.MolToInchiKey(m)[:14] or None
            except Exception:
                k = None
            cache[smi] = k
        return cache[smi]
    return key


def ex_reorder(cands, keys, tier_a, tier_b, use_b=True):
    """Stable: unflagged, then tier B, then tier A. Rank 1 moves only for tier A; tier B is judged on ranks 2-25."""
    a = [k is not None and k in tier_a for k in keys]
    b = [use_b and k is not None and k not in tier_a and k in tier_b for k in keys]
    if not any(a) and not any(b):
        return list(cands)
    idx = list(range(len(cands)))
    head = [] if a[0] else [0]
    rest = idx[1:] if head else idx
    order = head + [i for i in rest if not a[i] and not b[i]] + [i for i in rest if b[i]] + [i for i in rest if a[i]]
    return [cands[i] for i in order]


def ex_run(work, inp, pipeline_done, enabled=True, cap_s=_EX_CAP_S):
    import csv, io, json, os, time, uuid
    from pathlib import Path
    started = time.monotonic()
    audit = dict(version=_EX_VERSION, status="started", use_tier_b=_EX_TIER_B)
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
            tier_a, tier_b, info = ex_sets(train, inp, deadline)
            audit.update(info)
            key = ex_keyer()
            output, stats = {}, dict(lead_a=0, top5_a=0, top5_b=0, flagged_a=0, flagged_b=0, unkeyed=0)
            for mid, cands in lists.items():
                if time.monotonic() > deadline:
                    raise TimeoutError("E180X time budget exhausted")
                keys = [key(s) for s in cands]
                stats["unkeyed"] += sum(k is None for k in keys)
                fa = [k is not None and k in tier_a for k in keys]
                fb = [k is not None and k not in tier_a and k in tier_b for k in keys]
                stats["lead_a"] += bool(fa and fa[0])
                stats["top5_a"] += any(fa[:5])
                stats["top5_b"] += any(fb[1:5])
                stats["flagged_a"] += sum(fa)
                stats["flagged_b"] += sum(fb[1:])
                output[mid] = ex_reorder(cands, keys, tier_a, tier_b, _EX_TIER_B)
            changed = sum(output[m] != lists[m] for m in lists)
            top1 = sum(output[m][0] != lists[m][0] for m in lists)
            audit.update(stats, molecules=len(lists), changed_lists=changed, top1_changed=top1)
            if changed:
                stream = io.StringIO(newline="")
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(["molecule_id", "smiles"])
                writer.writerows((m, ";".join(output[m])) for m in lists)
                after = stream.getvalue().encode("utf-8")
                check = {r[0]: r[1].split(";") for r in list(csv.reader(io.StringIO(after.decode("utf-8"), newline="")))[1:]}
                if list(check) != list(lists) or any(sorted(check[m]) != sorted(lists[m]) for m in lists):
                    raise ValueError("candidate permutation check failed")
                if target.read_bytes() != before:
                    raise RuntimeError("submission changed concurrently")
                (Path(work) / "submission_pre_e180x.csv").write_bytes(before)
                tmp = target.with_name("submission.csv.e180x_" + uuid.uuid4().hex)
                with tmp.open("xb") as handle:
                    handle.write(after)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, target)
            audit["status"] = "applied"
    except Exception as error:
        audit.update(status="failed closed: original bytes kept", exception=repr(error)[:500])
    audit["elapsed_s"] = round(time.monotonic() - started, 1)
    try:
        (Path(work) / "e180x_audit.json").write_text(json.dumps(audit, indent=2, default=str) + "\n")
    except Exception:
        pass
    return audit


if "ROOT" in globals():
    import time as _ex_t, json as _ex_json
    _ex_left = 8.7 * 3600 - (_ex_t.time() - float(globals().get("NB_T0", _ex_t.time())))
    if bool(globals().get("PIPELINE_DONE")):
        if _ex_left < 240:
            print("[e180x] skipped: session time guard, %.0f s left" % _ex_left, flush=True)
        else:
            _ex_audit = ex_run(str(ROOT), str(INPUT), True, enabled=_EX_ON, cap_s=min(_EX_CAP_S, _ex_left - 120))
            print("[e180x]", _ex_json.dumps(_ex_audit), flush=True)
    else:
        # commit run: self-test, the key sets, and a dry run on the visible test file (submission.csv is not touched)
        try:
            _ex_t0 = _ex_t.monotonic()
            _A, _B = {"KA"}, {"KB"}
            assert ex_reorder(list("pqrs"), ["KA", "x", "KB", "y"], _A, _B) == ["q", "s", "r", "p"]
            assert ex_reorder(list("pqrs"), ["KB", "KA", "x", "y"], _A, _B) == ["p", "r", "s", "q"]
            assert ex_reorder(list("pqrs"), ["KB", "KA", "x", "y"], _A, _B, use_b=False) == ["p", "r", "s", "q"]
            assert ex_reorder(list("pqr"), ["x", "KB", "y"], _A, _B, use_b=False) == ["p", "q", "r"]
            assert ex_reorder(list("pq"), ["KA", "KA"], _A, _B) == ["p", "q"]
            assert ex_reorder(list("pq"), [None, "x"], _A, _B) == ["p", "q"]
            _ex_train = sorted(INPUT.rglob("train.parquet"), key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))))[0]
            _ex_a, _ex_b, _ex_info = ex_sets(_ex_train, INPUT, _ex_t.monotonic() + 600)
            assert _ex_info["tier_a"] > 100000 and "pool_meta" in _ex_info["tables"], _ex_info
            _ex_key = ex_keyer()
            assert _ex_key("CC(=O)Oc1ccccc1C(=O)O") == "BSYNRYMUTXBXSQ", _ex_key("CC(=O)Oc1ccccc1C(=O)O")
            import pandas as _ex_pd
            _ex_sm = _ex_pd.read_csv(COMP / "sample_submission.csv", nrows=40) if (COMP / "sample_submission.csv").is_file() else None
            _ex_n = 0
            if _ex_sm is not None and "smiles" in _ex_sm:
                for _s in _ex_sm["smiles"].astype(str):
                    _c = _s.split(";")[:25]
                    _ex_n += len(ex_reorder(_c, [_ex_key(x) for x in _c], _ex_a, _ex_b)) == len(_c)
            print("[e180x] commit dry run ok:", _ex_json.dumps(_ex_info), "| %d sample lists re-ordered | %.1f s"
                  % (_ex_n, _ex_t.monotonic() - _ex_t0), flush=True)
        except Exception as _ex_exc:
            print("[e180x] commit dry run FAILED:", repr(_ex_exc)[:400], flush=True)