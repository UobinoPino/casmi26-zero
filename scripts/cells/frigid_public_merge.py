# FRIGID_PUBLIC: checked generation followed by insertion at rank FRIGID_PUBLIC_AT; the ranks above it stay fixed.
# Rank 2 costs a class-1 / 2 molecule its second place when the candidate is wrong (16 % of the board's molecules have
# their answer there); from rank 3 down the board holds 0.004 in all, so a wrong candidate there costs almost nothing.
FRIGID_PUBLIC_AT = 2
from collections import Counter, deque
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time


def merge_frigid_public(sub, records, facts=None, at=2):
    """Merge only the first generated candidate at rank `at`, using connectivity-key deduplication."""
    if at < 2:
        raise ValueError("Rank 1 is never replaced")
    head_n = at - 1
    if facts is None:
        from functools import lru_cache
        from rdkit import Chem
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula

        @lru_cache(maxsize=100000)
        def facts(smiles):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None, 0, None
            key = (Chem.MolToInchiKey(mol) or "")[:14]
            return key or None, mol.GetNumHeavyAtoms(), CalcMolFormula(mol)

    report = dict(rows=len(sub), generated_molecules=0, valid_generated=0, inserted=0, moved=0, kept=0)
    output = []
    for mid, joined in zip(sub.molecule_id.astype(str), sub.smiles):
        old = [s for s in joined.split(";") if s]
        if not 1 <= len(old) <= 25:
            raise ValueError(f"Invalid baseline candidate count for {mid}: {len(old)}")
        record = records.get(mid)
        preds = record.get("preds", []) if record and record.get("status") == "ok" else []
        new = old
        if preds:
            report["generated_molecules"] += 1
            candidate, _, similarity = preds[0]
            key, heavy, formula = facts(candidate)
            if key is not None:
                report["valid_generated"] += 1
            keys = [facts(s)[0] for s in old]
            similarity = float(similarity)
            same_formula = not record.get("formula") or formula == record["formula"]
            if (key is not None and len(old) >= max(2, head_n) and math.isfinite(similarity) and 0.7 <= similarity <= 1.0
                    and heavy <= 30 and same_formula and key not in keys[:max(2, head_n)]):
                head = old[:head_n]
                seen = {k if k is not None else s for s, k in zip(head, keys[:head_n])} | {key}
                rest = []
                for s, k in zip(old[head_n:], keys[head_n:]):
                    identity = k if k is not None else s
                    if identity not in seen:
                        seen.add(identity)
                        rest.append(s)
                new = (head + [candidate] + rest)[:25]
                report["moved" if key in keys else "inserted"] += 1
            else:
                report["kept"] += 1
        if new[:head_n] != old[:head_n]:
            raise AssertionError(f"A rank above {at} changed for {mid}")
        output.append(";".join(new))
    result = sub.copy()
    result["smiles"] = output
    report["top1_changed"] = 0
    return result, report


def finish_frigid_public(state):
    import pandas as pd
    proc, root = state["proc"], Path(state["root"])
    remaining = max(0.0, state["deadline"] + 300 - time.time())
    try:
        proc.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait(timeout=10)
        raise RuntimeError("FRIGID watcher/runner exceeded its deadline; refusing a baseline-only submission")
    log = Path(state["log"])
    loaded = False
    tail = deque(maxlen=25)
    if log.is_file():
        with log.open(errors="replace") as handle:
            for line in handle:
                loaded = loaded or "FRIGID_PUBLIC_MODELS_LOADED" in line
                tail.append(line.rstrip())
    print("FRIGID_PUBLIC_LOG_TAIL\n" + "\n".join(tail), flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FRIGID failed with exit {proc.returncode}; inspect {log}")
    status_file = Path(state["status"])
    if not status_file.is_file():
        raise RuntimeError("FRIGID watcher produced no status report")
    status = json.loads(status_file.read_text())
    if status.get("phase") == "no_eligible" and status.get("eligible_molecules") == 0:
        print("FRIGID_PUBLIC_NO_ELIGIBLE", json.dumps(status), flush=True)
        return
    if status.get("phase") != "finished" or status.get("child_returncode") != 0 or not loaded:
        raise RuntimeError(f"FRIGID did not confirm trained model loading and a successful runner: {status}")
    records, counts = {}, Counter()
    if not Path(state["out"]).is_file():
        raise RuntimeError("FRIGID returned no generation JSONL")
    for line in Path(state["out"]).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if "molecule_id" not in record:
            continue
        counts[str(record.get("status", "unknown"))] += 1
        records[str(record["molecule_id"])] = record
    sub_path = root / "submission.csv"
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    result, report = merge_frigid_public(sub, records, at=FRIGID_PUBLIC_AT)
    report["at"] = FRIGID_PUBLIC_AT
    report.update(statuses=dict(counts), eligible_molecules=status.get("eligible_molecules"),
                  loaded_models=True, child_returncode=proc.returncode)
    (root / "frigid_public_merge_report.json").write_text(json.dumps(report, indent=1))
    if report["valid_generated"] == 0:
        raise RuntimeError(f"FRIGID completed without any valid generated structure; refusing baseline-only submission: {report}")
    shutil.copy2(sub_path, root / "submission_before_frigid_public.csv")
    temporary = sub_path.with_suffix(".frigid-public.tmp")
    result.to_csv(temporary, index=False)
    temporary.replace(sub_path)
    print("FRIGID_PUBLIC_MERGE", json.dumps(report), flush=True)


if __name__ == "__main__":
    finish_frigid_public(FRIGID_PUBLIC)
