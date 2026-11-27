# ===== m4a same-formula isomer re-ranking (ours; rr3-style FREEZE), before the external-library promotion =====
# For each processed molecule with no strong library match (library_max < 0.9): the candidates in ranks 1-10 that share
# the leader's formula and are NOT training-set structures (training-set candidates keep their slots, as rr3 does) are
# re-ordered among their own slots by z(-log rank) + ISO_ALPHA * z(m4a log-likelihood). The log-likelihood is m4a's
# (robertomanea/casmi26-ms2mol) teacher-forced, length-normalised log-probability of the candidate's SMILES given the
# molecule's spectra (peak tokens built under that formula), computed in a subprocess. Skipped past 8.3 h of session;
# any error restores the previous submission.csv.
ISO_ON, ISO_ALPHA, ISO_TOPK, ISO_LIB_TAU, ISO_LIMIT_H, ISO_BUDGET_S = True, 1.0, 10, 0.9, 8.3, 1200
import json as _json, subprocess as _sp, sys as _sys, time as _time
import numpy as _np, pandas as _pd
from pathlib import Path as _P

ISO_SCRIPT = r'''
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
pkg = Path(sys.argv[1]); sys.path[:0] = [str(pkg), str(pkg / "diffms_src")]
import ms2mol as mm
from ms2mol_kaggle import molecules
from src.mist.utils.spectra_utils import get_output_dict
jobs = json.load(open(sys.argv[2])); test = pd.read_parquet(sys.argv[3]); out = sys.argv[4]; budget = float(sys.argv[5])
dev = "cuda" if torch.cuda.is_available() else "cpu"
model, vocab = mm.load_model(pkg / "model.pt", dev)
adducts = mm.model_adducts(model) if mm.uses_meta(model) else ["[M+H]+", "[M+Na]+"]
mols = molecules(test[test.molecule_id.astype(str).isin(set(jobs))], adducts)
res, t0, n = {}, time.time(), 0
with torch.no_grad():
    for mid, groups in jobs.items():
        if time.time() - t0 > budget:
            break
        if mid not in mols:
            continue
        add, prec, arr, (inst, ce) = mols[mid]
        meta = mm.meta_vec(add, inst, "enveda", ce, adducts) if mm.uses_meta(model) else None
        for form, smis in groups:
            sub = get_output_dict(mid, arr, form, "ppm", 15.0, mm.MIST_ION.get(add, add))
            x = torch.from_numpy(mm.peak_tokens(sub, mm.formula_vec(form), meta))[None].to(dev)
            mask = torch.zeros(1, x.shape[1], dtype=torch.bool, device=dev)
            mem = model.encode(x, mask)
            ids = [vocab.encode(mm.plain_smiles(s) or "", strict=False) for s in smis]
            ok = [(s, i) for s, i in zip(smis, ids) if i is not None]
            if not ok:
                continue
            L = max(len(i) for _, i in ok)
            y = torch.full((len(ok), L), mm.PAD, dtype=torch.long)
            for k, (_, i) in enumerate(ok):
                y[k, :len(i)] = torch.tensor(i)
            y = y.to(dev)
            logits = model.decode(y[:, :-1], mem.expand(len(ok), -1, -1), mask.expand(len(ok), -1))
            lp = F.log_softmax(logits.float(), -1).gather(-1, y[:, 1:, None])[..., 0]
            valid = (y[:, 1:] != mm.PAD).float()
            ll = ((lp * valid).sum(1) / valid.sum(1).clamp(min=1) ** 0.6).cpu().numpy()
            res.setdefault(mid, {}).update({s: float(v) for (s, _), v in zip(ok, ll)})
        n += 1
json.dump(res, open(out, "w"))
print("ISO scored", n, "molecules in", round(time.time() - t0, 1), "s on", dev, flush=True)
'''


def _iso_z(v):
    v = _np.asarray(v, float); m = _np.isfinite(v); o = _np.zeros(len(v))   # unscored: neutral
    if m.sum() > 1 and v[m].std() > 1e-12:
        o[m] = (v[m] - v[m].mean()) / v[m].std()
    return o


def _iso_reorder(toks, slots, ll, alpha):
    """toks: the list; slots: 0-based positions re-ordered among themselves; ll: m4a score per slot (nan = none)."""
    cand = [toks[i] for i in slots]
    sc = _iso_z(-_np.log(_np.asarray(slots, float) + 1.0)) + alpha * _iso_z(ll)
    order = _np.argsort(-sc, kind='stable')
    out = list(toks)
    for i, j in zip(slots, order):
        out[i] = cand[j]
    return out


def _iso_overlay():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    root = _P('/kaggle/working'); sp = root / 'submission.csv'
    if not ISO_ON:
        return print('[iso] off')
    if _time.time() - NB_T0 > ISO_LIMIT_H * 3600:
        return print(f'[iso] skipped: session past {ISO_LIMIT_H} h')
    pkg = next((p.parent for p in _P('/kaggle/input').rglob('ms2mol_kaggle.py')), None)
    evp, qp = root / 'frozen_candidate_evidence.parquet', root / 'effective_query_spectra.parquet'
    if pkg is None or not evp.is_file() or not qp.is_file():
        return print('[iso] skipped: package or pipeline evidence missing', pkg, evp.is_file(), qp.is_file())
    control = sp.read_bytes()
    try:
        sub = _pd.read_csv(sp, dtype=str, keep_default_na=False)
        ev = _pd.read_parquet(evp, columns=['molecule_id', 'library_max', 'processed'])
        ev['molecule_id'] = ev.molecule_id.astype(str)
        libmax = ev.groupby('molecule_id').library_max.max().to_dict()
        processed = set(ev.loc[ev.processed.astype(bool), 'molecule_id'])
        trk = set(_pd.read_parquet(COMP / 'train.parquet', columns=['inchikey14']).inchikey14.astype(str))
        info = {}
        def facts(s):
            if s not in info:
                m = Chem.MolFromSmiles(s)
                info[s] = (CalcMolFormula(m), Chem.MolToInchiKey(m)[:14]) if m is not None else (None, None)
            return info[s]
        dry = not IS_RERUN   # commit run: the visible molecules all have library matches, so score them with the
        plan, jobs = {}, {}  # gates relaxed, print the result, and leave the answers as they are
        for mid, ans in zip(sub.molecule_id.astype(str), sub.smiles):
            toks = ans.split(';')
            if mid not in processed or len(toks) < 2 or (libmax.get(mid, 0.0) >= ISO_LIB_TAU and not dry):
                continue
            f0 = facts(toks[0])[0]
            if f0 is None:
                continue
            slots = [i for i, s in enumerate(toks[:ISO_TOPK]) if facts(s)[0] == f0 and (dry or facts(s)[1] not in trk)]
            if len(slots) >= 2:
                plan[mid] = slots; jobs[mid] = [[f0, [toks[i] for i in slots]]]
        print(f'[iso] {"dry run: " if dry else ""}{len(jobs)} lists with >= 2 free same-formula candidates in ranks 1-{ISO_TOPK}', flush=True)
        if not jobs:
            return
        (root / 'iso_jobs.json').write_text(_json.dumps(jobs)); (root / 'iso_score.py').write_text(ISO_SCRIPT)
        left = ISO_LIMIT_H * 3600 + 900 - (_time.time() - NB_T0)
        budget = max(60.0, min(ISO_BUDGET_S, left - 120))
        r = _sp.run([_sys.executable, str(root / 'iso_score.py'), str(pkg), str(root / 'iso_jobs.json'), str(qp),
                     str(root / 'iso_scores.json'), str(budget)], capture_output=True, text=True, timeout=budget + 300)
        print((r.stdout or '')[-1500:], (r.stderr or '')[-1500:], flush=True)
        scores = _json.loads((root / 'iso_scores.json').read_text())
        if dry:
            n_ok = sum(_np.isfinite(list(v.values())).sum() >= 2 for v in scores.values())
            return print(f'[iso] dry run (commit): {len(scores)} of {len(jobs)} lists scored, {n_ok} with >= 2 scores; answers unchanged', flush=True)
        rows, moved, lead = [], 0, 0
        for mid, ans in zip(sub.molecule_id.astype(str), sub.smiles):
            toks = ans.split(';')
            if mid in plan and mid in scores:
                slots = plan[mid]
                ll = [scores[mid].get(toks[i], _np.nan) for i in slots]
                if _np.isfinite(ll).sum() >= 2:
                    new = _iso_reorder(toks, slots, ll, ISO_ALPHA)
                    moved += new != toks; lead += new[0] != toks[0]
                    toks = new
            rows.append((mid, ';'.join(toks)))
        out = _pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
        assert out.molecule_id.tolist() == sub.molecule_id.tolist()
        assert out.smiles.map(lambda s: 1 <= len(s.split(';')) <= 25 and len(s.split(';')) == len(set(s.split(';')))).all()
        out.to_csv(root / 'submission_iso_stage.csv', index=False)
        _P(root / 'submission_iso_stage.csv').replace(sp)
        _P(root / 'iso_report.json').write_text(_json.dumps(dict(lists=len(jobs), scored=len(scores), moved=int(moved),
                                                                 rank1_changed=int(lead), alpha=ISO_ALPHA)))
        print(f'[iso] scored {len(scores)} lists; re-ordered {moved}; rank 1 changed in {lead}', flush=True)
    except Exception as exc:
        sp.write_bytes(control)
        print('[iso] failed, previous answers kept:', repr(exc)[:400], flush=True)


_iso_overlay()
