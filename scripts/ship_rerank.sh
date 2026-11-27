#!/usr/bin/env bash
# Submit E006 with the unified reranker at the end (casmi26.rerank, model and code in the PRIVATE
# dataset robertomanea/casmi26-rerank, uploaded by cluster/rerank_ship.sh). Two edits to E006:
#   1. Engine 1 also saves its candidates, ranker inputs and scores per molecule to /tmp/e1dump
#      (the same lines as kagglenb's e1-dump patch, which made the training rows)
#   2. after the notebook's last line, the reranker rewrites submission.csv from E006's own lists
#      (final, before the final merge, Engine 2, PubChem channel) and Engine 1's; molecules with a
#      library hit (lib_max >= LIB_TAU, which the offline cases never contain) keep E006's list.
# Engine 1's dump line imports os itself (__import__('os')): on Kaggle the notebook has no _os alias
# (kagglenb's prologue adds one on the cluster).
# Its log line "RERANK: ..." says how many molecules changed their first candidate.
#   bash scripts/ship_rerank.sh [SLUG_SUFFIX]
set -euo pipefail
sfx="${1:-ranks}"
A='                score = rank_score(np.concatenate([X, F], 1), list(FEATURES) + list(names))'
DUMP='\n                __import__('"'"'os'"'"').makedirs('"'"'/tmp/e1dump'"'"', exist_ok=True); np.savez_compressed(__import__('"'"'os'"'"').path.join('"'"'/tmp/e1dump'"'"', f'"'"'{mid}.npz'"'"'), X=np.concatenate([X, F], 1).astype(np.float32), names=np.array(list(FEATURES) + list(names)), smiles=np.array([str(s) for s in C.smiles]), score=np.asarray(score, np.float32))'
EPI='\nimport os as _ro, sys as _rs, glob as _rg, pandas as _rp'
EPI+='\n_rm = sorted(_rg.glob('"'"'/kaggle/input/casmi26-rerank/**/model.txt'"'"', recursive=True) + _rg.glob('"'"'/kaggle/input/datasets/robertomanea/casmi26-rerank/**/model.txt'"'"', recursive=True))[0]'
EPI+='\n_rs.path.insert(0, _ro.path.dirname(_rm))'
EPI+='\nfrom casmi26.rerank import apply_dir as _rad'
EPI+='\n_rk = {m for m in _rp.read_csv('"'"'submission.csv'"'"', dtype=str).molecule_id if float(BASE.get(m, ([], [], 0.0))[2]) >= LIB_TAU}'
EPI+='\n_rad('"'"'.'"'"', '"'"'/tmp/e1dump'"'"', _rm, '"'"'submission.csv'"'"', keep=_rk)'
ADD_DATASETS="robertomanea/casmi26-rerank" bash "$(dirname "$0")/adopt_multi.sh" canqiang/casmi26-e006-window-40-ice-fallback-true \
  "casmi26-e006-rerank-$sfx" "E006 + unified reranker ($sfx)" "$A=>$A$DUMP" "del _factorial_entry=>del _factorial_entry$EPI"
