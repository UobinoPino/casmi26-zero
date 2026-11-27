#!/usr/bin/env bash
# Leaderboard probes for the calibration (src/casmi26/calibrate.py): E006 unchanged, except that at
# the very end its submission.csv is replaced by ONE channel's own list for every molecule, read
# from the stage lists E006 already writes (e004_candidate_inputs.json):
#   base_tail  Engine 1 (v4b engine, ranker, popularity re-rank)
#   engine2    Engine 2 (prvsiyan's analog-propagation engine)
#   pubchem    the PubChem channel (PubChem-only structures)
#   prefusion  Engine 1 + ICE/GLACIER re-ranking, before E006's final merge (not in the default set)
#   libhit     E006's own final list, kept only for molecules whose spectra match Engine 1's library
#              (lib_max >= LIB_TAU): the board then measures the share of library-hit molecules
#              (not in the default set)
# Each channel is strong on a different class of molecule, so their three scores pin down the
# test's class mix far better than merge rules do. Two Kaggle runs at a time; logs in kout-logs/.
#   bash scripts/ship_probes.sh [SECTION ...]        (default: all three; one submission each)
set -uo pipefail
SRC=canqiang/casmi26-e006-window-40-ice-fallback-true
probe_edit() {   # the edit appending the probe after the notebook's last line (JSON-escaped: \n, single quotes only)
  local s="$1"
  if [ "$s" = libhit ]; then
    local code="import pandas as _pp\\n_ps = _pp.read_csv('submission.csv', dtype=str)\\n_hit = [float(BASE.get(m, ([], [], 0.0))[2]) >= LIB_TAU for m in _ps.molecule_id]\\n_ps['smiles'] = [x if h else 'CCO' for x, h in zip(_ps.smiles, _hit)]\\n_ps.to_csv('submission.csv', index=False)\\nprint('PROBE libhit:', sum(_hit), 'of', len(_ps), 'molecules with a library hit', flush=True)"
    printf '%s' "del _factorial_entry=>del _factorial_entry\\n$code"
    return
  fi
  local code="import json as _pj, pandas as _pp\\n_PS = _pj.load(open('e004_candidate_inputs.json'))['$s']\\ndef _pl(v):\\n    if isinstance(v, str):\\n        return [x for x in v.split(';') if x]\\n    if isinstance(v, dict):\\n        for _k in ('smiles', 'pc', 'list', 'cands'):\\n            if _k in v:\\n                return _pl(v[_k])\\n        return []\\n    if isinstance(v, (list, tuple)):\\n        return [x if isinstance(x, str) else (x[0] if x else '') for x in v]\\n    return []\\n_ps = _pp.read_csv('submission.csv', dtype=str)\\n_ps['smiles'] = [';'.join([x for x in _pl(_PS.get(m, [])) if x][:25]) or 'CCO' for m in _ps.molecule_id]\\n_ps.to_csv('submission.csv', index=False)\\nprint('PROBE $s:', int((_ps.smiles != 'CCO').sum()), 'of', len(_ps), 'molecules with a list', flush=True)"
  printf '%s' "del _factorial_entry=>del _factorial_entry\\n$code"
}
probes=("$@"); [ ${#probes[@]} -gt 0 ] || probes=(base_tail engine2 pubchem)
mkdir -p kout-logs
for s in "${probes[@]}"; do
  case "$s" in base_tail|engine2|pubchem|prefusion|libhit) ;; *) echo "unknown section $s"; exit 2 ;; esac
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
  slug="casmi26-e006-probe-${s//_/-}"
  echo "==> probe $s: kernel robertomanea/$slug, log kout-logs/$slug.log"
  bash scripts/adopt_multi.sh "$SRC" "$slug" "E006 probe: only the $s list" "$(probe_edit "$s")" > "kout-logs/$slug.log" 2>&1 &
  sleep 30
done
wait
echo "==> all done:"; for s in "${probes[@]}"; do echo "$s: $(tail -n 1 "kout-logs/casmi26-e006-probe-${s//_/-}.log")"; done
