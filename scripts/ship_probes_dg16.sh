#!/usr/bin/env bash
# Single-channel board probes on the new base (dmitriigluzdov V16, board 0.464), for its calibration:
# V16 unchanged, then, in a cell added after its last one (after its rank-2 placement and its final
# receipt, which check the submission's hash), submission.csv is replaced by ONE channel's own list
# from the stage lists V16 writes (e004_candidate_inputs.json):
#   base_tail  Engine 1    engine2  Engine 2 (now with PubChemLite)    pubchem  the PubChem channel
#   prefusion  Engine 1 + ICE/GLACIER before the final merge
#   libhit     V16's own list, kept only for molecules whose spectra match Engine 1's library
#              (lib_max >= LIB_TAU), others get a placeholder: the board then measures the library-hit share
#   pcdeep     the PubChem channel's ranks 26-50 (the channel lists 50: K = 25 -> 50 in its code)
#   e2deep     Engine 2's ranks 26-40 (its lists hold 40)
# Two Kaggle runs at a time; one submission each. Logs in kout-logs/.
#   bash scripts/ship_probes_dg16.sh [SECTION ...]        (default: base_tail engine2 pubchem)
set -uo pipefail
NB=experiments/kaggle/nb/dg-v16.ipynb
DG="dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets dmitriigluzdov/casmi26-pubchem-popularity-prior dmitriigluzdov/casmi26-natural-product-panel-benchmark dmitriigluzdov/casmi26-natural-product-knowledge-table dmitriigluzdov/casmi26-fold-safe-fpnet"
probes=("$@"); [ ${#probes[@]} -gt 0 ] || probes=(base_tail engine2 pubchem)
mkdir -p kout-logs
for s in "${probes[@]}"; do
  sec="$s" lo=0 hi=25 edits=()
  case "$s" in
    base_tail|engine2|pubchem|prefusion) ;;
    libhit) ;;
    pcdeep) sec=pubchem lo=25 hi=50; edits=("K = 25=>K = 50") ;;
    e2deep) sec=engine2 lo=25 hi=40 ;;
    *) echo "unknown section $s"; exit 2 ;;
  esac
  cell="kout-logs/probe-dg16-$s.py"
  if [ "$s" = libhit ]; then
    cat > "$cell" <<PYCELL
# board probe: V16's list only for library-hit molecules (scripts/ship_probes_dg16.sh)
import pandas as _pp
_ps = _pp.read_csv('submission.csv', dtype=str)
_hit = [float(BASE.get(m, ([], [], 0.0))[2]) >= LIB_TAU for m in _ps.molecule_id]
_ps['smiles'] = [x if h else 'CCO' for x, h in zip(_ps.smiles, _hit)]
_ps.to_csv('submission.csv', index=False)
print('PROBE libhit:', sum(_hit), 'of', len(_ps), 'molecules with a library hit', flush=True)
PYCELL
  else
  cat > "$cell" <<PYCELL
# board probe: only the $s list (scripts/ship_probes_dg16.sh)
import json as _pj, pandas as _pp
_PS = _pj.load(open('e004_candidate_inputs.json'))['$sec']
def _pl(v):
    if isinstance(v, str):
        return [x for x in v.split(';') if x]
    if isinstance(v, dict):
        for _k in ('smiles', 'pc', 'list', 'cands'):
            if _k in v:
                return _pl(v[_k])
        return []
    if isinstance(v, (list, tuple)):
        return [x if isinstance(x, str) else (x[0] if x else '') for x in v]
    return []
_ps = _pp.read_csv('submission.csv', dtype=str)
_ps['smiles'] = [';'.join([x for x in _pl(_PS.get(m, [])) if x][$lo:$hi]) or 'CCO' for m in _ps.molecule_id]
_ps.to_csv('submission.csv', index=False)
print('PROBE $s ($sec ranks $((lo + 1))-$hi):', int((_ps.smiles != 'CCO').sum()), 'of', len(_ps), 'molecules with a list', flush=True)
PYCELL
  fi
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
  slug="casmi26-dg16-probe-${s//_/-}"
  echo "==> probe $s: kernel robertomanea/$slug, log kout-logs/$slug.log"
  APPEND_CELL="$cell" DATASETS="$DG" bash scripts/adopt_file.sh dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures \
    "$slug" "dg16 probe: only the $s list" "$NB" "${edits[@]}" > "kout-logs/$slug.log" 2>&1 &
  sleep 30
done
wait
echo "==> all done:"; for s in "${probes[@]}"; do echo "$s: $(tail -n 1 "kout-logs/casmi26-dg16-probe-${s//_/-}.log")"; done
