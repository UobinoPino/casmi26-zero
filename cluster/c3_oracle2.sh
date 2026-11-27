#!/usr/bin/env bash
# Class 3, second FRIGID measurement (cluster/c3_oracle.py), on the 160 molecules of the first one. The first said:
# true fingerprint -> the answer for 55 % (74 % up to 30 heavy atoms); fingerprint at Tanimoto 0.61 -> 30 %. Missing:
# where a real encoder stands on that curve, and what a shorter generation costs. One experiment per L4:
#   GPU 0   mist     the public MIST encoder (CANOPUS 2M augmented, Zenodo 23303289, MIT; never saw this instrument)
#                    on the molecules' own spectra, the answer's formula, then FRIGID. Its fingerprint's Tanimoto to
#                    the true one is in the log: the real point on the curve, before any training of ours.
#   GPU 1   keep050  the true fingerprint degraded to Tanimoto ~0.33, then
#           att30    the true fingerprint with 30 generation rounds instead of 100 (the Kaggle time budget)
# Every run writes one line per molecule as it goes; a rerun continues. Needs the node where c3.sh built the FRIGID
# environment and where c3_oracle.sh ran (gpu01).
#   bash cluster/submit.sh --name c3o2 --host gpu01 --gpus 2 --cpus 16 --mem 64 --hours 8 --no-stage -- bash cluster/c3_oracle2.sh
#   C3O_HOURS=6.5 generation budget | C3O_MIST=/path/mist_canopus_aug.ckpt (a copy already on the node: no download)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"
export KP_TAG=-v4
source "$here/kp_common.sh"                 # kenv, train, P
C="$R0/c3"; X="/scratch_local/$USER/c3"; O="$C/oracle"
c3py() { PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" "$here/c3.py" "$@"; }
mols="$O/oracle_mols.tsv"
[ -s "$mols" ] || { echo "no $mols: run cluster/c3_oracle.sh first" >&2; exit 1; }
A="$X/frigid_assets"; site="$X/frigid_site"; fenv="$(ls -d "$X"/fenv-* 2>/dev/null | head -1)"
[ -f "$A/DLM.ckpt" ] && [ -x "$fenv/bin/python" ] && [ -d "$site" ] || { echo "the FRIGID environment is not on $(hostname)" >&2; exit 1; }
echo "[$(date -Is)] c3_oracle2 on $(hostname); results $O"

# ---- the public MIST checkpoint, checked against the official release's SHA-256
SHA=9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195
mist="${C3O_MIST:-$X/mist_canopus_aug.ckpt}"
ok() { [ -s "$mist" ] && [ "$(sha256sum "$mist" | cut -d' ' -f1)" = "$SHA" ]; }
if ! ok; then
  curl -sSL --retry 5 -o "$mist.part" "https://zenodo.org/records/23303289/files/mist_canopus_aug.ckpt?download=1" && mv "$mist.part" "$mist"
fi
if ok; then echo "MIST checkpoint $mist: checksum right"; else
  echo "MIST checkpoint missing or wrong checksum at $mist: copy outputs/frigid-public/downloads/mist_canopus_aug.ckpt from the" >&2
  echo "laptop to that path (scp) and run again. The two GPU-1 experiments run anyway." >&2
  mist=""
fi
[ -s "$O/oracle_spectra.parquet" ] || c3py oracle-spectra --mols "$mols" --queries "$R0/kp/queries.parquet" --train "$train" \
  --out "$O/oracle_spectra.parquet" || exit 1

dl="$(python3 -c "import time; print(time.time() + ${C3O_HOURS:-6.5} * 3600)")"
run() {   # gpu, name, extra arguments
  local g="$1" n="$2"; shift 2
  CUDA_VISIBLE_DEVICES="$g" PYTHONPATH="$site" HF_HUB_OFFLINE=1 HF_HUB_CACHE="$X/frigid_safes" \
    "$fenv/bin/python" "$here/c3_oracle.py" --assets "$A" --mols "$mols" --out "$O/$n.jsonl" --deadline "$dl" "$@" > "$O/$n.log" 2>&1
}
ngpu="$(nvidia-smi -L 2>/dev/null | wc -l)"; g1=1; [ "$ngpu" -ge 2 ] || g1=0
if [ -n "$mist" ]; then
  run 0 mist --encoder "$mist" --spectra "$O/oracle_spectra.parquet" --features "$here" & p0=$!
  [ "$ngpu" -ge 2 ] || wait "$p0"
fi
( run "$g1" keep050 --keep 0.5; run "$g1" att30 --max-attempts 30 ) & p1=$!
wait "$p1"; [ -n "${p0:-}" ] && wait "$p0"
for n in mist keep050 att30; do [ -f "$O/$n.log" ] && { echo "== $O/$n.log"; grep -E '"event"|Traceback|Error' "$O/$n.log" | tail -n 5; }; done
[ -s "$O/mist.jsonl" ] && { echo "== MIST: why molecules got no fingerprint"; grep -o '"error": "[^"]*' "$O/mist.jsonl" | cut -c1-90 | sort | uniq -c | sort -rn | head -8; }
fs=(); for n in exact keep075 keep050 att30 mist; do [ -s "$O/$n.jsonl" ] && fs+=("$O/$n.jsonl"); done
c3py oracle-score --mols "$mols" --preds "${fs[@]}" 2>&1 | tee "$C/oracle2.log"
echo "[$(date -Is)] c3_oracle2 done"
