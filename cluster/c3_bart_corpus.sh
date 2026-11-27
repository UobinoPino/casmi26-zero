#!/usr/bin/env bash
# Decoder line (BART), step B0, CPU only: the pre-training corpus. c3.py bart-corpus takes every training structure, the
# candidate pools' structures (first pool; COCONUT, ChEBI / LIPID MAPS, PubChemLite) and a sample of the 67M library's
# index (cluster/c3_np67idx.sh) that follows the training structures' mass distribution, drops the K3 molecules and the c3r structures
# (the offline test of the decoder), and writes for each structure its SMILES, formula and the selected bits of our
# fingerprint model's target fingerprint, in shuffled shards; plus the model's per-bit errors on K3 (fp_noise.npz),
# the noise of the pre-training.
#   bash cluster/submit.sh --name c3bartc --host gpu01 --cpus 28 --mem 64 --hours 6 --no-stage -- bash cluster/c3_bart_corpus.sh
#   C3B_N=12000000 structures from the library | C3B_MATCH=1 its sample follows the training masses | C3B_HEAVY=60
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"
export KP_TAG=-v4
source "$here/kp_common.sh"                 # kenv, train, code, F, ds, P
C="$R0/c3"; X="/scratch_local/$USER/c3"; O="$X/bart/corpus"; mkdir -p "$O"
ix="$X/np67idx/np67_index.parquet"
[ -s "$ix" ] || { echo "no $ix on $(hostname): cluster/c3_np67idx.sh builds it (run with --host gpu01)" >&2; exit 1; }
echo "[$(date -Is)] c3_bart_corpus on $(hostname): index $ix -> $O"
pools=(); [ -s "$ds/casmi26-v2-pool/pool_meta.parquet" ] && pools+=("pool1=$ds/casmi26-v2-pool/pool_meta.parquet")
[ -s "$W/pool2.parquet" ] && pools+=("pool2=$W/pool2.parquet")      # COCONUT, ChEBI / LIPID MAPS, PubChemLite (cluster/c3.sh)
echo "pools: ${pools[*]:-NONE FOUND (only the training structures and the library)}"; df -h "$X" | tail -1
if [ ! -s "$O/corpus.json" ]; then
  rm -f "$O"/part-*.parquet
  PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" "$here/c3.py" bart-corpus --set "$C/c3_set.parquet" --index "$ix" --train "$train" \
    --keys "$CASMI_REPO/src/casmi26/c3r_keys.txt" --fp-npz "$F.npz" --fp-csv "$F.csv" --code "$code" \
    --bits "$ds/casmi26-v2-pool/fp_bits.npy" --out "$O" --pool "${pools[@]}" --n "${C3B_N:-12000000}" --match-mass "${C3B_MATCH:-1}" --max-heavy "${C3B_HEAVY:-60}" \
    --procs "$((P > 4 ? P - 2 : 2))" 2>&1 | tee "$C/bart_corpus.log"
fi
[ -s "$O/corpus.json" ] || { echo "the corpus was not written" >&2; exit 1; }
cat "$O/corpus.json"; echo; du -sh "$O"; ls "$O" | head -5
echo "[$(date -Is)] c3_bart_corpus done"
