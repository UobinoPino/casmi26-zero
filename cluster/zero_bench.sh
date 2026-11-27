#!/usr/bin/env bash
# The bench of the new pipeline, first measurement: the two database lanes (known structures, PubChem) ordered by the
# encoder alone, in worlds B, C and D (src/casmi26/zero/lanes.py and bench.py).
#   needs  the split (zero_prep.sh), the encoder's fold copy (zero_enc.sh: panel_pred_fold.npz and enc_fold.pt in
#          $CASMI_RESULTS/zero/enc), COCONUT and the whole PubChem table (zero_db.sh)
#   gives  $CASMI_RESULTS/zero/bench: the lanes' proposals, the lists, reach.csv, bench.json; the log ends with the
#          lines to read (ZBENCH): MRR@25 by world and role, where the answer stands in the whole PubChem window, the
#          leaks (must be 0)
# The PubChem table may live on one node's scratch (zero_db.sh's log says where), and only that node reads it. From the
# login node, this queues the job on a node that sees the table (every option after --submit goes to submit.sh):
#   bash cluster/zero_bench.sh --submit [--after JOBID]
# Without the PubChem table the job still measures the known structures (world B) and says what is missing.
# ZENC_RUN=name reads zero/enc-name and writes zero/bench-name; ZBENCH_ORDER=logit|both|fp|emb, ZBENCH_WORLDS=B,C,D,E.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
DBW="/work/$USER/casmi-data/zero-db"; DBS="/scratch_local/$USER/zero-db"

if [ "${1:-}" = "--submit" ]; then
  shift
  opts=(); keep=()
  if [ ! -s "$DBW/pubchem_smiles.parquet" ]; then   # not on /work: the node zero_db.sh ran on has it on its scratch
    line="$(grep -h "zero_db on .*: databases in " "$CASMI_RESULTS"/logs/zdb.*.log 2>/dev/null | tail -1)"
    if [ -z "$line" ]; then
      echo "no log of cluster/zero_db.sh in $CASMI_RESULTS/logs: without its PubChem table the bench measures the known structures only"
    else
      node="$(sed -E 's/.*zero_db on ([^ :]+): databases in ([^ ]+).*/\1/' <<<"$line")"; node="${node%%.*}"
      dir="$(sed -E 's/.*zero_db on ([^ :]+): databases in ([^ ]+).*/\2/' <<<"$line")"
      case "$dir" in
        /work/*) echo "zero_db.sh writes the PubChem table to $dir: any node reads it" ;;
        *) opts+=(--host "$node"); echo "the PubChem table is on the scratch of $node ($dir): the bench is queued on that node" ;;
      esac
    fi
  fi
  for v in ZENC_RUN ZBENCH_ORDER ZBENCH_WORLDS ZBENCH_ARGS; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zbench --cpus 28 --mem 64 --hours 3 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_bench.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; E="$CASMI_RESULTS/zero/enc${run:+-$run}"; O="$CASMI_RESULTS/zero/bench${run:+-$run}"
P="${CASMI_CPUS:-16}"
mkdir -p "$O"
echo "[$(date -Is)] zero_bench on $(hostname): $P cores, encoder $E, results $O"
[ -s "$F/molecules.parquet" ] || { echo "ZBENCH FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
[ -s "$E/panel_pred_fold.npz" ] || { echo "ZBENCH FAILED: no panel_pred_fold.npz in $E: the encoder's fold copy did not finish (grep -h 'ZENC' $CASMI_RESULTS/logs/zenc.*.log)"; exit 2; }
[ -s "$E/enc_fold.pt" ] || echo "ZBENCH warning: no enc_fold.pt in $E: the fingerprint score only"

co=""; for f in "$DBW/coconut.parquet" "$DBS/coconut.parquet" "/scratch_local/$USER/zero-enc/coconut.parquet" "$HOME/casmi-db/coconut.parquet"; do [ -s "$f" ] && { co="$f"; break; }; done
pc=""; for f in "$DBW/pubchem_smiles.parquet" "$DBS/pubchem_smiles.parquet"; do [ -s "$f" ] && { pc="$f"; break; }; done
[ -n "$co" ] && echo "COCONUT: $co" || echo "ZBENCH warning: no COCONUT table on $(hostname): the known structures are the training file's only"
if [ -n "$pc" ]; then echo "PubChem: $pc"
else
  where="$(grep -h "zero_db on .*: databases in " "$CASMI_RESULTS"/logs/zdb.*.log 2>/dev/null | tail -1 | sed -E 's/.*(zero_db on [^ ]+ databases in [^ ]+).*/\1/')"
  echo "ZBENCH warning: no PubChem table visible from $(hostname) ($DBW, $DBS${where:+; $where}): the PubChem lane is empty, only world B is measured"
fi

if zero_env; then py=("$ZPY")
else echo "ZBENCH warning: the environment with torch could not be built on $(hostname): the fingerprint score only"; py=(uv run python); fi
# shellcheck disable=SC2086
"${py[@]}" -m casmi26.zero.lanes --folds "$F" --pred "$E/panel_pred_fold.npz" --ckpt "$E/enc_fold.pt" ${co:+--coconut "$co"} ${pc:+--pubchem "$pc"} \
  --out "$O" --procs "$P" --worlds "${ZBENCH_WORLDS:-B,C,D}" --order "${ZBENCH_ORDER:-logit}" ${ZBENCH_ARGS:-} \
  || { echo "ZBENCH FAILED: the lanes (see the lines above)"; exit 1; }
ls -lh "$O"
echo "ZBENCH results: $O"
echo "[$(date -Is)] zero_bench done"
