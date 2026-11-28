#!/usr/bin/env bash
# Several encoders read as one (src/casmi26/zero/ensemble.py): the mean of their scores, written as the files of one
# run, so that the bench, Phase 1, lane 4 and the pack run on it with ZENC_RUN=ens as on any encoder.
#   needs  the split (zero_prep.sh); the fold copies of the runs (zero_enc.sh: zero/enc, called base here; zero_ab.sh
#          or ZENC_RUN=NAME zero_enc.sh: zero/enc-NAME); COCONUT (zero_db.sh) for the measure
#   gives  $CASMI_RESULTS/zero/enc-ens: enc_fold.pt, panel_pred_fold.npz, enc_all.pt (Kaggle's: each run's all copy,
#          its fold copy where no all copy was trained), enc_fold.json, ensemble_places.csv; the log ends with the
#          lines to read (ZENS): the answer's place among the known structures of its window by every run alone, by
#          all together and, with three runs or more, without each of them
# From the login node (every option after --submit goes to submit.sh):
#   ZENS_RUNS="base s1 k128" bash cluster/zero_ens.sh --submit [--after JOBID]
# A CPU job of minutes; nothing is trained and no run is changed. ZENS_NAME=other writes zero/enc-other (and the chain
# then takes ZENC_RUN=other); ZENS_ARGS: more options of the module.
# The whole is worth the chain only if it beats its best run by more than two runs of the same recipe differ.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
DBW="/work/$USER/casmi-data/zero-db"; DBS="/scratch_local/$USER/zero-db"

if [ "${1:-}" = "--submit" ]; then
  shift
  [ -n "${ZENS_RUNS:-}" ] || { echo 'set the runs to read as one: ZENS_RUNS="base s1 ..." bash cluster/zero_ens.sh --submit'; exit 2; }
  opts=(); keep=()
  if [ ! -s "$DBW/coconut.parquet" ] && [ ! -s "$HOME/casmi-db/coconut.parquet" ]; then   # COCONUT on one node's scratch: that node
    line="$(grep -h "zero_db on .*: databases in " "$CASMI_RESULTS"/logs/zdb.*.log 2>/dev/null | tail -1)"
    if [ -z "$line" ]; then
      echo "no COCONUT table on /work and no log of cluster/zero_db.sh in $CASMI_RESULTS/logs: the measure would be on the training file's structures only"
    else
      node="$(sed -E 's/.*zero_db on ([^ :]+): databases in ([^ ]+).*/\1/' <<<"$line")"; node="${node%%.*}"
      dir="$(sed -E 's/.*zero_db on ([^ :]+): databases in ([^ ]+).*/\2/' <<<"$line")"
      case "$dir" in
        /work/*) echo "zero_db.sh writes its tables to $dir: any node reads them" ;;
        *) opts+=(--host "$node"); echo "COCONUT is on the scratch of $node ($dir): the job is queued on that node" ;;
      esac
    fi
  fi
  for v in ZENS_RUNS ZENS_NAME ZENS_ARGS; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zens --cpus 8 --mem 32 --hours 2 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env "${keep[@]}" bash cluster/zero_ens.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
name="${ZENS_NAME:-ens}"
F="$CASMI_RESULTS/zero/folds"; O="$CASMI_RESULTS/zero/enc-$name"; P="${CASMI_CPUS:-8}"
echo "[$(date -Is)] zero_ens on $(hostname): $P cores, runs ${ZENS_RUNS:-none}, results $O"
[[ "$name" =~ ^[A-Za-z0-9_]+$ ]] && [ "$name" != base ] || { echo "ZENS FAILED: '$name' is not a name for the whole (letters, digits, _; not base)"; exit 2; }
runs=(); names=()
for r in ${ZENS_RUNS:-}; do
  [[ "$r" =~ ^[A-Za-z0-9_]+$ ]] || { echo "ZENS FAILED: '$r' is not a run name (base, or the NAME of zero/enc-NAME)"; exit 2; }
  [ "$r" != "$name" ] || { echo "ZENS FAILED: '$r' is the name the whole is written under (ZENS_NAME=other changes it)"; exit 2; }
  case " ${names[*]:-} " in *" $r "*) echo "ZENS FAILED: the run $r is named twice in ZENS_RUNS"; exit 2 ;; esac
  d="$CASMI_RESULTS/zero/enc-$r"; [ "$r" = base ] && d="$CASMI_RESULTS/zero/enc"
  [ -s "$d/enc_fold.pt" ] && [ -s "$d/panel_pred_fold.npz" ] || {
    echo "ZENS FAILED: no fold copy of the run $r in $d (enc_fold.pt and panel_pred_fold.npz): it did not finish, or the name is another (ls $CASMI_RESULTS/zero | grep enc)"; exit 2; }
  runs+=("$d"); names+=("$r")
done
[ "${#runs[@]}" -ge 2 ] || { echo 'ZENS FAILED: two runs or more: ZENS_RUNS="base s1 ..."'; exit 2; }
[ -s "$F/molecules.parquet" ] || { echo "ZENS FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }

co=""; for f in "$DBW/coconut.parquet" "$DBS/coconut.parquet" "/scratch_local/$USER/zero-enc/coconut.parquet" "$HOME/casmi-db/coconut.parquet"; do [ -s "$f" ] && { co="$f"; break; }; done
[ -n "$co" ] && echo "COCONUT: $co" || echo "ZENS warning: no COCONUT table on $(hostname): the measure is among the training file's structures only (windows smaller than the bench's)"

zero_env || { echo "ZENS FAILED: the environment with torch could not be built on $(hostname)"; exit 1; }
# shellcheck disable=SC2086
"$ZPY" -m casmi26.zero.ensemble --runs "${runs[@]}" --names "${names[@]}" --out "$O" --folds "$F" ${co:+--coconut "$co"} --procs "$P" ${ZENS_ARGS:-} \
  || { echo "ZENS FAILED: the merge (see the lines above; no run was changed)"; exit 1; }
ls -lh "$O"
echo "ZENS results: $O"
echo "ZENS next, if all together beat the best run: ZENC_RUN=$name bash cluster/zero_bench.sh --submit, then zero_rank.sh and zero_pack.sh with ZENC_RUN=$name in front"
echo "[$(date -Is)] zero_ens done"
