#!/usr/bin/env bash
# The second engine's trees (casmi26/zero/engine2.py) on our own fingerprints, no FPNet: the form the Kaggle kernel can
# make. A run of its own, ZE2_RUN (default: the run's name + e2, like e6s3xe2), lent everything of the run ZENC_RUN that
# does not change (the encoder, the bench, lane 4's table) and given its own Phase 1: the table of ZENC_RUN with the
# column e2 of the set K, the rankers on it, then the gate, the pack, the promotion, as for any run.
#   e2     on the node of the bench: zero/enc-NEW, bench-NEW, lane4-table-NEW are links to the run's; zero/rank-NEW
#          holds links to the run's files but the ones written here (table, rankers, lists, oof), engine2 in our form
#          (e2_K.txt, e2.json, e2_rows.parquet), the rankers (casmi26.zero.rank), and the lists set against the run's (ZE2CMP)
#   then   cluster/zero_gate.sh, cluster/zero_promo.sh (the measure, beside the gate), cluster/zero_pack.sh (it
#          rehearses the kernel with e2 and uploads casmi26-zero-NEW), cluster/zero_promo.sh again (ZPROMO_KEEP=1
#          ZPROMO_UPLOAD=1: the model into the pack, uploaded again), each queued after the one it needs
#   needs  Phase 1 of ZENC_RUN (zero/rank-RUN/table.parquet), the neighbours by spectrum (zero/specnb/specnb_rows.parquet)
# From the login node:
#   ZENC_RUN=e6s3x bash cluster/zero_e2ship.sh --submit [--after JOBID]
# ZE2_STAGE=e2 queues the first job alone. ZE2_GATE=columns:1 (the gate of the pack and of the promotion's measure),
# ZE2_LISTS=chain4 (ZPACK_LISTS), ZRANK_ARGS goes to casmi26.zero.rank. The run ZENC_RUN is only read.
# On the laptop, once the last job says ZPROMO uploaded:
#   bash scripts/ship_zero.sh --list chain5 --run NEW ... --after promo,iso,fr325 "..."
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
src="${ZENC_RUN:-}"
[ -n "$src" ] || { echo "ZE2 FAILED: ZENC_RUN names the run whose Phase 1 takes the column (ZENC_RUN=e6s3x)"; exit 2; }
dst="${ZE2_RUN:-${src}e2}"
case "$dst" in *[!A-Za-z0-9_]*|"$src") echo "ZE2 FAILED: ZE2_RUN is letters and digits and not the run itself, not '$dst'"; exit 2 ;; esac
gate="${ZE2_GATE:-columns:1}"; lists="${ZE2_LISTS:-chain4}"
Z="$CASMI_RESULTS/zero"; F="$Z/folds"; S="$Z/specnb"
RS="$Z/rank-$src"; RD="$Z/rank-$dst"

if [ "${1:-}" = "--submit" ]; then
  shift
  [ -s "$RS/table.parquet" ] && [ -s "$RS/rank.json" ] || { echo "ZE2 FAILED: no Phase 1 of $src in $RS"; exit 2; }
  [ -s "$S/specnb_rows.parquet" ] || { echo "ZE2 FAILED: no neighbours by spectrum in $S (bash cluster/zero_specnb.sh --submit)"; exit 2; }
  [ -s "$Z/enc-$src/enc_all.pt" ] || { echo "ZE2 FAILED: no enc_all.pt in $Z/enc-$src"; exit 2; }
  [ -e "$Z/pack-$dst" ] && echo "note: $Z/pack-$dst is there from before: the pack's files are written again"
  keep=(ZENC_RUN="$src" ZE2_RUN="$dst")
  [ -n "${ZRANK_ARGS:-}" ] && keep+=("ZRANK_ARGS=$ZRANK_ARGS")
  opts=()
  line="$(grep -h "zero_bench on " "$CASMI_RESULTS"/logs/zbench.*.log 2>/dev/null | tail -1)"
  node=""; [ -n "$line" ] && node="$(sed -E 's/.*zero_bench on ([^ :]+):.*/\1/' <<<"$line")"; node="${node%%.*}"
  [ -n "$node" ] && { opts+=(--host "$node"); echo "the bench runs on $node: the e2 job is queued there"; }
  jid() { sed -n 's/^job \([^,]*\),.*/\1/p' <<<"$1" | tail -1; }
  out="$(bash "$here/submit.sh" --name ze2 --cpus 28 --mem 64 --hours "${ZE2_HOURS:-6}" --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env "${keep[@]}" bash cluster/zero_e2ship.sh e2)" || { echo "$out"; exit 1; }
  echo "$out"; a="$(jid "$out")"
  [ "${ZE2_STAGE:-all}" = e2 ] && exit 0
  [ -n "$a" ] || { echo "ZE2 FAILED: the e2 job's id could not be read: queue the rest yourself after it"; exit 1; }
  out="$(ZENC_RUN="$dst" bash "$here/zero_gate.sh" --submit --after "$a")" || { echo "$out"; exit 1; }
  echo "$out"; g="$(jid "$out")"
  out="$(ZENC_RUN="$dst" ZERRS_GATE="$gate" bash "$here/zero_promo.sh" --submit --after "$a")" || { echo "$out"; exit 1; }
  echo "$out"
  [ -n "$g" ] || { echo "ZE2 FAILED: the gate's id could not be read: queue the pack yourself after it"; exit 1; }
  out="$(ZENC_RUN="$dst" ZPACK_GATE="$gate" ZPACK_LISTS="$lists" bash "$here/zero_pack.sh" --submit --after "$g")" || { echo "$out"; exit 1; }
  echo "$out"; p="$(jid "$out")"
  [ -n "$p" ] || { echo "ZE2 FAILED: the pack's id could not be read: queue the last promotion yourself after it"; exit 1; }
  out="$(ZENC_RUN="$dst" ZPROMO_KEEP=1 ZPROMO_UPLOAD=1 bash "$here/zero_promo.sh" --submit --after "$p")" || { echo "$out"; exit 1; }
  echo "$out"
  echo "ZE2 queued: e2 $a, gate $g, promotion's measure (after e2), pack $p, promotion into the pack (after the pack). The run: $dst"
  exit 0
fi

if [ "${1:-}" = e2 ]; then
  source "$here/zero_env.sh"
  cd "$CASMI_REPO"
  P="${CASMI_CPUS:-16}"
  echo "[$(date -Is)] zero_e2ship e2 on $(hostname): $P cores, Phase 1 of $src ($RS), the new run $dst ($RD)"
  zero_env || { echo "ZE2 FAILED: the environment could not be built on $(hostname)"; exit 1; }
  for d in enc bench lane4-table; do                     # what does not change: links to the run's folders
    [ -e "$Z/$d-$src" ] || continue
    if [ -L "$Z/$d-$dst" ] || [ ! -e "$Z/$d-$dst" ]; then ln -sfn "$Z/$d-$src" "$Z/$d-$dst"
    else echo "ZE2 FAILED: $Z/$d-$dst is a folder of its own, not a link to $Z/$d-$src: another ZE2_RUN"; exit 2; fi
  done
  mkdir -p "$RD"
  own=" table.parquet table.json rank.json rank_K.txt rank_P.txt rank_D.txt lists_rank.parquet lists_rank4.parquet oof.parquet e2_K.txt e2.json e2_rows.parquet "
  for f in "$RD"/*; do [ -L "$f" ] && rm -f "$f"; done   # links of before; files written here are written again
  for f in "$RS"/*; do
    b="$(basename "$f")"
    [[ "$own" == *" $b "* ]] && continue
    ln -sfn "$f" "$RD/$b"
  done
  echo "== 1 the second engine on our fingerprints (no FPNet): 31 columns on the set K, its trees on the panel's folds"
  "$ZPY" -m casmi26.zero.engine2 --table "$RS" --specnb "$S" --folds "$F" --out "$RD" --procs "$P" || { echo "ZE2 FAILED: the second engine"; exit 1; }
  echo "== 2 the rankers"
  rm -f "$RD/rank.json" "$RD/rank_D.txt" "$RD/lists_rank4.parquet"
  # shellcheck disable=SC2086
  "$ZPY" -m casmi26.zero.rank --table "$RD" --folds "$F" --lanes "$Z/bench-$dst" --out "$RD" --procs "$P" ${ZRANK_ARGS:-} || { echo "ZE2 FAILED: the rankers"; exit 1; }
  echo "== 3 against Phase 1 of $src"
  "$ZPY" - "$RS/rank.json" "$RD/rank.json" <<'PY'
import json, sys
old, new = (json.load(open(p)) for p in sys.argv[1:3])
def board(r, name):
    v = (r.get("variants") or {}).get(name)
    return v and v.get("board")
main = "ranker K and P" if "ranker K and P" in new["variants"] else "ranker K, encoder P"
print("ZE2CMP the ranker of K reads e2: " + str("e2" in new["features"].get("K", [])))
for name in (main, "ranker without e2"):
    b = board(new, name)
    if b:
        print(f"ZE2CMP {name:20s} " + ", ".join(f"{k} {v:.4f}" for k, v in b.items()))
b = board(old, main)
if b:
    print("ZE2CMP Phase 1 of the run  " + ", ".join(f"{k} {v:.4f}" for k, v in b.items()))
PY
  echo "ZE2 results: $RD (then the gate, the promotion's measure, the pack, the promotion into the pack)"
  echo "[$(date -Is)] zero_e2ship e2 done"
  exit 0
fi
echo "usage: ZENC_RUN=e6s3x bash cluster/zero_e2ship.sh --submit (from the login node), or ... e2 (inside a job)"; exit 2
