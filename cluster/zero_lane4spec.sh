#!/usr/bin/env bash
# Phase 1 again with lane 4's parents chosen with the spectra too (the choice mix3 of src/casmi26/zero/lane4.py: one
# parent from the query's neighbours by spectrum, one from the encoder's order, one from the Tanimoto, in turn), queued
# from the login node as one chain of CPU jobs, and the kernel follows that choice by itself (rank.json: kaggle.lane4):
#   1 zlane4  lane 4 for the evidence table, every panel molecule, the parents by the choice, reading the bench's
#             neighbours by spectrum ($CASMI_RESULTS/zero/specnb, made by cluster/zero_specnb.sh)
#   2 zrank   Phase 1 with the simulator ZLS_SIM (cluster/zero_rank.sh with ZRANK_SIMS), on that table
#   3 zpick   that choice becomes the run NAME (cluster/zero_pick.sh)
#   4 zgate   the gate's lab on NAME
#   5 zpack   the pack of NAME (ZPACK_GATE=columns:1, the lists ZLS_LISTS) and its rehearsal
# The encoder and the bench are the run FROM's: enc-MID and bench-MID are links to them, MID = FROM followed by the
# choice (ens6mix3), so that lane 4's table and Phase 1 have folders of their own. Nothing FROM or another run reads
# is touched; a step that fails leaves the ones after it with nothing to read, and they say so.
# From the login node, in a few seconds (it only queues):
#   bash cluster/zero_lane4spec.sh FROM NAME          e.g.  bash cluster/zero_lane4spec.sh ens6 e6s3m
# ZLS_SIM=s3 the simulator, ZLS_CHOICE=mix3 (or spec), ZLS_LISTS=chain4, ZLS_LANE4_HOURS=12, ZLS_RANK_HOURS=12,
# ZLS_AFTER=JOBID the first job waits for that one. On the laptop, once the pack is on Kaggle:
#   bash scripts/ship_zero.sh --run NAME ...
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
if [ "${1:-}" = "--pick" ]; then   # step 3, in its job: the pick, only of a Phase 1 whose set D came from the spectra's parents
  mid="$2"; sim="$3"; name="$4"; choice="$5"; V="$CASMI_RESULTS/zero/rank-$mid-$sim/$sim"
  [ -s "$V/lists_rank4.parquet" ] && [ -s "$V/rank.json" ] || { echo "ZLS FAILED: Phase 1 in $V did not finish with lane 4 (grep -hE 'ZLANE4|ZRANK|FAILED' on the logs of zlane4 and zrank): no run $name"; exit 1; }
  got="$(python3 -c "import json, sys; print((json.load(open(sys.argv[1])).get('kaggle', {}).get('lane4') or {}).get('choice') or '')" "$V/rank.json" 2>/dev/null)"
  [ "$got" = "$choice" ] || { echo "ZLS FAILED: the set D of $V was made with the parents by '$got', not by $choice: no run $name"; exit 1; }
  exec env ZENC_RUN="$mid" ZRANK_TAG="$sim" bash "$here/zero_pick.sh" "$sim" "$name"
fi
from="${1:-}"; name="${2:-}"
sim="${ZLS_SIM:-s3}"; choice="${ZLS_CHOICE:-mix3}"; lists="${ZLS_LISTS:-chain4}"
[ -n "$from" ] && [ -n "$name" ] && [ "$#" = 2 ] || { echo "usage: bash cluster/zero_lane4spec.sh FROM NAME   (FROM: the encoder's run, ens6; NAME: the new run, e6s3m)"; exit 2; }
[[ "$name" =~ ^[a-z0-9]+$ ]] || { echo "ZLS FAILED: '$name' is not a name for a run (lowercase letters and digits: it ends the name of a Kaggle dataset)"; exit 2; }
[[ "$from" =~ ^[A-Za-z0-9_]+$ ]] && [[ "$sim" =~ ^[A-Za-z0-9_]+$ ]] || { echo "ZLS FAILED: FROM and ZLS_SIM are names of runs"; exit 2; }
case "$choice" in spec|mix3) ;; *) echo "ZLS FAILED: ZLS_CHOICE is spec or mix3 (a choice that reads the spectra), not '$choice'"; exit 2 ;; esac
Z="$CASMI_RESULTS/zero"; mid="$from$choice"
E="$Z/enc-$from"; B="$Z/bench-$from"; N="$Z/specnb"
[ -s "$N/specnb_rows.parquet" ] || { echo "ZLS FAILED: no neighbours by spectrum in $N (bash cluster/zero_specnb.sh --submit makes them, 40 minutes)"; exit 2; }
[ -s "$E/panel_pred_fold.npz" ] && [ -s "$E/enc_all.pt" ] || { echo "ZLS FAILED: the encoder of $from is not whole in $E (panel_pred_fold.npz, enc_all.pt)"; exit 2; }
[ -s "$B/lane_rows.parquet" ] && [ -s "$B/bench.json" ] || { echo "ZLS FAILED: no bench in $B"; exit 2; }
f="$Z/sim-$sim/sim_fold.pt"; [ "$sim" = base ] && f="$Z/sim/sim_fold.pt"
[ -s "$f" ] || { echo "ZLS FAILED: no fold copy of the simulator $sim in $f"; exit 2; }
f="${f%_fold.pt}_all.pt"; [ -s "$f" ] || echo "ZLS warning: the simulator $sim has no all copy ($f): the pack will refuse"
if [ -e "$Z/rank-$name" ] && [ ! -s "$Z/rank-$name/pick.txt" ]; then echo "ZLS FAILED: $Z/rank-$name is a run of its own: take another NAME"; exit 2; fi
for l in "$Z/enc-$mid" "$Z/bench-$mid"; do
  if [ -e "$l" ] && [ ! -L "$l" ]; then echo "ZLS FAILED: $l is a run's own folder, not a link: this script will not touch it"; exit 2; fi
done
ln -sfn "$E" "$Z/enc-$mid" && ln -sfn "$B" "$Z/bench-$mid" || { echo "ZLS FAILED: the links enc-$mid and bench-$mid could not be made in $Z"; exit 1; }
echo "ZLS the run $mid reads the encoder and the bench of $from (links); lane 4's table: $Z/lane4-table-$mid, Phase 1: $Z/rank-$mid-$sim, then the run $name"

jobid() { sed -n 's/^job \([^,]*\),.*/\1/p' | tail -1; }
queue() {   # the step's name, then the command that queues it; prints what it says and keeps the job's number
  local out id
  out="$("${@:2}" < /dev/null 2>&1)"; echo "$out" | sed "s/^/  /"
  id="$(jobid <<<"$out")"
  [ -n "$id" ] || { echo "ZLS FAILED: $1 was not queued (above); the jobs queued before it stay in the queue: qdel them if they are of no use alone"; exit 1; }
  echo "ZLS $1: job $id"; last="$id"
  sleep 2                                    # two jobs queued in the same second would share one log
}
after=(); [ -n "${ZLS_AFTER:-}" ] && after=(--after "$ZLS_AFTER")
last=""
queue "1 lane 4 with the parents by $choice" env ZENC_RUN="$mid" ZLANE4_TABLE=1 ZLANE4_CHOICES="$choice" ZLANE4_ARGS="--specnb $N" \
  bash "$here/zero_lane4.sh" --submit --hours "${ZLS_LANE4_HOURS:-12}" ${after[@]+"${after[@]}"}
queue "2 Phase 1 with the simulator $sim" env ZENC_RUN="$mid" ZRANK_HOURS="${ZLS_RANK_HOURS:-12}" ZRANK_SIMS="$sim" ZRANK_VARIANTS="$sim" ZRANK_TAG="$sim" \
  bash "$here/zero_rank.sh" --submit --after "$last"
queue "3 the pick as the run $name" bash "$here/submit.sh" --name zpick --cpus 1 --mem 4 --hours 1 --no-stage --after "$last" -- \
  bash cluster/zero_lane4spec.sh --pick "$mid" "$sim" "$name" "$choice"
queue "4 the gate's lab" env ZENC_RUN="$name" bash "$here/zero_gate.sh" --submit --after "$last"
queue "5 the pack" env ZENC_RUN="$name" ZPACK_GATE=columns:1 ZPACK_LISTS="$lists" bash "$here/zero_pack.sh" --submit --after "$last"
echo "ZLS queued: five jobs, each after the one before; the pack's log ends with its rehearsal. To read them in the morning:"
echo "  grep -hE '^ZLANE4|^ZTABLE lane|^ZVAR|^ZPICK|^ZGATE (pick|lab)|^ZPACK|FAILED' \$(ls -t $CASMI_RESULTS/logs/{zlane4,zrank,zpick,zgate,zpack}.*.log | head -5)"
