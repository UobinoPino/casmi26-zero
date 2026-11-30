#!/usr/bin/env bash
# The choice that won a comparison of simulators and judges (cluster/zero_rank.sh with ZRANK_SIMS / ZRANK_JUDGES) becomes
# a run of its own, which the gate's lab, the public column and the pack read like any other: nothing is trained again,
# the comparison already made that choice's table and rankers.
#   needs  the choice's folder in the comparison's results ($CASMI_RESULTS/zero/rank[-RUN]-sims/CHOICE: table.parquet,
#          table.json, oof.parquet, rank.json and the rankers); the comparison must have run WITH lane 4 (its default)
#          if the pack is to give the lists derived and chain4
#   gives  $CASMI_RESULTS/zero/rank-NAME: a copy of the choice's folder and pick.txt, which says where it came from;
#          $CASMI_RESULTS/zero/enc-NAME and zero/bench-NAME: links to the encoder and the bench the comparison read
# On the login node, in a minute, no job (it copies a few files):
#   [ZENC_RUN=ens] bash cluster/zero_pick.sh CHOICE NAME
# CHOICE as ZRANK_VARIANTS writes it (base+base_s1@x1, s2, ...); NAME: lowercase letters and digits, a name no run has.
# ZRANK_TAG: the ending of the comparison's folder when it was not "sims". The same NAME again replaces an earlier
# choice of this script, never a run that was trained or measured under that name.
# Then, each with ZENC_RUN=NAME: bash cluster/zero_gate.sh --submit; bash cluster/zero_pubcol.sh --submit when the
# public column is wanted; bash cluster/zero_pack.sh --submit, which takes by itself the all copies of the simulators
# and of the judge the choice's table names; on the laptop bash scripts/ship_zero.sh --run NAME.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
choice="${1:-}"; name="${2:-}"; run="${ZENC_RUN:-}"
Z="$CASMI_RESULTS/zero"
[ -n "$choice" ] && [ -n "$name" ] && [ "$#" = 2 ] || { echo "usage: [ZENC_RUN=ens] bash cluster/zero_pick.sh CHOICE NAME   (CHOICE: base+base_s1@x1, ...; NAME: the run it becomes)"; exit 2; }
[[ "$name" =~ ^[a-z0-9]+$ ]] || { echo "ZPICK FAILED: '$name' is not a name for a run (lowercase letters and digits: it ends the name of a Kaggle dataset)"; exit 2; }
[[ "$choice" =~ ^[A-Za-z0-9_]+(\+[A-Za-z0-9_]+)*(@[A-Za-z0-9_]+)?$ ]] || { echo "ZPICK FAILED: '$choice' is not a choice (simulators joined by +, then @ and a judge: base+base_s1@x1)"; exit 2; }
[ "$name" != "$run" ] || { echo "ZPICK FAILED: $name is the run the comparison read: the choice needs a name of its own"; exit 2; }
d="${choice//+/-}"; d="${d//@/--}"
from="$Z/rank${run:+-$run}-${ZRANK_TAG:-sims}"; src="$from/$d"; dst="$Z/rank-$name"
[ -d "$src" ] || { echo "ZPICK FAILED: no folder $src: the comparison of $from has the choices: $(cd "$from" 2>/dev/null && ls -d */ 2>/dev/null | tr -d / | sed -e 's/--/@/g' -e 's/-/+/g' | tr '\n' ' ')"; exit 2; }
for f in table.parquet table.json oof.parquet rank.json rank_K.txt rank_P.txt; do
  [ -s "$src/$f" ] || { echo "ZPICK FAILED: no $f in $src: the comparison did not finish that choice (grep -hE 'ZVAR|ZRANK|FAILED' $CASMI_RESULTS/logs/zrank.*.log)"; exit 2; }
done
E="$Z/enc${run:+-$run}"; B="$Z/bench${run:+-$run}"
[ -s "$E/enc_all.pt" ] || { echo "ZPICK FAILED: no enc_all.pt in $E: the pack of the choice would have no encoder"; exit 2; }
[ -s "$B/bench.json" ] || { echo "ZPICK FAILED: no bench.json in $B"; exit 2; }
# a run that was trained or measured under this name is never touched
if [ -e "$dst" ] && [ ! -s "$dst/pick.txt" ]; then echo "ZPICK FAILED: $dst is the Phase 1 of a run of its own, not a choice of this script: take another NAME"; exit 2; fi
for l in "$Z/enc-$name" "$Z/bench-$name"; do
  if [ -e "$l" ] && [ ! -L "$l" ]; then echo "ZPICK FAILED: $l is a run's own folder: take another NAME"; exit 2; fi
done
again=0; [ -s "$dst/pick.txt" ] && { again=1; echo "the run $name was the choice: $(sed -n 1p "$dst/pick.txt"); it is replaced"; }
mkdir -p "$dst" || { echo "ZPICK FAILED: $dst cannot be written"; exit 1; }
if [ "$again" = 1 ]; then   # this script's own earlier copies, the ones the new choice does not have
  sed -n 's/^file //p' "$dst/pick.txt" | while read -r f; do [ -e "$src/$f" ] || rm -f "$dst/$f"; done
fi
files=()
for p in "$src"/*; do
  [ -f "$p" ] || continue
  f="$(basename "$p")"
  cp "$p" "$dst/$f.tmp" && mv "$dst/$f.tmp" "$dst/$f" || { echo "ZPICK FAILED: $f did not fit in $dst ($(df -h "$dst" | tail -1 | awk '{print $4}') free)"; exit 1; }
  files+=("$f")
done
ln -sfn "$E" "$Z/enc-$name" && ln -sfn "$B" "$Z/bench-$name" || { echo "ZPICK FAILED: the links enc-$name and bench-$name could not be made in $Z"; exit 1; }
{ echo "$choice of $from (run ${run:-the first}), picked $(date '+%Y-%m-%d %H:%M:%S')"; for f in "${files[@]}"; do echo "file $f"; done; } > "$dst/pick.txt"

sims="${choice%%@*}"; judge=""; [[ "$choice" == *@* ]] && judge="${choice#*@}"
echo "ZPICK the choice $choice of $from is now the run $name: $dst (${#files[@]} files, $(du -sh "$dst" | cut -f1)); enc-$name and bench-$name are links to $(basename "$E") and $(basename "$B")"
missing=0
for n in ${sims//+/ }; do
  f="$Z/sim-$n/sim_all.pt"; [ "$n" = base ] && f="$Z/sim/sim_all.pt"
  [ -s "$f" ] || { missing=1; echo "ZPICK warning: the simulator $n has no all copy yet ($f): the pack needs it"; }
done
if [ -n "$judge" ]; then
  f="$Z/judge-$judge/judge_all.pt"; [ "$judge" = base ] && f="$Z/judge/judge_all.pt"
  [ -s "$f" ] || { missing=1; echo "ZPICK warning: the judge $judge has no all copy yet ($f): the pack needs it"; }
fi
[ "$missing" = 0 ] && echo "ZPICK the all copies the pack will take are there: the simulators ${sims//+/, }${judge:+; the judge $judge}"
if [ -s "$src/lists_rank4.parquet" ]; then echo "ZPICK lane 4: the choice was measured with the derivatives: the pack gives derived and chain4 as well"
else echo "ZPICK warning: the choice was measured WITHOUT lane 4 (ZRANK_LANE4=0, or no lane 4 for the table): its pack gives main, known, library and chain only. For derived and chain4, the comparison again with lane 4 and this choice alone (ZRANK_VARIANTS=\"$choice\"), then this script again"; fi
for o in "$Z/gate-$name" "$Z/pubcol-$name"; do
  [ -e "$o" ] && [ "$again" = 1 ] && echo "ZPICK note: $o is of the choice this one replaces: the pack refuses it until its script has run again"
done
echo "ZPICK next: ZENC_RUN=$name bash cluster/zero_gate.sh --submit   (then: ZENC_RUN=$name ZPACK_GATE=columns:1 bash cluster/zero_pack.sh --submit; for the public column, before the pack: ZENC_RUN=$name bash cluster/zero_pubcol.sh --submit, and the pack with ZPACK_PUB=1 as well)"
