#!/usr/bin/env bash
# The bundle cloud/modal_enc.py trains from on Modal: the encoder's data cache, the base run every experiment is read
# against, and the substructure labels and the split when they are there. Nothing is computed: it is a copy.
#   gives  $CASMI_RESULTS/zero/modal-bundle: cache/, base/enc_fold.json, subs/ (if zero/subs is whole),
#          folds/molecules.parquet (for --np-weight), MANIFEST.txt. The log ends with the two commands for the laptop.
# The cache lives on one node's scratch, so the job is queued on that node (the newest zenc or zab log names it). It
# only reads the cache. The cache is copied to /work (it takes its size there: the log says how much); the labels and
# the split, already on /work, are hard-linked (no space taken twice). The folder appears whole or not at all.
# From the login node (every option after --submit goes to submit.sh):
#   bash cluster/zero_modal_pack.sh --submit [--after JOBID]
# ZMP_HOST=node overrides the node; ZMP_SUBS=name packs zero/subs-name instead of zero/subs.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  node="${ZMP_HOST:-}"
  if [ -z "$node" ]; then
    line="$(grep -h "zero_enc on \|zero_ab on " "$CASMI_RESULTS"/logs/zenc.*.log "$CASMI_RESULTS"/logs/zab.*.log "$CASMI_RESULTS"/logs/zduo.*.log 2>/dev/null | tail -1)"
    [ -n "$line" ] && node="$(sed -E 's/.*zero_(enc|ab) on ([^ :]+):.*/\2/' <<<"$line")"
  fi
  node="${node%%.*}"
  [ -n "$node" ] || { echo "ZMP FAILED: no zenc or zab log says which node holds the encoder's cache: set ZMP_HOST=node"; exit 2; }
  echo "the encoder's cache is on $node: the bundle is made there"
  keep=()
  for v in ZMP_SUBS ZENC_WORK; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zmpack --host "$node" --cpus 2 --mem 8 --hours 2 --no-stage "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_modal_pack.sh
fi

cd "$CASMI_REPO"
W="${ZENC_WORK:-/scratch_local/$USER/zero-enc}"; C="$W/cache"
B="$CASMI_RESULTS/zero/modal-bundle"; T="$B.tmp"
E="$CASMI_RESULTS/zero/enc/enc_fold.json"
S="$CASMI_RESULTS/zero/subs${ZMP_SUBS:+-$ZMP_SUBS}"
F="$CASMI_RESULTS/zero/folds/molecules.parquet"
echo "[$(date -Is)] zero_modal_pack on $(hostname): cache $C, bundle $B"
[ -s "$C/meta.json" ] && [ -s "$C/rows.parquet" ] || { echo "ZMP FAILED: no data cache in $C on $(hostname): cluster/zero_enc.sh writes it (submit with --host the node of its log)"; exit 2; }
[ -s "$E" ] || { echo "ZMP FAILED: no base run in $(dirname "$E") (cluster/zero_enc.sh): the experiments on Modal are read against it"; exit 2; }
size="$(du -sh "$C" | cut -f1)"
echo "the cache: $size, $(find "$C" -type f | wc -l) files"

rm -rf "$T"
mkdir -p "$T/base" || { echo "ZMP FAILED: $T cannot be written"; exit 1; }
cp -a "$C" "$T/cache" || { rm -rf "$T"; echo "ZMP FAILED: the cache could not be copied to $T ($size are needed on /work: is the quota full? du -sh $CASMI_RESULTS/zero/* says what takes it)"; exit 1; }
cp "$E" "$T/base/enc_fold.json"
held="no"
if [ -s "$S/subs.json" ]; then
  cp -al "$S" "$T/subs" 2>/dev/null || cp -a "$S" "$T/subs" || { rm -rf "$T"; echo "ZMP FAILED: the labels of $S could not be packed"; exit 1; }
  held="yes ($S)"
fi
split="no"
if [ -s "$F" ]; then
  mkdir -p "$T/folds"
  ln "$F" "$T/folds/molecules.parquet" 2>/dev/null || cp "$F" "$T/folds/molecules.parquet"
  split="yes"
fi
# the copy is the cache: the same files, the same bytes where it counts
want="$(cd "$C" && find . -type f | sort | wc -l)"; got="$(cd "$T/cache" && find . -type f | sort | wc -l)"
a="$(md5sum < "$C/meta.json" | cut -c1-32)"; b="$(md5sum < "$T/cache/meta.json" | cut -c1-32)"
if [ "$want" != "$got" ] || [ "$a" != "$b" ]; then rm -rf "$T"; echo "ZMP FAILED: the copy is not the cache ($got files of $want)"; exit 1; fi
{
  echo "bundle for cloud/modal_enc.py, made $(date -Is) on $(hostname)"
  echo "cache: $C ($size, meta.json md5 $a)"
  echo "base: $E (steps $(sed -nE 's/^ *"steps": *([0-9]+).*/\1/p' "$E" | head -1))"
  echo "subs: $held"
  echo "folds: $split"
} > "$T/MANIFEST.txt"
rm -rf "$B" && mv "$T" "$B" || { echo "ZMP FAILED: $T could not become $B"; exit 1; }
cat "$B/MANIFEST.txt"
du -sh "$B"
echo "ZMP the bundle is $B. On the laptop (CLUSTER: the ssh name of the cluster, the one of git's remote; the folder is outside"
echo "ZMP the repository, so that git never sees it):"
echo "ZMP   rsync -a --info=progress2 CLUSTER:$B/ ~/casmi-modal/bundle/"
echo "ZMP   modal volume put -e casmi26 casmi-enc ~/casmi-modal/bundle /bundle"
echo "[$(date -Is)] zero_modal_pack done"
