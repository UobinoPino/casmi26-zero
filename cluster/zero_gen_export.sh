#!/usr/bin/env bash
# The generators of lane 5 on a rented GPU: what their training needs, in one file to carry there.
#   needs  the structures (cluster/zero_gen.sh --submit-data: zero/gen-data), the split, the panel predictions of an
#          encoder (ZENC_RUN names its run, as everywhere)
#   gives  $CASMI_RESULTS/zero/gen-bundle/casmi-gen.tar (under 1 GB): the code (src/casmi26), gen_cloud.sh, data/,
#          folds/ (molecules.parquet and panel.csv only), pred/panel_pred_fold.npz and, when asked for, the weights of
#          runs to go on from (runs/NAME/gen.pt)
# On the login node, in a minute, no job (it copies files):
#   ZENC_RUN=ens bash cluster/zero_gen_export.sh [NAME ...]
# NAME: runs whose weights go along (g1, or g1=gen.notte1.pt for another file of the run's folder), to train on from
# them there. Then, from the laptop:  scp HOST:$CASMI_RESULTS/zero/gen-bundle/casmi-gen.tar .   and cloud/gen_cloud.sh
# says the rest (its first lines).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
run="${ZENC_RUN:-}"
Z="$CASMI_RESULTS/zero"; F="$Z/folds"; E="$Z/enc${run:+-$run}"; D="${ZGEN_DATA:-$Z/gen-data}"; O="$Z/gen-bundle"
for f in "$D/mols.parquet" "$D/vocab.json" "$D/data.json"; do
  [ -s "$f" ] || { echo "ZGEN FAILED: no $f: launch  bash cluster/zero_gen.sh --submit-data  first"; exit 2; }
done
for f in "$F/molecules.parquet" "$F/panel.csv"; do [ -s "$f" ] || { echo "ZGEN FAILED: no $f (the split)"; exit 2; }; done
[ -s "$E/panel_pred_fold.npz" ] || { echo "ZGEN FAILED: no panel_pred_fold.npz in $E: name an encoder whose fold copy is trained (ZENC_RUN=ens)"; exit 2; }
[ -s "$CASMI_REPO/cloud/gen_cloud.sh" ] || { echo "ZGEN FAILED: no cloud/gen_cloud.sh in $CASMI_REPO"; exit 2; }
T="$O/stage"
rm -rf "$T"; mkdir -p "$T/data" "$T/folds" "$T/pred" "$T/runs" || { echo "ZGEN FAILED: $O cannot be written"; exit 1; }
link() { ln -s "$1" "$2" || { echo "ZGEN FAILED: $2"; exit 1; }; }      # links: tar follows them, nothing is copied twice
for f in mols.parquet vocab.json data.json; do link "$D/$f" "$T/data/$f"; done
for f in molecules.parquet panel.csv; do link "$F/$f" "$T/folds/$f"; done
link "$E/panel_pred_fold.npz" "$T/pred/panel_pred_fold.npz"
link "$CASMI_REPO/src" "$T/src"
link "$CASMI_REPO/cloud/gen_cloud.sh" "$T/gen_cloud.sh"
for item in "$@"; do
  name="${item%%=*}"; file="gen.pt"; [[ "$item" == *=* ]] && file="${item#*=}"
  [ -s "$Z/gen-$name/$file" ] || { echo "ZGEN FAILED: no $file in $Z/gen-$name"; exit 2; }
  mkdir -p "$T/runs/$name" && link "$Z/gen-$name/$file" "$T/runs/$name/gen.pt"
  echo "the weights of $name go along: $Z/gen-$name/$file ($(date -r "$Z/gen-$name/$file" '+%m-%d %H:%M'))"
done
echo "encoder $E" > "$T/bundle.txt"; echo "made $(date '+%Y-%m-%d %H:%M:%S')" >> "$T/bundle.txt"
( cd "$CASMI_REPO" && git rev-parse --short HEAD 2>/dev/null | sed 's/^/code /' ) >> "$T/bundle.txt"
tar -chf "$O/casmi-gen.tar.tmp" -C "$T" --exclude='__pycache__' --exclude='*.pyc' --exclude='*.egg-info' . \
  || { echo "ZGEN FAILED: the bundle did not fit in $O ($(df -h "$O" | tail -1 | awk '{print $4}') free; quota -s)"; rm -f "$O/casmi-gen.tar.tmp"; exit 1; }
mv "$O/casmi-gen.tar.tmp" "$O/casmi-gen.tar"
rm -rf "$T"
echo "ZGEN bundle: $O/casmi-gen.tar ($(du -h "$O/casmi-gen.tar" | cut -f1)): $(tar -tf "$O/casmi-gen.tar" | grep -c .) entries"
echo "ZGEN next, from the laptop:  scp HOST:$O/casmi-gen.tar .   then on the rented machine:  tar -xf casmi-gen.tar && bash gen_cloud.sh setup"
