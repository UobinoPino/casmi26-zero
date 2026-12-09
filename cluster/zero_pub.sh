#!/usr/bin/env bash
# An optional column from public weights (src/casmi26/zero/pub.py): the spectra that the public simulator GLACIER
# predicts for every known structure. GLACIER is part of the research code ms-pred (Coley group, MIT:
# https://github.com/coleygroup/ms-pred, MIT licence); the checkpoint is the one its authors publish, trained on
# MassSpecGym (the link is in their README). Nothing of it is trained here and no competitor's file is read: the code
# is taken from its repository at one fixed commit, the checkpoint from its authors' link, and the predictions are
# kept as plain arrays that the bench and the kernel read without ms-pred.
#   one job on the GPU node:
#     1 ms-pred at the commit below, with its own environment (about 10 minutes the first time, kept on the node)
#     2 the checkpoint: the .ckpt in $CASMI_RESULTS/zero/pub/ckpt, or ZPUB_CKPT=/a/file.ckpt; when there is none it
#       is DOWNLOADED from the authors' link (ZPUB_URL) into that folder
#     3 the structures: every known structure, one per InChIKey first block (casmi26.zero.pub list)
#     4 the predictions, as [M+H]+ at ZPUB_CE, one process per GPU (src/casmi26/zero/pubsim.py under ms-pred's
#       Python). First six structures alone: when they do not give spectra the job stops there. A process that stops
#       is launched again while it makes progress; a job launched again goes on from the chunks on the node's scratch
#     5 the store (casmi26.zero.pub store)
#   gives  $CASMI_RESULTS/zero/pub: structs.tsv, pub_keys.parquet, pub_off.npy, pub_mz.npy, pub_it.npy, pub.json, and
#          logs/shard<g>.log; the log ends with the lines to read (ZPUB)
# From the login node (every option after --submit goes to submit.sh):
#   bash cluster/zero_pub.sh --submit [--after JOBID]
#   bash cluster/zero_pub.sh --fetch      what the GPU node may not be able to take by itself, taken from the login node
#                                         into $CASMI_RESULTS/zero/pub (cluster/zero_pub_fetch.sh says what and from
#                                         where: three wheels of ms-pred's environment and the checkpoint's archive)
# The environment is ms-pred's own (uv sync, as its README says). When the node cannot open one of the two pages of
# wheels that are not PyPI (data.dgl.ai, data.pyg.org) and --fetch left those wheels in zero/pub/wheels, the job reads
# them from that folder instead; when uv fails for another reason it tries three times, then says what the node opens.
# ZPUB_HOURS the job's wall time (default 10) | ZPUB_CE=20,40,60 | ZPUB_LIMIT=N the first N structures only (a trial)
# ZPUB_GPUS, ZPUB_CPUS (default 2 and 36) | ZPUB_WORK the scratch folder | ZPUB_FETCH=0 never download: stop instead
# The energies: the competition's spectra are filed as measured at 20, 40 and 60 eV together, on a QTOF.
# ZPUB_MODEL=iceberg: ICEBERG of the same code instead of GLACIER (its two MassSpecGym checkpoints, the generator's and
#   the intensities', from the authors' folder of ms-pred's README: ZPUB_ICE_URL, or ZPUB_GEN and ZPUB_INTEN name the
#   files), into $CASMI_RESULTS/zero/iceberg (work /scratch_local/$USER/zero-iceberg), the same store. ICEBERG is slow:
#   it predicts the structures of $CASMI_RESULTS/zero/iceberg/structs.tsv, which casmi26.zero.isosim structs writes
#   (ZISOSIM_STRUCTS=1 bash cluster/zero_isosim.sh --submit: the candidates the step iso reads on the bench and in the
#   lists of the visible test), or of ZPUB_STRUCTS=file.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  keep=(); for v in ZPUB_COMMIT ZPUB_URL ZPUB_CKPT ZPUB_CE ZPUB_LIMIT ZPUB_GPUS ZPUB_CPUS ZPUB_WORK ZPUB_FETCH ZPUB_HOURS ZPUB_CPU ZPUB_PY ZPUB_PYTHONPATH ZPUB_ARGS ZPUB_MARGIN ZPUB_BEAT ZPUB_MODEL ZPUB_STRUCTS ZPUB_GEN ZPUB_INTEN ZPUB_ICE_URL; do
    [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  g="${ZPUB_GPUS:-2}"
  exec bash "$here/submit.sh" --name "$([ "${ZPUB_MODEL:-glacier}" = iceberg ] && echo zice || echo zpub)" --host "${ZPUB_HOST:-gpu01}" --gpus "$g" --cpus "${ZPUB_CPUS:-36}" --mem 96 \
    --hours "${ZPUB_HOURS:-10}" --no-stage "$@" -- env ${keep[@]+"${keep[@]}"} bash cluster/zero_pub.sh
fi

SITES=(https://data.dgl.ai/wheels/torch-2.6/cu124/repo.html "https://data.pyg.org/whl/torch-2.6.0+cu124.html"
       https://download.pytorch.org/whl/cu124/torch/ https://pypi.org/simple/pip/ https://github.com/coleygroup/ms-pred https://www.dropbox.com/)
reach() {   # what this machine opens of the sites the environment and the checkpoint are taken from
  local u c
  for u in "${SITES[@]}"; do
    c="$(curl -sS -o /dev/null -w 'answers %{http_code}' --connect-timeout 15 --max-time 40 "$u" 2>&1 | tr '\n' ' ' | cut -c1-150)"
    printf '   %-58s %s\n' "$u" "$c"
  done
}
if [ "${1:-}" = "--fetch" ]; then   # on the login node
  shift
  echo "ZPUB what $(hostname -s) opens:"; reach
  exec bash "$here/zero_pub_fetch.sh" "$CASMI_RESULTS/zero/pub" "$@"
fi

ZPUB_COMMIT="${ZPUB_COMMIT:-e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6}"   # ms-pred's main of 28 November 2026: pubsim.py follows its predict_smis_joint
# (the checkpoint's link, the folder "GLACIER trained on the MassSpecGym dataset" of ms-pred's README: cluster/zero_pub_fetch.sh)
source "$here/zero_env.sh"
cd "$CASMI_REPO"
T0="$(date +%s)"
MODEL="${ZPUB_MODEL:-glacier}"
case "$MODEL" in glacier|iceberg) ;; *) echo "ZPUB FAILED: ZPUB_MODEL is glacier or iceberg, not $MODEL"; exit 2 ;; esac
F="$CASMI_RESULTS/zero/folds"; J="$CASMI_RESULTS/zero/$([ "$MODEL" = iceberg ] && echo iceberg || echo pub)"; K="$J/ckpt"
W="${ZPUB_WORK:-/scratch_local/$USER/zero-$([ "$MODEL" = iceberg ] && echo iceberg || echo pub)}"
M="$CASMI_NODE/zero-mspred"
P="${CASMI_CPUS:-16}"; CE="${ZPUB_CE:-20,40,60}"; HOURS="${ZPUB_HOURS:-10}"
mkdir -p "$J/logs" "$K" "$W/sim"
echo "[$(date -Is)] zero_pub on $(hostname): $MODEL, $P cores, energies $CE, results $J, work $W"
[ -s "$F/molecules.parquet" ] || { echo "ZPUB FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
zero_env || { echo "ZPUB FAILED: the environment with torch could not be built on $(hostname)"; exit 1; }

echo "== 1 the research code"
if [ -n "${ZPUB_PY:-}" ]; then
  MPY="$ZPUB_PY"; commit="given: $ZPUB_PY"
  echo "ZPUB_PY: the simulator runs under $MPY (no environment is built)"
else
  command -v git > /dev/null && command -v uv > /dev/null || { echo "ZPUB FAILED: git and uv are needed on $(hostname) to take ms-pred"; exit 1; }
  if [ ! -d "$M/.git" ]; then
    git clone -q https://github.com/coleygroup/ms-pred.git "$M" || { echo "ZPUB FAILED: ms-pred could not be cloned from GitHub on $(hostname)"; exit 1; }
  fi
  ( cd "$M" && { [ "$(git rev-parse HEAD)" = "$ZPUB_COMMIT" ] || { git fetch -q origin && git checkout -q -f "$ZPUB_COMMIT"; }; } ) \
    || { echo "ZPUB FAILED: the commit $ZPUB_COMMIT of ms-pred could not be checked out in $M"; exit 1; }
  if [ "$(cat "$M/.venv/.zero_ok" 2>/dev/null)" != "$ZPUB_COMMIT" ]; then
    echo "[$(date -Is)] building ms-pred's environment in $M/.venv (about 10 minutes)"
    WH="$J/wheels"; : > "$J/logs/env.log"; tries=0; again=0; pointed=""
    ( cd "$M" && git checkout -q -- pyproject.toml ) || true   # as its authors wrote it
    while :; do
      tries=$((tries + 1))
      # its own environment: env.sh's UV_FROZEN and UV_PROJECT_ENVIRONMENT belong to this repository's
      ( cd "$M" && env -u UV_FROZEN -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT="$M/.venv" uv sync --python 3.11 --extra cu124 ) > "$J/logs/env.try" 2>&1
      rc=$?; { echo "== attempt $tries, $(date -Is), exit $rc"; cat "$J/logs/env.try"; } >> "$J/logs/env.log"
      [ "$rc" = 0 ] && { echo "$ZPUB_COMMIT" > "$M/.venv/.zero_ok"; break; }
      # the site uv could not read, when the error names one; the two pages of wheels have a folder that stands for them
      site="$(grep -oE 'Failed to (read|fetch)[^h]*https://[^/` ]+' "$J/logs/env.try" | head -1 | sed -E 's#.*https://##')"
      case "$site" in
        data.dgl.ai) need=("dgl-*.whl") ;;
        data.pyg.org) need=("torch_scatter-*.whl" "torch_sparse-*.whl") ;;
        *) need=() ;;
      esac
      have=1; [ "${#need[@]}" -gt 0 ] || have=0
      for w in ${need[@]+"${need[@]}"}; do [ -n "$(find "$WH" -maxdepth 1 -type f -name "$w" 2>/dev/null | head -1)" ] || have=0; done
      if [ "$have" = 1 ] && [[ " $pointed " != *" $site "* ]]; then
        sed -i -E "s#^url = \"https://${site//./\\.}/[^\"]*\"#url = \"$WH\"#" "$M/pyproject.toml"
        pointed="$pointed $site"
        echo "[$(date -Is)] attempt $tries: this node cannot open $site; its wheels are read from $WH ($(cd "$WH" && ls ${need[@]} 2>/dev/null | tr '\n' ' '))"
        continue
      fi
      again=$((again + 1))
      if [ "$again" -lt 3 ]; then
        echo "[$(date -Is)] attempt $tries failed${site:+ ($site could not be opened)}: once more in 45 s"
        sleep "${ZPUB_PAUSE:-45}"; continue
      fi
      tail -30 "$J/logs/env.try"
      echo "what $(hostname -s) opens:"; reach
      [ "${#need[@]}" -eq 0 ] || echo "ZPUB next: from the login node, bash cluster/zero_pub.sh --fetch (it takes the wheels of $site to $WH), then bash cluster/zero_pubq.sh; if the login node cannot open the site either, on the laptop: bash cluster/zero_pub_fetch.sh --to-cluster"
      echo "ZPUB FAILED: ms-pred's environment could not be built${site:+: $site could not be opened} (whole output: $J/logs/env.log)"; exit 1
    done
  fi
  MPY="$M/.venv/bin/python"; commit="ms-pred $(cd "$M" && git rev-parse --short=12 HEAD)"
fi
mpy() { env -u PYTHONPATH ${ZPUB_PYTHONPATH:+PYTHONPATH="$ZPUB_PYTHONPATH"} "$MPY" "$@"; }   # never this repository's modules
mpy - <<'PY' || { echo "ZPUB FAILED: ms-pred's Python cannot import what the simulator needs (above)"; exit 1; }
import torch, rdkit
from ms_pred.glacier import predict_smis_joint  # noqa: F401
from ms_pred.iceberg import joint_model  # noqa: F401
n = torch.cuda.device_count()
print(f"ms-pred's python: torch {torch.__version__}, rdkit {rdkit.__version__}, {n} GPU" + (f" ({torch.cuda.get_device_name(0)})" if n else ""))
PY
gpus="${ZPUB_GPUS:-$(mpy -c 'import torch; print(torch.cuda.device_count())')}"
seen="$(mpy -c 'import torch; print(torch.cuda.device_count())')"
[ "${gpus:-0}" -le "${seen:-0}" ] || gpus="$seen"
dev=cuda:0
if [ "${gpus:-0}" -lt 1 ]; then
  [ "${ZPUB_CPU:-0}" != 0 ] || { echo "ZPUB FAILED: ms-pred's torch sees no GPU on $(hostname)"; exit 1; }
  dev=cpu; gpus="${ZPUB_CPU}"                                 # rehearsals without a GPU: that many processes side by side
fi

echo "== 2 the checkpoint"
ckpt="${ZPUB_CKPT:-}"; inten=""
if [ "$MODEL" = iceberg ]; then   # two checkpoints: the generator of fragments and the intensities
  ICE_URL="${ZPUB_ICE_URL:-https://www.dropbox.com/scl/fo/kwm35ih8tlfnshfrcq8ot/AOeS4M0_v9MhqeEZys9sCRQ?rlkey=f1n6pbzx94g1k2el2wcbmee61&st=dcl9pbyp&dl=1}"
  two() { ckpt="${ZPUB_GEN:-$(find "$K" -type f -name "*.ckpt" -path "*gen*" 2>/dev/null | head -1)}"
          inten="${ZPUB_INTEN:-$(find "$K" -type f -name "*.ckpt" -path "*inten*" 2>/dev/null | head -1)}"; }
  two
  if [ -z "$ckpt" ] || [ -z "$inten" ]; then
    z="$K/iceberg_msg.zip"
    if [ ! -s "$z" ]; then
      [ "${ZPUB_FETCH:-1}" = 1 ] || { echo "ZPUB FAILED: no ICEBERG checkpoints in $K and ZPUB_FETCH=0"; exit 2; }
      n="$(curl -sSIL --connect-timeout 30 --max-time 60 "$ICE_URL" 2>/dev/null | tr -d '\r' | awk 'tolower($1) == "content-length:" { n = $2 } END { if (n + 0 > 0) printf "%.0f MB", n / 1048576; else print "size not declared" }')"
      echo "[$(date -Is)] no ICEBERG checkpoints in $K: downloading the authors' folder (ICEBERG trained on MassSpecGym), $n"
      curl -sSfL --connect-timeout 30 --retry 3 --max-time 7200 -o "$z.part" "$ICE_URL" && [ "$(head -c 2 "$z.part")" = "PK" ] && mv "$z.part" "$z" || {
        rm -f "$z.part"; echo "what $(hostname -s) opens:"; reach
        echo "ZPUB FAILED: ICEBERG's checkpoints could not be downloaded from this node: put the authors' folder (ms-pred's README, ICEBERG on MassSpecGym) as $z, or its two .ckpt files in $K"
        exit 2; }
      echo "   done: $(du -h "$z" | cut -f1)"
    fi
    "$ZPY" -m zipfile -e "$z" "$K/iceberg_msg" || { echo "ZPUB FAILED: the archive $z could not be opened (take it away and launch again)"; exit 1; }
    ( cd "$K/iceberg_msg" && find . -type f -printf '   %s\t%p\n' | head -40 )
    two
  fi
  [ -s "$ckpt" ] && [ -s "$inten" ] || { echo "ZPUB FAILED: the generator's and the intensities' checkpoints are not both in $K (the files are listed above): ZPUB_GEN and ZPUB_INTEN name them"; exit 2; }
  tag="$commit, ICEBERG gen $(basename "$(dirname "$ckpt")")/$(basename "$ckpt") sha256 $(sha256sum "$ckpt" | cut -c1-16), inten $(basename "$(dirname "$inten")")/$(basename "$inten") sha256 $(sha256sum "$inten" | cut -c1-16)"
  echo "checkpoints: $ckpt and $inten | $tag"
else
pick() { find "$K" -type f -name "*.ckpt" -printf '%s\t%p\n' 2>/dev/null | sort -t "$(printf '\t')" -k1,1nr | head -1 | cut -f2-; }
if [ -z "$ckpt" ]; then
  ckpt="$(find "$K" -type f -name best.ckpt 2>/dev/null | head -1)"; [ -n "$ckpt" ] || ckpt="$(pick)"
fi
if [ -z "$ckpt" ]; then
  z="$K/glacier_msg.zip"
  if [ -s "$z" ]; then
    echo "the archive $z is there already (cluster/zero_pub.sh --fetch)"
  else
    [ "${ZPUB_FETCH:-1}" = 1 ] || { echo "ZPUB FAILED: no .ckpt in $K and ZPUB_FETCH=0: put GLACIER's MassSpecGym checkpoint there (link in ms-pred's README)"; exit 2; }
    echo "[$(date -Is)] no checkpoint in $K: downloading the authors' folder (GLACIER trained on MassSpecGym)"
    ZPUB_URL="${ZPUB_URL:-}" bash "$here/zero_pub_fetch.sh" "$J" --ckpt || {
      echo "what $(hostname -s) opens:"; reach
      echo "ZPUB FAILED: the checkpoint could not be downloaded from this node. From the login node: bash cluster/zero_pub.sh --fetch, then bash cluster/zero_pubq.sh; if the login node cannot either, on the laptop: bash cluster/zero_pub_fetch.sh --to-cluster. By hand: the folder of GLACIER's MassSpecGym checkpoint in ms-pred's README, its .ckpt file in $K"
      exit 2; }
  fi
  "$ZPY" -c 'import sys, zipfile; sys.exit(0 if zipfile.is_zipfile(sys.argv[1]) else 1)' "$z" && "$ZPY" -m zipfile -e "$z" "$K/glacier_msg" \
    || { echo "ZPUB FAILED: the archive $z could not be opened (take it away and launch again: it is downloaded anew)"; exit 1; }
  ( cd "$K/glacier_msg" && find . -type f -printf '   %s\t%p\n' | head -40 )
  ckpt="$(find "$K" -type f -name best.ckpt 2>/dev/null | head -1)"; [ -n "$ckpt" ] || ckpt="$(pick)"
  [ -n "$ckpt" ] || { echo "ZPUB FAILED: the folder downloaded holds no .ckpt file (its files are listed above): ZPUB_CKPT=/the/file names it"; exit 2; }
fi
[ -s "$ckpt" ] || { echo "ZPUB FAILED: no checkpoint file $ckpt"; exit 2; }
n_ckpt="$(find "$K" -type f -name "*.ckpt" 2>/dev/null | wc -l)"
[ "$n_ckpt" -le 1 ] || { echo "$n_ckpt .ckpt files in $K:"; find "$K" -type f -name "*.ckpt" -printf '   %s\t%p\n'; echo "   taken: $ckpt (ZPUB_CKPT=/the/file takes another)"; }
tag="$commit, checkpoint $(basename "$ckpt") of $(du -h "$ckpt" | cut -f1), sha256 $(sha256sum "$ckpt" | cut -c1-16)"
echo "checkpoint: $ckpt | $tag"
fi

echo "== 3 the structures"
if [ "$MODEL" = iceberg ] || [ -n "${ZPUB_STRUCTS:-}" ]; then   # a list made elsewhere (casmi26.zero.isosim structs)
  src="${ZPUB_STRUCTS:-$J/structs.tsv}"
  [ -s "$src" ] || { echo "ZPUB FAILED: no list of structures in $src: ZISOSIM_STRUCTS=1 bash cluster/zero_isosim.sh --submit writes it"; exit 2; }
  [ "$src" = "$J/structs.tsv" ] || cmp -s "$src" "$J/structs.tsv" || cp "$src" "$J/structs.tsv"
  echo "the list of $src: $(( $(wc -l < "$J/structs.tsv") - 1 )) structures"
else
DBW="/work/$USER/casmi-data/zero-db"; DBS="/scratch_local/$USER/zero-db"   # the table the bench and the pack read
co=""; for f in "$DBW/coconut.parquet" "$DBS/coconut.parquet" "/scratch_local/$USER/zero-enc/coconut.parquet" "$HOME/casmi-db/coconut.parquet"; do [ -s "$f" ] && { co="$f"; break; }; done
[ -n "$co" ] || { echo "ZPUB FAILED: no COCONUT table visible from $(hostname): the bench had one, and its structures are most of the known ones"; exit 2; }
echo "COCONUT: $co"
if [ ! -s "$J/structs.tsv" ] || [ "$(cat "$J/structs.made" 2>/dev/null)" != "$co ${ZPUB_LIMIT:-0}" ]; then
  "$ZPY" -m casmi26.zero.pub list --folds "$F" --coconut "$co" --out "$J" ${ZPUB_LIMIT:+--limit "$ZPUB_LIMIT"} || { echo "ZPUB FAILED: the list of structures"; exit 1; }
  echo "$co ${ZPUB_LIMIT:-0}" > "$J/structs.made"
else
  echo "the list of $J/structs.tsv is kept ($(( $(wc -l < "$J/structs.tsv") - 1 )) structures)"
fi
fi

echo "== 4 the predictions: $gpus processes on $dev (follow with: tail -3 $J/logs/shard0.log)"
cp "$CASMI_REPO/src/casmi26/zero/pubsim.py" "$W/pubsim.py" || { echo "ZPUB FAILED: $W cannot be written"; exit 1; }   # alone in its folder: no module of ours beside it
WK=$(( (P - 2 * gpus) / gpus )); [ "$WK" -gt 24 ] && WK=24; [ "$WK" -lt 1 ] && WK=1
END="$(awk -v t="$T0" -v h="$HOURS" -v m="${ZPUB_MARGIN:-1500}" 'BEGIN{printf "%d", t + h * 3600 - m}')"   # 25 minutes kept for the store and the job's end
shard() {   # shard G: the process of that GPU, launched again while it makes progress (exit 5: past a structure a worker died on)
  local g="$1" rc=0 n=0 rem before after
  while :; do
    rem="$(awk -v e="$END" -v n="$(date +%s)" 'BEGIN{printf "%.3f", (e - n) / 3600}')"
    awk "BEGIN{exit !($rem > 0.02)}" || { echo "[$(date -Is)] shard $g: the job's time is over" >> "$J/logs/shard$g.log"; return 0; }
    before="$(find "$W/sim" -name "chunk_s${g}_*.npz" | wc -l)"
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="$g" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 mpy "$W/pubsim.py" --structs "$J/structs.tsv" --checkpoint "$ckpt" --out "$W/sim" \
      --ce "$CE" --shard "$g/$gpus" --device "$dev" --workers "$WK" --hours "$rem" --check 6 --tag "$tag" --model "$MODEL" ${inten:+--inten "$inten"} \
      ${ZPUB_ARGS:-} >> "$J/logs/shard$g.log" 2>&1
    rc=$?
    after="$(find "$W/sim" -name "chunk_s${g}_*.npz" | wc -l)"
    [ "$rc" = 0 ] && return 0
    [ "$rc" = 3 ] || [ "$rc" = 2 ] && return "$rc"            # not spectra, or not the checkpoint or the code it was written for
    n=$((n + 1))
    { [ "$rc" = 5 ] || [ "$after" -gt "$before" ]; } && [ "$n" -lt 30 ] || return "$rc"
    echo "[$(date -Is)] shard $g ended with $rc after $((after - before)) more chunks: launched again ($n)" >> "$J/logs/shard$g.log"
  done
}
for g in $(seq 0 $((gpus - 1))); do : > "$J/logs/shard$g.log"; done
( k=0; while sleep 60; do   # every quarter of an hour, where the shards are, in this log too
    k=$((k + 1)); [ $((k % ${ZPUB_BEAT:-15})) = 0 ] || continue
    for g in $(seq 0 $((gpus - 1))); do echo "[$(date -Is)] shard $g: $(grep -E 'spectra|structures' "$J/logs/shard$g.log" 2>/dev/null | tail -1 | cut -c1-200)"; done
  done ) &
beat=$!; disown "$beat" 2>/dev/null
pids=(); for g in $(seq 0 $((gpus - 1))); do shard "$g" & pids+=("$!"); done
worst=0; for i in "${!pids[@]}"; do wait "${pids[$i]}"; rc=$?; [ "$rc" = 0 ] || { echo "shard $i ended with $rc"; worst="$rc"; }; done
kill "$beat" 2>/dev/null
for g in $(seq 0 $((gpus - 1))); do
  grep -hE "^\[pubsim.*(checkpoint|shard|check:|refused|set aside|instead)|^ZPUBSIM" "$J/logs/shard$g.log" | cut -c1-300 | tail -12
done
if [ "$worst" = 3 ] || [ "$worst" = 2 ]; then
  for g in $(seq 0 $((gpus - 1))); do echo "-- the end of $J/logs/shard$g.log"; tail -25 "$J/logs/shard$g.log" | cut -c1-300; done
  echo "ZPUB FAILED: the simulator did not pass its own check (above): nothing was predicted"; exit 1
fi
[ -n "$(find "$W/sim" -name "chunk_s*_*.npz" | head -1)" ] || {
  for g in $(seq 0 $((gpus - 1))); do echo "-- the end of $J/logs/shard$g.log"; tail -25 "$J/logs/shard$g.log" | cut -c1-300; done
  echo "ZPUB FAILED: no spectrum was predicted (above)"; exit 1; }
[ "$worst" = 0 ] || { for g in $(seq 0 $((gpus - 1))); do echo "-- the end of $J/logs/shard$g.log"; tail -12 "$J/logs/shard$g.log" | cut -c1-300; done
  echo "ZPUB warning: a shard ended with $worst (above): the store holds what was predicted"; }

echo "== 5 the store"
[ -n "$(find "$W/sim" -name "shard*.json" | head -1)" ] || { echo "ZPUB FAILED: the job's time was over before a process ended its run: launch it again with more hours (ZPUB_HOURS), it goes on from the chunks"; exit 1; }
"$ZPY" -m casmi26.zero.pub store --sim "$W/sim" --out "$J" || { echo "ZPUB FAILED: the store (the chunks stay in $W/sim on $(hostname))"; exit 1; }
ls -lh "$J" | awk 'NR > 1 {print "   " $5 "\t" $9}'
echo "ZPUB results: $J"
if [ "$(sed -n 's/.*"finished": *\([a-z]*\).*/\1/p' "$J/pub.json")" = true ]; then
  echo "ZPUB next: the column on the bench and in the pack (the next delivery's job reads $J by itself)"
else
  echo "ZPUB next: bash cluster/zero_pub.sh --submit   (again as it is: it goes on from the chunks of $W/sim on $(hostname))"
fi
echo "[$(date -Is)] zero_pub done"
