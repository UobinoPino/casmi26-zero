#!/usr/bin/env bash
# Class 3 offline (cluster/c3.py), results in $CASMI_RESULTS/c3:
#   set     the offline class-3 set (K3 molecules whose answer is in no source) + MassSpecGym / NPLIB1 membership
#   frigid  heliosli's FRIGID + E1 (Kaggle dataset heliosli/casmi26-frigid-e1) on 40 class-3 molecules, GPU 0, in the
#           background: does it run on an L4, seconds per molecule, its runner's code in the log (for the next step:
#           FRIGID from our own fold-safe fingerprints). E1 was trained on the competition's train, which holds these
#           molecules: its hit rates here are an upper bound, not a test.
#   edit    structure editing + ModiFinder-lite + ModiFinder (its own environment), C3 and C3h, gate and board estimate
#   np67    the 67M natural-product-like library (figshare, downloaded in the background at the start): coverage
# A finished step is not redone (delete its output to redo it). C3_STEPS="set edit" runs only those.
#   bash cluster/submit.sh --name c3 --host gpu01 --gpus 1 --cpus 32 --mem 128 --hours 8 --no-stage -- bash cluster/c3.sh
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"
export KP_TAG=-v4
source "$here/kp_common.sh"                 # kenv, ds, train, code, F, SPL, K (kp-v4 results), W (its scratch), P
C="$R0/c3"; X="/scratch_local/$USER/c3"; mkdir -p "$C" "$X"
STEPS="${C3_STEPS:-set frigid edit np67}"
has() { [[ " $STEPS " == *" $1 "* ]]; }
q="$R0/kp/queries.parquet"
roots=(/scratch_local/"$USER"/casmi-data-b0487/datasets /scratch_local/"$USER"/casmi-data-dg16/datasets /work/"$USER"/casmi-data/datasets "$CASMI_MASTER"/datasets)
fd() { local f; f="$(find "${roots[@]}" "$@" 2>/dev/null | head -1)"; [ -n "$f" ] && dirname "$f"; }
pop="$(fd -name pc_ik14.npy -path '*popularity*')"
tier="$ds/casmi26-pubchem-tier"
c3py() { PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" "$here/c3.py" "$@"; }
echo "[$(date -Is)] c3 on $(hostname): steps '$STEPS'; results $C; scratch $X ($(df -h /scratch_local | tail -1 | awk '{print $4}') free)"
printf '  %-6s %s\n' queries "$q" tier "$tier" pop "${pop:-NOT FOUND (PubChem keys computed from SMILES)}" hits "$K/hits.parquet"

# ---- downloads in the background: the 67M library (figshare collection 6482266), MassSpecGym's labels
if has np67 && ! ls "$X"/np67/*.* >/dev/null 2>&1; then
  ( mkdir -p "$X/np67" && "$kenv/bin/python" - "$X/np67" <<'PY'
import json, re, subprocess, sys, urllib.request
out = sys.argv[1]
get = lambda u: json.load(urllib.request.urlopen(u, timeout=120))
files = []
for a in get("https://api.figshare.com/v2/collections/6482266/articles?page_size=100"):
    for f in get(f"https://api.figshare.com/v2/articles/{a['id']}").get("files", []):
        print(f"  figshare | {a['title'][:50]} | {f['name']} | {f['size'] / 1e9:.2f} GB", flush=True)
        files.append(f)
pick = [f for f in files if re.search(r"100.?million.*\.(smi|txt)", f["name"], re.I)] \
    or [f for f in files if re.search(r"67M.*\.(smi|txt|csv|json)", f["name"], re.I)] \
    or [f for f in files if re.search(r"\.(smi|txt|csv|json)(\.gz|\.zip|\.bz2|\.xz)?$", f["name"], re.I) and "coconut" not in f["name"].lower()]
if not pick:
    sys.exit("no SMILES file found in the collection")
f = max(pick, key=lambda f: f["size"])
print(f"DOWNLOAD {f['name']} ({f['size'] / 1e9:.2f} GB)", flush=True)
subprocess.run(["curl", "-sSL", "--retry", "5", "-o", f"{out}/{f['name']}.part", f["download_url"]], check=True)
subprocess.run(["mv", f"{out}/{f['name']}.part", f"{out}/{f['name']}"], check=True)
print("DOWNLOADED", flush=True)
PY
  ) > "$C/np67_download.log" 2>&1 &
  dl67=$!
fi
msg="$X/MassSpecGym.tsv"
[ -s "$msg" ] || curl -sSL --retry 3 -o "$msg" "https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/main/data/MassSpecGym.tsv" \
  || { echo "MassSpecGym labels not downloaded"; rm -f "$msg"; }
npl="$(find /work/"$USER" /scratch_local/"$USER" -maxdepth 7 -name labels.tsv -path '*canopus*' 2>/dev/null | head -1)"
seen=(); [ -s "$msg" ] && seen+=("msg=$msg"); [ -n "$npl" ] && seen+=("nplib1=$npl")
echo "  public training sets: ${seen[*]:-none} $( [ -n "$npl" ] || echo '(NPLIB1 labels not on this node: not checked)')"

# ---- the second pool (kp-v4's scratch copy, rebuilt if the scratch was wiped) and its raw sources
coco="$(fd -name coco_meta.pkl -path '*coconut-casmi26-candidates*')"; bio="$(fd -name bio_meta.pkl -path '*casmi-chebi-lmsd-structures*')"
pcl="$(fd -name pubchemlite_meta.pkl)"
srcs=(); [ -n "$coco" ] && srcs+=("coconut=$coco:coco"); [ -n "$bio" ] && srcs+=("chebi_lmsd=$bio:bio"); [ -n "$pcl" ] && srcs+=("pubchemlite=$pcl:pubchemlite")
if [ ! -f "$W/pool2.parquet" ]; then
  PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" "$here/kp_c1.py" pool2 ${coco:+--coco "$coco"} ${bio:+--bio "$bio"} ${pcl:+--pclite "$pcl"} \
    --v2pool "$ds/casmi26-v2-pool" --out "$W/pool2.parquet" || exit 1
fi

# ---- the class-3 set
if has set && [ ! -f "$C/c3_set.parquet" ]; then
  c3py set --queries "$q" --splits "$SPL" --train "$train" --tier "$tier" ${pop:+--pop "$pop"} --code "$code" \
    --pool "$ds/casmi26-v2-pool" --pool2 "$W/pool2.parquet" --seen "${seen[@]}" --src "${srcs[@]}" --out "$C/c3_set.parquet" --procs "$((P - 4))" \
    2>&1 | tee "$C/set.log" || exit 1
fi
[ -f "$C/c3_set.parquet" ] || { echo "no class-3 set" >&2; exit 1; }

# ---- FRIGID + E1 smoke run (GPU 0, background)
frun() {
  local dl="$X/frigid_dl" A="$X/frigid_assets" site="$X/frigid_site"
  if [ ! -f "$dl/.done" ]; then
    rm -rf "$dl"; mkdir -p "$dl"
    (cd "$CASMI_REPO" && uv run --group dev kaggle datasets download -d heliosli/casmi26-frigid-e1 -p "$dl" --unzip) || return 1
    touch "$dl/.done"
  fi
  local src; src="$(dirname "$(find "$dl" -name frigid_runner.py | head -1)")"
  [ -f "$src/DLM.ckpt" ] || { echo "no frigid_runner.py next to DLM.ckpt in $dl"; find "$dl" -maxdepth 3 | head -40; return 1; }
  rm -rf "$A"; mkdir -p "$A"
  for f in "$src"/*; do
    b="$(basename "$f")"
    case "$b" in wheels313.tar|frigid_src.tar|safes.tar|patches.tar) tar -xf "$f" -C "$A" ;; *) ln -sfn "$f" "$A/$b" ;; esac
  done
  echo "== heliosli/casmi26-frigid-e1"; ls -la "$A"; du -shL "$A"/* 2>/dev/null | sort -h | tail -12
  for f in "$A"/*.md "$A"/*.txt "$A"/*.json; do [ -f "$f" ] && { echo "== $f"; head -c 4000 "$f"; echo; }; done
  echo "== frigid_runner.py (whole file: the next step feeds it our own fingerprints)"; cat "$A/frigid_runner.py"; echo "== end of frigid_runner.py"
  local whl=("$A"/wheels313/*.whl)
  [ -e "${whl[0]}" ] || { echo "no wheels in $A/wheels313"; return 1; }
  local pyv; pyv="$(ls "$A"/wheels313/*.whl | grep -oE -- '-cp3[0-9]+' | sort | uniq -c | sort -rn | head -1 | grep -oE '3[0-9]+$')"
  pyv="${pyv:-313}"; pyv="${pyv:0:1}.${pyv:1}"
  local fenv="$X/fenv-$pyv"
  if [ ! -x "$fenv/bin/python" ] || ! "$fenv/bin/python" -c "import torch, rdkit, pandas" 2>/dev/null; then
    rm -rf "$fenv"; uv venv -q --seed --python "$pyv" "$fenv" && \
      uv pip install -q --python "$fenv/bin/python" torch==2.10.0 numpy pandas pyarrow scipy rdkit || return 1
  fi
  rm -rf "$site"; "$fenv/bin/pip" install -q --no-index --no-deps --target "$site" "${whl[@]}" || return 1
  [ -f "$A/patches/safe__init__.py" ] && cp "$A/patches/safe__init__.py" "$site/safe/__init__.py"
  rm -rf "$X/frigid_safes"; cp -rL "$A/safes" "$X/frigid_safes" 2>/dev/null || cp -r "$A/safes/." "$X/frigid_safes/"
  local hf="$X/frigid_safes/models--datamol-io--safe-gpt"
  for nb in config.json:5ddeb0c57ef8aefeeb6891293106c1ab0849113e generation_config.json:de09b1521f1d2e98b57d8c1e1fa9f2587aaf5ef5 \
            tokenizer.json:a7e35ca3822494f507c15f135dbaaf9f4be2a386; do
    local p="$hf/snapshots/3d5fa0988383e898d5ac5db7cd52bf715bc37061/${nb%%:*}"
    [ -s "$p" ] || { rm -f "$p"; cp "$hf/blobs/${nb##*:}" "$p" 2>/dev/null; }
  done
  echo "== FRIGID environment: Python $pyv, $(ls "${whl[@]}" | wc -l) wheels; GPU $(nvidia-smi -L | head -1)"
  local fr="$X/fr"; mkdir -p "$fr"
  # FRIGID uses no database, so any molecule measures it: gold (Enveda's own natural products), class 3 or not
  c3py frigid-in --set "$C/c3_set.parquet" --queries "$q" --schema "$CASMI_MASTER/competition/test.parquet" --out "$fr" \
    --n "${C3_FRIGID_N:-40}" --any --roles "${C3_FRIGID_ROLES:-gold}" || return 1
  local t0 try mod pkg
  for try in 1 2 3 4 5 6 7 8; do       # Kaggle's image has packages his wheels leave out: install what is missing, retry
    t0=$(date +%s); rm -f "$C/frigid_smoke.jsonl"
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$site" HF_HUB_OFFLINE=1 HF_HUB_CACHE="$X/frigid_safes" \
      "$fenv/bin/python" "$A/frigid_runner.py" --test "$fr/test.parquet" --formulas "$fr/formulas.tsv" --out "$C/frigid_smoke.jsonl" \
      --assets "$A" --deadline "$((t0 + ${C3_FRIGID_MIN:-120} * 60))" > "$X/frigid_run.log" 2>&1
    cat "$X/frigid_run.log"
    mod="$(grep -oE "No module named '[^']+'" "$X/frigid_run.log" | head -1 | sed -E "s/.*'([^'.]+).*'/\1/")"
    [ -n "$mod" ] || break
    case "$mod" in sklearn) pkg=scikit-learn ;; yaml) pkg=pyyaml ;; pytorch_lightning) pkg=pytorch-lightning ;; PIL) pkg=pillow ;;
                    cv2) pkg=opencv-python-headless ;; *) pkg="${mod//_/-}" ;; esac
    echo "== missing module $mod: installing $pkg into the FRIGID environment (try $try)"
    uv pip install -q --python "$fenv/bin/python" "$pkg" "torch==2.10.0" || return 1
  done
  echo "FRIGID finished in $(( $(date +%s) - t0 )) s for $(( $(wc -l < "$fr/formulas.tsv") - 1 )) molecules"
  cp "$fr/truth.csv" "$fr/formulas.tsv" "$C/"
  [ -s "$C/frigid_smoke.jsonl" ] && c3py frigid-score --dir "$fr" --preds "$C/frigid_smoke.jsonl"
}
if has frigid && [ ! -s "$C/frigid_smoke.jsonl" ]; then
  frun > "$C/frigid.log" 2>&1 &
  frpid=$!
fi

# ---- structure editing + ModiFinder
if has edit && [ ! -f "$C/edit/edit_metrics.csv" ]; then
  mfe="$CASMI_NODE/mfenv"
  if ! "$mfe/bin/python" -c "import modifinder" 2>/dev/null; then
    rm -rf "$mfe"; uv venv -q --python 3.12 "$mfe" && uv pip install -q --python "$mfe/bin/python" modifinder "rdkit==2025.3.6" pandas pyarrow \
      || echo "ModiFinder environment not built: the ranking runs with ModiFinder-lite only"
  fi
  mf=""
  if "$mfe/bin/python" -c "import modifinder" 2>/dev/null; then
    [ -f "$C/mfpairs.parquet" ] || c3py mfpairs --set "$C/c3_set.parquet" --queries "$q" --hits "$K/hits.parquet" --splits "$SPL" \
      --train "$train" --query-rows "$q.rows.npy" --out "$C/mfpairs.parquet"
    [ -f "$C/mf.parquet" ] || "$mfe/bin/python" "$here/c3_mf.py" --pairs "$C/mfpairs.parquet" --out "$C/mf.parquet" --procs "$((P - 6))" 2>&1 \
      | grep -v Warning
    [ -f "$C/mf.parquet" ] && mf="$C/mf.parquet"
  fi
  c3py edit --set "$C/c3_set.parquet" --queries "$q" --hits "$K/hits.parquet" --fp-npz "$F.npz" --fp-csv "$F.csv" --code "$code" \
    --bits "$ds/casmi26-v2-pool/fp_bits.npy" --scores "$K/rank2_nopop/kp_scores.parquet" ${mf:+--mf "$mf"} --out "$C/edit" \
    --procs "$((P - 6))" 2>&1 | tee "$C/edit.log"
fi

# ---- the 67M library
if has np67 && [ ! -f "$C/np67.parquet" ]; then
  [ -n "${dl67:-}" ] && { echo "[$(date -Is)] waiting for the 67M download"; wait "$dl67"; }
  cat "$C/np67_download.log" 2>/dev/null | tail -n 30
  f67=(); for f in "$X"/np67/*; do [[ -f "$f" && "$f" != *.part ]] && f67+=("$f"); done
  if [ ${#f67[@]} -gt 0 ]; then
    c3py np67 --set "$C/c3_set.parquet" --file "${f67[@]}" --out "$C/np67.parquet" --procs "$((P - 4))" \
      --keys "$CASMI_REPO/src/casmi26/c3r_keys.txt" --train "$train" 2>&1 | tee "$C/np67.log"
  else
    echo "NO 67M FILE: see $C/np67_download.log"
  fi
fi

if [ -n "${frpid:-}" ]; then echo "[$(date -Is)] waiting for FRIGID"; wait "$frpid"; fi
echo "== FRIGID (full log: $C/frigid.log)"
sed -n '/== end of frigid_runner.py/,$p' "$C/frigid.log" 2>/dev/null | grep -vE "^\s*$" | tail -n 60
echo "[$(date -Is)] c3 done"
