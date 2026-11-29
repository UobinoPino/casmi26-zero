#!/usr/bin/env bash
# The new pipeline on Kaggle in one go: the wheel, the kernel (kaggle/zero/zero.py), its run on the visible test, the
# checks on its log and, with --submit, the submission.
#
#   bash scripts/ship_zero.sh [--list main|known|library|derived|chain|chain4|pub|chainpub|chain4pub] [--submit] [--no-wheel] [--resume VERSION] [--run NAME] "MESSAGE"
#
#   --list      which list the kernel writes (main when left out). main is the pipeline. known (the known structures
#               alone, by their ranker) and library (only the candidates with a reference spectrum, by its similarity)
#               are the two lists that say, on the board, how much of the test each lane holds. derived is main with
#               lane 4's derivatives as a third set (a pack made after Phase 1 ran with lane 4): next to main, it says
#               what lane 4 is worth on the board. chain is main through the gate that reads the sets, and chain4 is
#               derived through it (a pack made with ZPACK_GATE, after the gate's lab, cluster/zero_gate.sh): next to
#               main, chain says what that gate is worth on the board. pub is main with the public column after the K
#               ranker (a pack made with ZPACK_PUB=1, after cluster/zero_pub.sh and cluster/zero_pubcol.sh): next to
#               main, it says what that column is worth on the board. chainpub and chain4pub are chain and chain4 with
#               that column (a pack made with ZPACK_GATE and ZPACK_PUB=1): next to chain and chain4, they say what the
#               column is worth on top of the gate. Each list has a kernel of its own, casmi26-z-LIST
#               (casmi26-z-main, casmi26-z-known, ...), clear of the datasets' names: the first push, under the
#               pack's own name casmi26-zero, was answered 409 Conflict.
#   --submit    submit the kernel when its log passes every check; without it the command that submits is printed
#   --no-wheel  the wheel on Kaggle is already this working tree's (a second list right after the first)
#   --resume V  version V of the kernel is already running or done: wait for it, check it, submit it
#   --run NAME  the pack of ZENC_RUN=NAME (dataset casmi26-zero-NAME, kernels casmi26-z-LIST-NAME)
# Needs on Kaggle the pack and the PubChem table (casmi26-zero, casmi26-zero-db: cluster/zero_pack.sh uploads them) and
# casmi26-wheels. The account is the one of kaggle/code-dataset/dataset-metadata.json.
#
# A kernel is submitted only if its log shows: the code of the wheel built here (a fingerprint of every module), the
# pack as the cluster wrote it, the PubChem table the bench ranked, the encoder's all copy (in a pack of several
# encoders read as one, cluster/zero_ens.sh: every encoder named with its copy), the list asked for, no molecule that
# broke a step, no step that fell back, no step cut short by the kernel's own limit of time (kaggle/zero/zero.py:
# HOURS; a note says how long the run took and what a hidden file three times as large would take), and the same
# lists the cluster made of the same file with the same pack. The
# log (log.txt) and what the kernel wrote (submission.csv, zinfer.json, zinfer_candidates.parquet) land in
# kout-zero[-NAME][-LIST]/ (not committed). The lines to read are printed at the end (ZINFER).
set -euo pipefail
cd "$(dirname "$0")/.."

LIST=main SUBMIT=0 WHEEL=1 RESUME="" RUN=""
usage='usage: bash scripts/ship_zero.sh [--list main|known|library|derived|chain|chain4|pub|chainpub|chain4pub] [--submit] [--no-wheel] [--resume VERSION] [--run NAME] "MESSAGE"'
while [[ $# -gt 0 && "$1" == --* ]]; do
  case "$1" in
    --list) LIST="${2:-}"; shift 2 ;;
    --submit) SUBMIT=1; shift ;;
    --no-wheel) WHEEL=0; shift ;;
    --resume) RESUME="${2:-}"; WHEEL=0; shift 2 ;;
    --run) RUN="${2:-}"; shift 2 ;;
    *) echo "unknown option $1"; echo "$usage"; exit 2 ;;
  esac
done
[[ $# == 1 && -n "$1" ]] || { echo "$usage"; exit 2; }
MSG="$1"
case "$LIST" in main|known|library|derived|chain|chain4|pub|chainpub|chain4pub) ;; *) echo "--list is main, known, library, derived, chain, chain4, pub, chainpub or chain4pub, not '$LIST'"; exit 2 ;; esac
GATED=0; case "$LIST" in main|derived|chain|chain4|pub|chainpub|chain4pub) GATED=1 ;; esac   # the lists that read the PubChem table
[[ -z "$RESUME" || "$RESUME" =~ ^[0-9]+$ ]] || { echo "--resume takes the kernel's version, a number"; exit 2; }

COMP=enveda-CASMI26-molecule-id-mass-spectra
say() { printf '\n==> %s\n' "$*"; }
VERSION=$(uv run python -c "import tomllib;print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")
DATASET=$(uv run python -c "import json;print(json.load(open('kaggle/code-dataset/dataset-metadata.json'))['id'])")
OWNER="${DATASET%%/*}"
PACK="casmi26-zero${RUN:+-$RUN}"
KERNEL="casmi26-z-$LIST${RUN:+-$RUN}"   # clear of the datasets' names (casmi26-zero...): a kernel pushed as casmi26-zero was answered 409 Conflict
ID="$OWNER/$KERNEL"
OUTDIR="kout-${PACK#casmi26-}"; [[ "$LIST" == main ]] || OUTDIR="$OUTDIR-$LIST"
WHL="kaggle/code-dataset/casmi26-$VERSION-py3-none-any.whl"
[[ -f kaggle/zero/zero.py ]] || { echo "no kaggle/zero/zero.py"; exit 1; }

if (( WHEEL )); then
  say "wheel $VERSION"
  uv run python scripts/build_code_dataset.py
fi
[[ -f "$WHL" ]] || { echo "no $WHL: run without --no-wheel"; exit 1; }
# The fingerprint the kernel prints of the package it installed (kaggle/zero/zero.py computes it the same way).
CODE=$(uv run python - "$WHL" "${RESUME:+resume}" <<'EOF'
import hashlib
import sys
import zipfile
from pathlib import Path

wheel = zipfile.ZipFile(sys.argv[1])
names = sorted(n for n in wheel.namelist() if n.startswith("casmi26/") and n.endswith(".py"))
need = [f"casmi26/zero/{n}.py" for n in ("infer", "lanes", "libev", "table", "rank", "encoder", "encdata", "bench", "fp", "lane4", "derive", "ensemble")]
need += [f"casmi26/{n}.py" for n in ("data", "spectra", "databases", "metric", "submission", "paths")]
missing = [n for n in need if n not in names]
if missing:
    sys.exit(f"missing from the wheel: {missing}")
if sys.argv[2] != "resume":  # (a run that is resumed is checked against the wheel it was pushed with)
    stale = [n for n in names if not (Path("src") / n).exists() or (Path("src") / n).read_bytes() != wheel.read(n)]
    if stale:
        sys.exit(f"the wheel in kaggle/code-dataset is not this working tree's ({len(stale)} modules differ, e.g. {stale[:3]}): "
                 "run without --no-wheel")
print(hashlib.md5("\n".join(f"{n} {hashlib.md5(wheel.read(n)).hexdigest()}" for n in names).encode()).hexdigest()[:12])
EOF
)
echo "code $CODE"

if (( WHEEL )); then
  uv run kaggle datasets version -p kaggle/code-dataset -m "casmi26 $VERSION, code $CODE ($(git rev-parse --short HEAD 2>/dev/null || echo "no commit"))"
  sleep "${SETTLE:-30}"
  for i in $(seq 1 60); do
    status=$(uv run kaggle datasets status "$DATASET" 2>&1 || true)
    if [[ "$status" == *ready* ]]; then echo "the wheel is on Kaggle"; break; fi
    if [[ $i == 60 ]]; then echo "the wheel's dataset is not ready after 30 minutes: $status"; exit 1; fi
    sleep 30
  done
fi

if [[ -z "$RESUME" ]]; then
  say "what the kernel attaches"
  need=("$PACK" casmi26-wheels)
  if (( GATED )); then need+=(casmi26-zero-db); fi
  for d in "${need[@]}"; do
    status=$(uv run kaggle datasets status "$OWNER/$d" 2>&1 || true)
    if [[ "$status" != *ready* ]]; then
      echo "  $d is not ready on Kaggle: $(tail -1 <<<"$status")"
      echo "  the pack and the PubChem table are uploaded by the cluster: bash cluster/zero_pack.sh --submit"
      exit 1
    fi
    echo "  $d: ready"
  done

  K=$(mktemp -d)
  trap 'rm -rf "$K"' EXIT
  sed -e "s/^LIST = .*/LIST = \"$LIST\"/" -e "s/^PACK = .*/PACK = \"$PACK\"/" kaggle/zero/zero.py > "$K/zero.py"
  if [[ $(grep -cE "^(LIST = \"$LIST\"|PACK = \"$PACK\")$" "$K/zero.py") != 2 ]]; then
    echo "kaggle/zero/zero.py has no LIST and PACK lines to set"; exit 1
  fi
  IMAGE=""
  if [[ -s kaggle/docker_image.txt ]]; then IMAGE=$(head -1 kaggle/docker_image.txt | tr -d '[:space:]'); fi
  uv run python - "$K" "$OWNER" "$KERNEL" "$PACK" "$LIST" "$COMP" "$IMAGE" <<'EOF'
import json
import sys

folder, owner, kernel, pack, which, comp, image = sys.argv[1:8]
compile(open(folder + "/zero.py").read(), "zero.py", "exec")
data = [f"{owner}/casmi26-code", f"{owner}/casmi26-wheels", f"{owner}/{pack}"] + ([f"{owner}/casmi26-zero-db"] if which in ("main", "derived", "chain", "chain4", "pub", "chainpub", "chain4pub") else [])
meta = {"id": f"{owner}/{kernel}", "title": kernel, "code_file": "zero.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": False, "dataset_sources": data,
        "competition_sources": [comp], "kernel_sources": [], "model_sources": []}
if image:  # the image our RDKit wheel was built for (kaggle/docker_image.txt, see scripts/ship.sh --image-from)
    meta["docker_image"] = image
json.dump(meta, open(folder + "/kernel-metadata.json", "w"), indent=2)
EOF

  say "push $KERNEL (list $LIST)"
  out=$(uv run kaggle kernels push -p "$K" 2>&1 || true)
  echo "$out"
  VER=$(grep -oE 'version [0-9]+' <<<"$out" | tail -1 | awk '{print $2}' || true)
  if [[ -z "$VER" ]]; then
    echo "the kernel was not pushed (see the message above)"
    echo "  what Kaggle knows of a kernel $KERNEL: $(uv run kaggle kernels status "$ID" 2>&1 | tail -1 | sed "s#$OWNER/##g" | cut -c1-200)"
    if grep -q "409" <<<"$out"; then
      echo "  409 Conflict: the name is taken on the account (a kernel or a dataset called $KERNEL, or a kernel with this title), or this kernel is open in the browser"
    fi
    exit 1
  fi
  sleep "${SETTLE:-30}"
else
  VER="$RESUME"
fi
again="bash scripts/ship_zero.sh --list $LIST${RUN:+ --run $RUN} --resume $VER$( (( SUBMIT )) && echo " --submit" || true) \"$MSG\""
manual="uv run kaggle competitions submit $COMP -k $ID -v $VER -f submission.csv -m \"$MSG\""

say "waiting for $KERNEL v$VER (a look every ${POLL:-30} s)"
state=""
for t in $(seq 1 "${WAIT:-360}"); do
  status=$(uv run kaggle kernels status "$ID" 2>&1 || true)
  word=$(grep -oiE 'status "[^"]+"' <<<"$status" | tail -1 | tr '[:upper:]' '[:lower:]' || true)
  case "$word" in
    *complete*) state=complete; break ;;
    *error*|*cancel*) state=failed; break ;;
  esac
  sleep "${POLL:-30}"
done
if [[ -z "$state" ]]; then
  echo "the run has not finished. When it has: $again"
  exit 1
fi

rm -rf "$OUTDIR"
mkdir -p "$OUTDIR"
uv run kaggle kernels output "$ID" -p "$OUTDIR" >/dev/null 2>&1 || echo "  the download of the kernel's output failed"
LOG=$(ls "$OUTDIR"/*.log 2>/dev/null | head -1 || true)
TXT="$OUTDIR/log.txt"
if [[ -z "$LOG" ]]; then
  echo "no log was downloaded: NOT submitted. Again: $again"
  exit 1
fi
uv run python - "$LOG" "$TXT" <<'EOF'
import json
import sys

raw = open(sys.argv[1], encoding="utf-8", errors="replace").read()
try:  # Kaggle's log is a list of records; their text is in "data"
    text = "".join(r.get("data", "") for r in json.loads(raw))
except Exception:
    text = raw
open(sys.argv[2], "w", encoding="utf-8").write(text)
EOF

show() {  # the lines to read, then the end of the log when the run stopped
  grep -E "^(casmi26 [0-9]|ZINFER)" "$TXT" | cut -c1-400 || true
}
if [[ "$state" == failed ]]; then
  say "$KERNEL v$VER FAILED on Kaggle"
  show
  echo "  the log ends ($TXT):"
  grep -vE "SyntaxWarning|NbConvertApp|^[[:space:]]*$" "$TXT" | tail -15 | cut -c1-300 | sed 's/^/    /' || true
  if grep -q "is not a supported wheel on this platform" "$TXT"; then
    echo "  -> Kaggle ran it in an image with another Python than our RDKit wheel's: see kaggle/docker_image.txt (scripts/ship.sh --image-from)"
  fi
  echo "NOT submitted"
  exit 1
fi

say "$KERNEL v$VER: checks"
ok=0
expect() { if grep -qF -- "$2" "$TXT"; then echo "  ok    $1"; else echo "  FAIL  $1 (no: $2)"; ok=1; fi; }
refuse() { if grep -qF -- "$2" "$TXT"; then echo "  FAIL  $1 (found: $2)"; ok=1; else echo "  ok    $1"; fi; }
expect "the code of the wheel built here" "ZINFER code $CODE "
expect "the pack as the cluster wrote it" "files, each of the size the cluster wrote"
if (( GATED )); then expect "the PubChem table the bench ranked" "structures, the bench's table"; fi
if [[ "$LIST" == derived || "$LIST" == chain4 || "$LIST" == chain4pub ]]; then expect "the derivatives are in the list" ", D by its "; fi
if [[ "$LIST" == chain* ]]; then expect "the list follows the gate's chain" "the list $LIST follows it at strength "; fi
if [[ "$LIST" == pub ]]; then expect "the list follows the public column" "the list pub follows it: its first structure is another than main's for "; fi
if [[ "$LIST" == chain*pub ]]; then expect "the list follows the public column" "the list $LIST follows it: with the constants, its first structure is another than "; fi
if grep -qF "ZINFER encoders: " "$TXT"; then   # a pack of several encoders read as one (cluster/zero_ens.sh): each is named with its copy
  expect "the pack's encoders, read as one" " encoders read as one ("
  folds="$(grep -m1 -F "ZINFER encoders: " "$TXT" | grep -oE "[A-Za-z0-9_]+ fold" | sed 's/ fold$//' | tr '\n' ' ' || true)"
  [[ -z "$folds" ]] || echo "  note  fold copies in the pack, of ${folds% }: no all copy of them was trained (cluster/zero_all.sh trains it)"
else
  expect "the encoder's all copy" "encoder all copy"
fi
expect "the list asked for" "ZINFER list $LIST "
expect "submission written" "ZINFER SUBMISSION written"
expect "no molecule broke a step, no step fell back" "ZINFER molecules that broke a step: 0 | steps that fell back: 0"
expect "the lists compared with the cluster's" "ZINFER rehearsal: the same first structure as on the cluster for"
refuse "the lists are the cluster's" "DIFFERENT"
expect "the run reached its end" "ZINFER DONE list $LIST"
refuse "no failed step" "FAILED"
refuse "no fallback" "FALLBACK"
refuse "every step had its time" "TIME SHORT"
refuse "no error" "Traceback"
[[ -s "$OUTDIR/submission.csv" ]] || { echo "  FAIL  no submission.csv among the kernel's output"; ok=1; }
uv run python - "$OUTDIR/zinfer.json" <<'EOF' || true   # how long it took, against the time the kernel gives itself
import json
import sys

def span(seconds):
    return f"{seconds / 3600:.2f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min" if seconds >= 120 else f"{seconds:.0f} s"


try:
    info = json.load(open(sys.argv[1]))
    took, limit = float(info["seconds"]), 3600.0 * float((info.get("time") or {}).get("hours") or 0.0)
    if limit:
        late = 3 * took > 0.85 * limit   # (casmi26.zero.infer keeps the last 15% for the steps it cannot cut)
        print(f"  note  the run took {span(took)} for the {info['molecules']:,} molecules of the visible test; the kernel gives itself "
              f"{span(limit)}. The scoring run reads a hidden file: one three times as large would take about {span(3 * took)}"
              + (", and the kernel would then leave lane 4 and the pieces out for part of its molecules" if late else ""))
except Exception:
    pass
EOF

say "$KERNEL v$VER: what it did"
show
if (( ok )); then
  if grep -qF "ZINFER code " "$TXT" && ! grep -qF "ZINFER code $CODE " "$TXT"; then
    echo "  -> the kernel ran another wheel than the one built here (Kaggle had not finished reading the new one): bash scripts/ship_zero.sh --no-wheel ..."
  fi
  echo "checks failed: NOT submitted (log: $TXT)"
  exit 1
fi
if (( SUBMIT )); then
  say "submit $KERNEL v$VER"
  if uv run kaggle competitions submit "$COMP" -k "$ID" -v "$VER" -f submission.csv -m "$MSG"; then
    echo "submitted: $KERNEL v$VER, \"$MSG\""
  else
    echo "Kaggle refused the submission (see above). Later: $manual"
    exit 1
  fi
else
  echo "checks passed, not submitted (no --submit). To submit this run:"
  echo "  $manual"
fi
