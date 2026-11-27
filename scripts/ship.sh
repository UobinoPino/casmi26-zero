#!/usr/bin/env bash
# Ship to Kaggle in one go: tests, commit + push, wheel upload (CI only syncs pushes to main), kernel
# runs, log checks, and (with --submit) the submissions of the kernels whose logs pass.
#
#   bash scripts/ship.sh [--add "FILES"] [--commit "MESSAGE"] [--submit | --push-only] DIR "MESSAGE" [DIR "MESSAGE" ...]
#
#   bash scripts/ship.sh --add "src/casmi26/ranker_c2.json scripts/ship.sh" \
#       --commit "v0.16.0: class-2 ranker" --submit \
#       kaggle/submit-fusion-gate "0.358 + v0.16 fixes" \
#       kaggle/submit-fusion-c2 "0.358 + fixes + class 2 (isorank + fragtree)"
#
# A kernel is submitted only if its log shows the package version of pyproject.toml, a fused
# submission (our list for a kernel with ENGINE_B = False; no fallback, no "alone", no FAILED
# step), every fold encoder it attaches, the single-spectrum encoder as fp_m1, a v0.16+ ranker
# (no "ranker from before v0.16" warning), and for a RANKER variant its ranker file found and
# used; a class-3 variant
# (denovo_order=c3) also needs the decoder attached and the forward model, C3 ranker and gate
# loaded. Logs land in kout-<name>/ (not committed). --push-only: upload the wheel and push the
# kernels, then stop (training notebooks such as kaggle/train-fpgen, which run for hours). Each kernel
# is checked and submitted as soon as its own run completes (the others may still be running). A push
# Kaggle refuses for its limit on simultaneous GPU sessions waits in a queue and goes out as soon as
# a running notebook finishes. A submission Kaggle refuses (the daily limit) is tried again every 10
# minutes. The combined-notebook kernels (kaggle/submit-v29-*) are checked
# stage by stage instead (check_v29).
#
# --image-from OWNER/KERNEL: run every kernel in the Docker image of that kernel (one that ran before
# Kaggle moved new notebooks to Python 3.13 on 2026-10-02: our RDKit wheel and the public datasets'
# packages are built for Python 3.12). The image is kept in kaggle/docker_image.txt and used by every
# later push, with or without the option; delete the file to go back to Kaggle's current image.
set -euo pipefail
cd "$(dirname "$0")/.."

ADD="" MSG="" SUBMIT=0 PUSH_ONLY=0 IMAGE_FROM=""
while [[ $# -gt 0 && "$1" == --* ]]; do
  case "$1" in
    --image-from) IMAGE_FROM="$2"; shift 2 ;;
    --add) ADD="$2"; shift 2 ;;
    --commit) MSG="$2"; shift 2 ;;
    --submit) SUBMIT=1; shift ;;
    --push-only) PUSH_ONLY=1; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
if (( $# == 0 || $# % 2 )); then echo "give kernel directories and submission messages in pairs"; exit 2; fi
COMP=enveda-CASMI26-molecule-id-mass-spectra
VERSION=$(uv run python -c "import tomllib;print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")
DATASET=$(uv run python -c "import json;print(json.load(open('kaggle/code-dataset/dataset-metadata.json'))['id'])")
say() { printf '\n==> %s\n' "$*"; }

IMAGE_FILE=kaggle/docker_image.txt
if [[ -n "$IMAGE_FROM" ]]; then
  say "Docker image of $IMAGE_FROM"
  tmp=$(mktemp -d)
  uv run kaggle kernels pull "$IMAGE_FROM" -m -p "$tmp" >/dev/null || { echo "could not read $IMAGE_FROM"; exit 1; }
  img=$(uv run python -c "import json,sys;print(json.load(open(sys.argv[1]+'/kernel-metadata.json')).get('docker_image') or '')" "$tmp")
  rm -rf "$tmp"
  [[ -n "$img" ]] || { echo "Kaggle gave no Docker image for $IMAGE_FROM: nothing pushed"; exit 1; }
  echo "$img" > "$IMAGE_FILE"
fi
DOCKER_IMAGE=""
if [[ -s "$IMAGE_FILE" ]]; then DOCKER_IMAGE=$(head -1 "$IMAGE_FILE" | tr -d '[:space:]'); echo "kernels run in $DOCKER_IMAGE"; fi

say "tests"
uv run pytest -q

if [[ -n "$ADD" ]]; then
  say "commit and push"
  for f in $ADD; do  # a path that is neither on disk nor tracked (e.g. no c3rank.json) is skipped
    if [[ -e "$f" ]] || git ls-files --error-unmatch "$f" >/dev/null 2>&1; then
      git add "$f"
    else
      echo "  skipped $f: not found"
    fi
  done
  if ! git diff --cached --quiet; then git commit -m "${MSG:-ship $VERSION}"; fi
  git push
fi

C3=0 V29=0  # a class-3 / combined-notebook kernel among them: its files must be in the wheel
for ((a = 1; a <= $#; a += 2)); do
  f="${!a}/submit.py"
  [[ -f "$f" ]] && grep -q "denovo_order=c3" "$f" && C3=1
  [[ -f "$f" ]] && grep -q "casmi26.v29" "$f" && V29=1
done

say "wheel $VERSION -> $DATASET"
uv run python scripts/build_code_dataset.py
WHEEL="kaggle/code-dataset/casmi26-$VERSION-py3-none-any.whl"
[[ -f "$WHEEL" ]] || { echo "no $WHEEL"; exit 1; }
uv run python - "$WHEEL" "$C3" "$V29" <<'EOF'
import os, sys, zipfile
names = zipfile.ZipFile(sys.argv[1]).namelist()
need = ["casmi26/ranker.json", "casmi26/ranker_c2.json", "casmi26/fragmodel.json", "casmi26/isorank.json",
        "casmi26/cleavage.json", "casmi26/fragtree.py", "casmi26/isorank.py"]
if sys.argv[2] == "1":  # c3rank.json only when casmi26-c3 fit kept the ranker
    need += ["casmi26/c3.py", "casmi26/fpgen.py", "casmi26/fwdmodel.json", "casmi26/c3gate.json"]
    if os.path.exists("src/casmi26/c3rank.json"):
        need.append("casmi26/c3rank.json")
if sys.argv[3] == "1":  # the combined public notebooks (kaggle/v29)
    need += [f"casmi26/v29/{n}" for n in ("__init__.py", "assemble.py", "pv.py", "pv_fp.py", "casmi_engine.py",
                                          "eng_runner.py", "probe_core2.py", "pc_runner.py", "fusion_core.py",
                                          "frag_rescore.py", "fiora_fuse.py", "pc_join.py", "surrogate.py",
                                          "adducts.py", "safe_tail.py")]
missing = [n for n in need if n not in names]
print("wheel holds:", ", ".join(n.split("/", 1)[1] for n in need if n in names))
sys.exit(f"missing from the wheel: {missing}" if missing else 0)
EOF
uv run kaggle datasets version -p kaggle/code-dataset -m "casmi26 $VERSION ($(git rev-parse --short HEAD))"
sleep 30
for i in $(seq 1 60); do
  status=$(uv run kaggle datasets status "$DATASET" 2>&1 || true)
  files=$(uv run kaggle datasets files "$DATASET" 2>&1 || true)
  if [[ "$status" == *ready* && "$files" == *"casmi26-$VERSION-py3-none-any.whl"* ]]; then
    echo "dataset ready with casmi26-$VERSION"; break
  fi
  [[ $i == 60 ]] && { echo "dataset not ready after 30 min: $status"; exit 1; }
  sleep 30
done

declare -a IDS=() VERS=() DIRS=() MSGS=() UNPUSHED=() QDIRS=() QMSGS=()
push() {  # push <dir> <msg>: 0 pushed, 2 refused by the limit on simultaneous GPU sessions, 1 other
  local dir="$1" msg="$2" id out ver
  id=$(uv run python -c "import json,sys;print(json.load(open(sys.argv[1]+'/kernel-metadata.json'))['id'])" "$dir")
  say "push $id"
  local src="$dir"
  if [[ -n "$DOCKER_IMAGE" ]]; then  # the same kernel, with the image written into its metadata
    src=$(mktemp -d); cp -r "$dir"/. "$src"/
    uv run python -c "
import json, sys
f = sys.argv[1] + '/kernel-metadata.json'
m = json.load(open(f)); m['docker_image'] = sys.argv[2]
json.dump(m, open(f, 'w'), indent=2)" "$src" "$DOCKER_IMAGE"
  fi
  out=$(uv run kaggle kernels push -p "$src" 2>&1 || true); echo "$out"
  [[ "$src" == "$dir" ]] || rm -rf "$src"
  ver=$(grep -oE 'version [0-9]+' <<<"$out" | tail -1 | awk '{print $2}' || true)
  if [[ -n "$ver" ]]; then IDS+=("$id") VERS+=("$ver") DIRS+=("$dir") MSGS+=("$msg"); return 0; fi
  if grep -qiE 'session count|session limit' <<<"$out"; then return 2; fi
  return 1
}
while (( $# )); do
  dir="$1" msg="$2"; shift 2
  rc=0; push "$dir" "$msg" || rc=$?
  if (( rc == 2 )); then  # queued: pushed as soon as a running notebook finishes
    echo "  queued (GPU sessions busy): $dir"; QDIRS+=("$dir") QMSGS+=("$msg")
  elif (( rc )); then
    echo "  NOT pushed: $dir (see the message above)"; UNPUSHED+=("$dir \"$msg\"")
  fi
done

(( ${#IDS[@]} + ${#QDIRS[@]} )) || { echo "no kernel pushed"; exit 1; }
if (( PUSH_ONLY )); then
  say "pushed (not waiting)"
  for q in "${!QDIRS[@]}"; do UNPUSHED+=("${QDIRS[$q]} \"${QMSGS[$q]}\""); done
  if (( ${#UNPUSHED[@]} )); then echo "  not pushed: ${UNPUSHED[*]}"; fi
  for k in "${!IDS[@]}"; do echo "  ${IDS[$k]} v${VERS[$k]}: uv run kaggle kernels status ${IDS[$k]}"; done
  exit 0
fi

check_v4b() {  # the public 0.409 notebook with our list (kaggle/v4b): every stage on the smoke run
  local log="$1" dir="$2" ok=0
  expect() { if grep -qF -- "$2" "$log"; then echo "  ok    $1"; else echo "  FAIL  $1 (no: $2)"; ok=1; fi; }
  refuse() { if grep -qF -- "$2" "$log"; then echo "  FAIL  $1 (found: $2)"; ok=1; else echo "  ok    $1"; fi; }
  expect "package version $VERSION" "casmi26 $VERSION"
  expect "inputs and GPU" "Inputs ready; GPU:"
  expect "second engine" "engine lists"
  expect "PubChem channel" "pc_runner done"
  expect "main engine" "base lists done, errors 0"
  expect "ICEBERG" "ICE meta {"
  expect "GLACIER" "GL meta {"
  expect "fragment score" "frag scores"
  expect "popularity prior" "popularity prior loaded"
  expect "gate and fusion exercised" "exercise: gate and fusion forced"
  if grep -qE "^OURS_W = 0\.[0-9]*[1-9]" "$dir/submit.py"; then expect "our class-2 list" "OURS: done"; fi
  if grep -q '^OURS_MODE = "engine"' "$dir/submit.py"; then expect "our list as an engine" "our list folded into the second engine"; fi
  if grep -q '^GL_MH = True' "$dir/submit.py"; then expect "GLACIER on [M+H]+ only" "GLACIER [M+H]+ only"; fi
  if grep -q '^NO_GEN = True' "$dir/submit.py"; then expect "generated candidates left out" "; left out: "; fi
  if grep -qE '^SET: dict = .*"USE_EXTLIB": True' "$dir/submit.py"; then  # the V30 notebook's stage
    expect "ExtLib reference spectra loaded" "ExtLib loaded: "
    expect "ExtLib stage exercised" "exercise: ExtLib {"
  fi
  if grep -qE '^SET: dict = .*"USE_FIORA": True' "$dir/submit.py"; then  # Forensics Lab V10's stage
    expect "FIORA scored molecules" "FIORA: scored "
    expect "FIORA re-ranked lists" "| FIORA {'molecules': "
    refuse "FIORA re-ranked no list" "| FIORA {'molecules': 0,"
  fi
  if grep -qE '^SET: dict = .*"PC_JOIN_N": [1-9]' "$dir/submit.py"; then  # the 0.420 notebook's PubChem join
    expect "PubChem join installed" "PubChem join: N "
    expect "join gate ran on every molecule" "PC join: N "
    expect "join exercised without its gate" "PC join exercise (no library gate): "
    refuse "the exercise joined nothing" "PC join exercise (no library gate): 0 structures"
  fi
  if grep -qE '^SET: dict = .*"PC_JOIN_OURS": [1-9]' "$dir/submit.py"; then  # our picks as a second proposer
    expect "our pipeline reported PubChem picks" "OURS: PubChem picks for the join: "
    expect "our picks added to the join" "join proposals: + our pipeline"
    refuse "our picks added nothing" "picks: 0 structures"
  fi
  if grep -qE '^SET: dict = .*"ICE_SURROGATE": "' "$dir/submit.py"; then  # ICEBERG on surrogate adducts
    expect "surrogate spectra built" "ICE_SURROGATE "
  fi
  if grep -qE '^SET: dict = .*"GEN_PARENTS": ' "$dir/submit.py"; then  # a wider class-3 generator
    n=$(grep -oE '"GEN_PARENTS": [0-9]+' "$dir/submit.py" | head -1 | grep -oE '[0-9]+$')
    expect "the engine holds the generator settings" "generator settings: parents $n,"
  fi
  if grep -qE '^SET: dict = .*"ENG_SEEDS": ' "$dir/submit.py"; then  # Titan's engine 2
    expect "engine 2 ran with the seeds of SET" "engine 2: seeds (0, 1, 2, 3)"
  fi
  if grep -qE '^SET: dict = .*"ADDUCT_RECON": True' "$dir/submit.py"; then
    expect "adduct reconciliation ran" "adduct reconciliation moved the target of "
  fi
  if grep -qE '^SET: dict = .*"SAFE_TAIL": True' "$dir/submit.py"; then  # V1.1's final pass
    expect "safe tail applied" "SAFE TAIL: "
    expect "the mass-matched list was found" "mass_list "
    refuse "safe tail failed" "SAFE TAIL FAILED"
    refuse "safe tail without the mass list" "mass_list 0"
  fi
  if grep -qE '^PROBE = "[a-z]' "$dir/submit.py"; then  # a provenance probe: its class must be in the lists
    expect "provenance probe" "PROBE $(grep -oE '^PROBE = "[a-z]+' "$dir/submit.py" | cut -d'"' -f2): structures by provenance"
    expect "provenance classes checked on the visible library hits" "PROBE check: "
    refuse "no visible library hit is a training structure" "PROBE check: 0 of"
  fi
  if grep -qE '^SET: dict = .*"PC_PROMOTE_S": [0-9]' "$dir/submit.py"; then  # the V18 notebook's promotion rule
    # (no "<", ">" or "&" in a pattern: Kaggle's log file stores them as \u003c, \u003e, \u0026)
    expect "PubChem popularity for the promotion" "PubChem promotion: S "
    expect "promotion exercised" "exercise: PubChem promotion: "
  fi
  if grep -qE '^SET: dict = .*"(LIB_PROTECT": True|PC_JOIN_N": [1-9]|PC_PROMOTE_S": [0-9]|ICE_LAM": 0)' "$dir/submit.py"; then
    # the visible molecules are library hits whose answer the 0.414 list has first: SET may not move one
    expect "visible library hits compared with the list without SET" "LIBRARY HITS: "
    refuse "no visible library hit loses its first candidate" "first candidate MOVED"
  fi
  expect "submission written" "SUBMISSION: v4b"
  expect "every stage delivered" "AUDIT: complete"
  refuse "no failed stage" "FAILED"
  refuse "no fallback" "FALLBACK"
  return $ok
}

check_v29() {  # the combined public notebooks (kaggle/v29): every stage delivered on the smoke run
  local log="$1" dir="$2" ok=0
  expect() { if grep -qF -- "$2" "$log"; then echo "  ok    $1"; else echo "  FAIL  $1 (no: $2)"; ok=1; fi; }
  refuse() { if grep -qF -- "$2" "$log"; then echo "  FAIL  $1 (found: $2)"; ok=1; else echo "  ok    $1"; fi; }
  expect "package version $VERSION" "casmi26 $VERSION"
  expect "inputs and GPU" "Inputs ready; GPU:"
  expect "second engine" "engine lists"
  expect "PubChem channel" "pc_runner done"
  expect "main engine, FPNet full1" "main pass A: errors 0"
  expect "gate and fusion exercised" "exercise: gate and fusion forced"
  if ! grep -q '^FINAL = "A"' "$dir/submit.py" && ! grep -qE "^WEIGHTS = .*['\"]C['\"]: 0\.0[,}]" "$dir/submit.py"; then
    expect "main engine, FPNet A" "main pass C: errors 0"  # list C is built only when it has a weight
    expect "GLACIER, every adduct" "GL all meta {"
  fi
  expect "ICEBERG" "ICE meta {"
  expect "GLACIER, [M+H]+" "GL mh meta {"
  if grep -qE "^WEIGHTS = .*'ours': 0\.[1-9]" "$dir/submit.py"; then expect "our class-2 list" "OURS: done"; fi
  expect "submission written" "SUBMISSION: v29"
  expect "every stage delivered" "AUDIT: complete"
  refuse "no failed stage" "FAILED"
  refuse "no fallback" "FALLBACK"
  return $ok
}

check() {  # check <log> <kernel dir>: prints each check, returns non-zero if any fails
  local log="$1" dir="$2" ok=0 ranker
  if grep -q "fusion_core" "$dir/submit.py"; then check_v4b "$log" "$dir"; return $?; fi
  if grep -q "casmi26.v29" "$dir/submit.py"; then check_v29 "$log" "$dir"; return $?; fi
  ranker=$(grep -oE '^RANKER = "[^"]*"' "$dir/submit.py" | cut -d'"' -f2 || true)
  expect() { if grep -qF -- "$2" "$log"; then echo "  ok    $1"; else echo "  FAIL  $1 (no: $2)"; ok=1; fi; }
  refuse() { if grep -qF -- "$2" "$log"; then echo "  FAIL  $1 (found: $2)"; ok=1; else echo "  ok    $1"; fi; }
  expect "package version $VERSION" "casmi26 $VERSION"
  if grep -q "^ENGINE_B = True" "$dir/submit.py"; then
    expect "fused submission" "SUBMISSION: fusion of engine B"
  else  # our list alone, by design
    expect "our list submitted" "SUBMISSION: ours"
  fi
  expect "v0.16 ranker" "lab: shuffled rows"
  refuse "no pre-v0.16 ranker" "ranker from before v0.16"
  refuse "no fallback" "FALLBACK"
  refuse "no failed pipeline" "FAILED"
  refuse "no single-list submission" "alone ("
  refuse "PubChem picks inserted" "MISSING (no insertion)"
  local fold  # (not k: bash scoping would overwrite the caller's k)
  for fold in $(grep -oE 'casmi26-train-fp-fold[0-9]+' "$dir/kernel-metadata.json" | grep -oE '[0-9]+$' || true); do
    expect "fold encoder $fold attached" "fp_model_fold$fold.npz"
  done
  refuse "fp_m1 is the single-spectrum encoder" "fp_m1 is not the single-spectrum"
  if [[ -n "$ranker" ]]; then
    expect "$ranker in the wheel" "$ranker (found)"
    expect "$ranker used" "ranker $ranker"
    refuse "no missing model" "which is missing"
  fi
  if grep -q "denovo_order=c3" "$dir/submit.py"; then
    expect "class-3 decoder attached" "class-3 decoder: /kaggle/input"
    expect "forward model loaded" "forward model fwdmodel.json"
    if [[ -f src/casmi26/c3rank.json ]]; then expect "C3 ranker loaded" "C3 ranker c3rank.json"; fi
    expect "class-3 gate loaded" "C3 gate c3gate.json"
    refuse "class-3 gate present" "MISSING c3gate.json"
    refuse "no class-3 errors" "de novo error"
  fi
  return $ok
}

submitted_already() {  # is this exact message among the submissions of today or yesterday (UTC)?
  uv run kaggle competitions submissions "$COMP" -v 2>/dev/null | uv run python -c '
import csv, sys, datetime
msg, lines = sys.argv[1], sys.stdin.read().splitlines()
start = next((i for i, l in enumerate(lines) if "description" in l), None)
rows = csv.DictReader(lines[start:]) if start is not None else []
now = datetime.datetime.now(datetime.timezone.utc)
days = tuple((now - datetime.timedelta(days=d)).strftime("%Y-%m-%d") for d in (0, 1))
sys.exit(0 if any(r.get("description") == msg and str(r.get("date", "")).startswith(days) for r in rows) else 1)
' "$1"
}
manual() { echo "uv run kaggle competitions submit $COMP -k ${IDS[$1]} -v ${VERS[$1]} -f submission.csv -m \"${MSGS[$1]}\""; }

# A submission Kaggle refuses (the daily limit: it resets at 00:00 UTC) is tried again every 10
# minutes for RETRY_MAX minutes, never twice: the list of submissions is read before each attempt.
show_failure() {  # show_failure <id>: the run failed: the end of its log says why
  local id="$1" name="${1#*/}" outdir log
  outdir="kout-${name#casmi26-}"
  rm -rf "$outdir" && mkdir -p "$outdir"
  uv run kaggle kernels output "$id" -p "$outdir" >/dev/null 2>&1 || true
  log=$(ls "$outdir"/*.log 2>/dev/null | head -1 || true)
  [[ -n "$log" ]] || { echo "  (no log to show)"; return 0; }
  uv run python -c "
import json, sys
raw = open(sys.argv[1], encoding='utf-8', errors='replace').read()
try:
    raw = ''.join(r.get('data', '') for r in json.loads(raw))
except Exception:
    pass
skip = ('SyntaxWarning', 'NbConvertApp', 're.sub(')
lines = [ln for ln in raw.splitlines() if ln.strip() and not any(x in ln for x in skip)]
print('  the log ends (' + sys.argv[1] + '):')
print('\n'.join('    ' + ln[:300] for ln in lines[-12:]))" "$log" || true
  if grep -q "is not a supported wheel on this platform" "$log"; then
    echo "  -> Kaggle ran it in an image with another Python version: run again with --image-from OWNER/KERNEL"
    echo "     (a kernel that worked before, e.g. robertomanea/casmi26-v29-abc-ours)"
  fi
}

declare -a SUBMITTED=() REFUSED=() RETRY=()
RETRY_T=0 RETRY_MAX="${RETRY_MAX:-300}"
finish() {  # finish <k>: the run is complete: download its log, check it, submit it
  local k="$1" id="${IDS[$1]}" ver="${VERS[$1]}" dir="${DIRS[$1]}" name="${IDS[$1]#*/}" outdir log
  say "$id v$ver"
  outdir="kout-${name#casmi26-}"
  rm -rf "$outdir" && mkdir -p "$outdir"
  uv run kaggle kernels output "$id" -p "$outdir" >/dev/null 2>&1 || echo "  output download failed"
  log=$(ls "$outdir"/*.log 2>/dev/null | head -1 || true)
  if [[ -z "$log" ]]; then echo "  no log downloaded: NOT submitted"; REFUSED+=("$id: no log"); return 0; fi
  if check "$log" "$dir"; then
    if (( SUBMIT )); then
      if uv run kaggle competitions submit "$COMP" -k "$id" -v "$ver" -f submission.csv -m "${MSGS[$k]}"; then
        SUBMITTED+=("$id v$ver: ${MSGS[$k]}")
      else
        echo "  the submission was refused by Kaggle (see above): trying again every 10 minutes"
        RETRY+=("$k")
      fi
    else
      echo "  checks passed (no --submit: not submitted)"
    fi
  else
    echo "  checks failed: NOT submitted (log: $log)"; REFUSED+=("$id: checks failed, $log")
  fi
}

say "waiting for the runs (checks every minute; each kernel is checked and submitted when its own run completes)"
declare -A DONE=()
for t in $(seq 1 600); do
  if (( ${#QDIRS[@]} )) && (( t % 3 == 0 )); then  # a queued notebook: try again every 3 minutes
    rc=0; push "${QDIRS[0]}" "${QMSGS[0]}" || rc=$?
    if (( rc == 0 )); then QDIRS=("${QDIRS[@]:1}") QMSGS=("${QMSGS[@]:1}")
    elif (( rc == 1 )); then UNPUSHED+=("${QDIRS[0]} \"${QMSGS[0]}\""); QDIRS=("${QDIRS[@]:1}") QMSGS=("${QMSGS[@]:1}"); fi
  fi
  if (( ${#RETRY[@]} )); then
    RETRY_T=$((RETRY_T + 1))
    if (( RETRY_T % 10 == 0 || RETRY_T >= RETRY_MAX )); then
      again=()
      for r in "${RETRY[@]}"; do
        say "submit again: ${IDS[$r]} v${VERS[$r]}"
        if submitted_already "${MSGS[$r]}"; then
          echo "  already among the submissions"; SUBMITTED+=("${IDS[$r]} v${VERS[$r]}: ${MSGS[$r]}")
        elif uv run kaggle competitions submit "$COMP" -k "${IDS[$r]}" -v "${VERS[$r]}" -f submission.csv -m "${MSGS[$r]}"; then
          SUBMITTED+=("${IDS[$r]} v${VERS[$r]}: ${MSGS[$r]}")
        elif (( RETRY_T >= RETRY_MAX )); then
          REFUSED+=("${IDS[$r]}: checks passed, Kaggle refused the submission. Later: $(manual "$r")")
        else
          again+=("$r")
        fi
      done
      RETRY=(${again[@]+"${again[@]}"})
    fi
  fi
  for k in "${!IDS[@]}"; do
    [[ -n "${DONE[$k]:-}" ]] && continue
    s=$(uv run kaggle kernels status "${IDS[$k]}" 2>&1 || true)
    if grep -qiE 'complete' <<<"$s"; then DONE[$k]=ok; finish "$k"
    elif grep -qiE 'error|cancel' <<<"$s"; then
      DONE[$k]=fail; echo "${IDS[$k]} v${VERS[$k]}: $s"; REFUSED+=("${IDS[$k]}: the run failed"); show_failure "${IDS[$k]}"
    fi
  done
  (( ${#DONE[@]} == ${#IDS[@]} && ${#QDIRS[@]} == 0 && ${#RETRY[@]} == 0 )) && break
  if [[ $t == 600 ]]; then
    echo "runs not finished after 10 h"
    for r in ${RETRY[@]+"${RETRY[@]}"}; do
      REFUSED+=("${IDS[$r]}: checks passed, Kaggle refused the submission. Later: $(manual "$r")")
    done
    for q in "${!QDIRS[@]}"; do UNPUSHED+=("${QDIRS[$q]} \"${QMSGS[$q]}\""); done
    QDIRS=() QMSGS=()
    break
  fi
  sleep "${POLL:-60}"
done

say "summary"
if (( ${#SUBMITTED[@]} )); then printf '  submitted %s\n' "${SUBMITTED[@]}"; else echo "  nothing submitted"; fi
if (( ${#REFUSED[@]} )); then printf '  NOT submitted %s\n' "${REFUSED[@]}"; fi
for k in "${!IDS[@]}"; do [[ -n "${DONE[$k]:-}" ]] || echo "  still running: ${IDS[$k]} v${VERS[$k]}"; done
if (( ${#UNPUSHED[@]} )); then
  echo "  not pushed (run again when sessions are free): bash scripts/ship.sh --submit ${UNPUSHED[*]}"
fi
