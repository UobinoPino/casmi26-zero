#!/usr/bin/env bash
# Check and submit combined-notebook kernels (kaggle/submit-v29-*) that are already on Kaggle, each
# one as soon as its own run completes. ship.sh waits for all of its kernels before it submits any;
# stop it (Ctrl-C: the notebooks keep running on Kaggle) and run this instead to submit the
# finished ones now. No tests, no wheel upload, no new version of a kernel that already exists.
#
#   bash scripts/finish.sh DIR@VERSION "MESSAGE" [DIR@VERSION "MESSAGE" ...]
#
#   bash scripts/finish.sh kaggle/submit-v29-abc@1 "v29 A+B+C consensus" kaggle/submit-v29-a@1 "v29 A alone"
#
# VERSION is the kernel version ship.sh pushed ("Kernel version N successfully pushed"). A kernel
# that is not on Kaggle yet is pushed as soon as a GPU session is free (its version is read from
# the push). A message already among today's submissions is skipped, so the same command can be
# run again. The log checks are ship.sh's check_v29 (keep the two in step).
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# == 0 || $# % 2 )); then echo "give DIR@VERSION and submission message in pairs"; exit 2; fi
COMP=enveda-CASMI26-molecule-id-mass-spectra
POLL="${POLL:-60}"
VERSION=$(uv run python -c "import tomllib;print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")
say() { printf '\n==> %s\n' "$*"; }

check_v29() {  # every stage delivered on the save-version run (same as scripts/ship.sh)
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

submitted_today() {  # is this exact message among today's (UTC) submissions?
  uv run kaggle competitions submissions "$COMP" -v 2>/dev/null | uv run python -c '
import csv, sys, datetime
msg, lines = sys.argv[1], sys.stdin.read().splitlines()
start = next((i for i, l in enumerate(lines) if "description" in l), None)
rows = csv.DictReader(lines[start:]) if start is not None else []
today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
sys.exit(0 if any(r.get("description") == msg and str(r.get("date", "")).startswith(today) for r in rows) else 1)
' "$1"
}

declare -a DIRS=() VERS=() MSGS=() IDS=() STATE=()  # STATE: wait | done
while (( $# )); do
  spec="$1" msg="$2"; shift 2
  dir="${spec%@*}" ver=""; [[ "$spec" == *@* ]] && ver="${spec##*@}"
  [[ -f "$dir/submit.py" && -f "$dir/kernel-metadata.json" ]] || { echo "no kernel in $dir"; exit 2; }
  grep -q "casmi26.v29" "$dir/submit.py" || { echo "$dir is not a combined-notebook kernel: use scripts/ship.sh"; exit 2; }
  id=$(uv run python -c "import json,sys;print(json.load(open(sys.argv[1]+'/kernel-metadata.json'))['id'])" "$dir")
  DIRS+=("$dir") VERS+=("$ver") MSGS+=("$msg") IDS+=("$id") STATE+=("wait")
done

declare -a SUBMITTED=() REFUSED=()
finish() {  # finish <k>: download the log, check it, submit
  local k="$1" id="${IDS[$1]}" dir="${DIRS[$1]}" ver="${VERS[$1]}" msg="${MSGS[$1]}" outdir log
  say "$id v$ver"
  if submitted_today "$msg"; then echo "  already submitted today: \"$msg\""; SUBMITTED+=("$id (earlier): $msg"); return 0; fi
  outdir="kout-${id#*/casmi26-}"
  rm -rf "$outdir" && mkdir -p "$outdir"
  uv run kaggle kernels output "$id" -p "$outdir" >/dev/null 2>&1 || echo "  output download failed"
  log=$(ls "$outdir"/*.log 2>/dev/null | head -1 || true)
  if [[ -z "$log" ]]; then echo "  no log downloaded: NOT submitted"; REFUSED+=("$id: no log"); return 0; fi
  if check_v29 "$log" "$dir"; then
    if uv run kaggle competitions submit "$COMP" -k "$id" -v "$ver" -f submission.csv -m "$msg"; then
      SUBMITTED+=("$id v$ver: $msg")
    else
      echo "  the submission was refused by Kaggle (see above)"; REFUSED+=("$id: submit refused")
    fi
  else
    echo "  checks failed: NOT submitted (log: $log)"; REFUSED+=("$id: checks failed, $log")
  fi
}

say "watching ${#IDS[@]} kernels (checks every ${POLL}s; each is submitted when its run completes)"
for t in $(seq 1 720); do
  left=0
  for k in "${!IDS[@]}"; do
    [[ "${STATE[$k]}" == done ]] && continue
    id="${IDS[$k]}"
    s=$(uv run kaggle kernels status "$id" 2>&1 || true)
    if grep -qiE 'complete' <<<"$s"; then
      if [[ -z "${VERS[$k]}" ]]; then
        echo "$id is complete but its version is unknown: give ${DIRS[$k]}@VERSION"; REFUSED+=("$id: no version")
      else
        finish "$k"
      fi
      STATE[$k]=done
    elif grep -qiE '404|not found|denied|cannot access' <<<"$s"; then  # not on Kaggle yet: push it
      out=$(uv run kaggle kernels push -p "${DIRS[$k]}" 2>&1 || true)
      ver=$(grep -oE 'version [0-9]+' <<<"$out" | tail -1 | awk '{print $2}' || true)
      if [[ -n "$ver" ]]; then VERS[$k]="$ver"; echo "$id: pushed v$ver"
      elif grep -qiE 'session count|session limit' <<<"$out"; then (( t % 5 == 1 )) && echo "$id: waiting for a free GPU session"
      else echo "$id: push failed: $out"; REFUSED+=("$id: push failed"); STATE[$k]=done; fi
      [[ "${STATE[$k]}" == done ]] || left=$((left + 1))
    elif grep -qiE 'error|cancel' <<<"$s"; then
      echo "$id: $s"; REFUSED+=("$id: the run failed"); STATE[$k]=done
    else
      left=$((left + 1))
    fi
  done
  (( left == 0 )) && break
  sleep "$POLL"
done

say "summary"
if (( ${#SUBMITTED[@]} )); then printf '  submitted %s\n' "${SUBMITTED[@]}"; else echo "  nothing submitted"; fi
if (( ${#REFUSED[@]} )); then printf '  NOT submitted %s\n' "${REFUSED[@]}"; fi
for k in "${!IDS[@]}"; do [[ "${STATE[$k]}" == done ]] || echo "  still running: ${IDS[$k]}"; done
