#!/usr/bin/env bash
# Run a public notebook as our own private kernel, unchanged or with literal edits (several allowed), then submit it.
#   [ADD_DATASETS="owner/slug ..."] bash scripts/adopt_multi.sh SOURCE_OWNER/SOURCE_SLUG NEW_SLUG "MESSAGE" ["OLD=>NEW" ...]
# ADD_DATASETS: extra datasets to attach (e.g. our retrained models), on top of the source's own.
# Pulls the source with its metadata (datasets, competition, GPU, Docker image), renames it to robertomanea/NEW_SLUG
# (private), applies the edits in order (each must occur exactly once), pushes, waits for the run, downloads its output to
# kout-NEW_SLUG/, and submits that version; a submission refused for the daily limit is retried every 10 minutes.
set -uo pipefail
SRC="$1" NEW="$2" MSG="$3" EDIT="${4:-}"
COMP=enveda-CASMI26-molecule-id-mass-spectra
dir="/tmp/adopt-$NEW"; mkdir -p "$dir"
echo "==> pull $SRC"
uv run kaggle kernels pull "$SRC" -p "$dir" -m || { echo "could not pull $SRC"; exit 1; }
uv run python - "$dir" "$NEW" "${ADD_DATASETS:-}" "${@:4}" <<'PY' || exit 1
import json, sys, pathlib
d, new, extra, edits = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(), [e for e in sys.argv[4:] if e]
m = json.loads((d / "kernel-metadata.json").read_text())
src = d / m["code_file"]
print("source", m["id"], "| file", m["code_file"], "| image", m.get("docker_image"), "| gpu", m.get("enable_gpu"))
print("datasets", len(m.get("dataset_sources", [])), "| kernels", m.get("kernel_sources"), "| competitions", m.get("competition_sources"))
m.pop("id_no", None)  # the source kernel's number: with it, push would try to overwrite the source (403)
m.update(id=f"robertomanea/{new}", title=new, is_private=True)
for ds in extra:
    if ds not in m.setdefault("dataset_sources", []):
        m["dataset_sources"].append(ds)
        print("attached dataset", ds)
for edit in edits:
    old, rep = edit.split("=>", 1)
    text = src.read_text()
    n = text.count(old)
    assert n == 1, f"the edit must occur exactly once, found {n}: {old!r}"
    src.write_text(text.replace(old, rep))
    print("edited:", repr(old), "->", repr(rep))
(d / "kernel-metadata.json").write_text(json.dumps(m, indent=2) + "\n")
PY
echo "==> push robertomanea/$NEW"
for try in $(seq 36); do   # Kaggle runs at most 2 GPU batch sessions per account: wait for a free one
  out=$(uv run kaggle kernels push -p "$dir" 2>&1); echo "$out"
  [[ "$out" == *"Maximum batch GPU session count"* ]] || break
  echo "two Kaggle GPU runs already active: trying again in 5 minutes"; sleep 300
done
ver=$(echo "$out" | grep -oE 'version [0-9]+' | grep -oE '[0-9]+' | head -1)
[[ -n "$ver" ]] || { echo "push failed"; exit 1; }
echo "==> waiting for robertomanea/$NEW v$ver (checks every minute)"
while :; do
  s=$(uv run kaggle kernels status "robertomanea/$NEW" 2>&1)
  case "$s" in
    *COMPLETE*) echo "$s"; break ;;
    *ERROR*|*CANCEL*) echo "$s"; echo "the run failed: see https://www.kaggle.com/code/robertomanea/$NEW (run this script again if it is the input-mount error)"; exit 1 ;;
  esac
  sleep 60
done
for try in 1 2 3; do  # the output download can stop part-way (large simulator folders): try again
  uv run kaggle kernels output "robertomanea/$NEW" -p "kout-$NEW" >/dev/null 2>&1
  [[ -s "kout-$NEW/submission.csv" ]] && break
done
ls "kout-$NEW" | head -40
[[ -s "kout-$NEW/submission.csv" ]] || echo "WARNING: submission.csv not downloaded (the run completed: submitting anyway; Kaggle refuses it if it is really missing)"
grep -ho 'FACTORIAL_VERIFICATION[^\\]*' kout-$NEW/*.log 2>/dev/null | cut -c1-300 | head -2
echo "==> submit robertomanea/$NEW v$ver"
until uv run kaggle competitions submit $COMP -k "robertomanea/$NEW" -v "$ver" -f submission.csv -m "$MSG"; do
  echo "refused (daily limit?): trying again in 10 minutes"; sleep 600
done
