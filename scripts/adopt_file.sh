#!/usr/bin/env bash
# Like scripts/adopt_multi.sh, but runs a LOCAL copy of a public notebook (e.g. the exact version that
# scored, downloaded from its page) instead of the source's latest version: the source is pulled only
# for its metadata (competition, GPU, Docker image), its code file is replaced by NOTEBOOK, and
# DATASETS, when given, replaces the attached datasets exactly (the version's own inputs: a dataset
# the version did not have can change which file its glob finds).
# APPEND_CELL=FILE.py adds a code cell after the notebook's last one (probes that must run after everything).
#   [DATASETS="owner/slug ..."] [ADD_DATASETS="..."] [ADD_KERNELS="owner/kernel ..."] [APPEND_CELL=f.py] bash scripts/adopt_file.sh SOURCE_OWNER/SOURCE_SLUG NEW_SLUG "MESSAGE" NOTEBOOK.ipynb ["OLD=>NEW" ...]
set -uo pipefail
SRC="$1" NEW="$2" MSG="$3" NB="$4"; shift
[ -s "$NB" ] || { echo "no notebook file $NB"; exit 1; }
COMP=enveda-CASMI26-molecule-id-mass-spectra
dir="/tmp/adopt-$NEW"; mkdir -p "$dir"
echo "==> pull $SRC"
uv run kaggle kernels pull "$SRC" -p "$dir" -m || { echo "could not pull $SRC"; exit 1; }
uv run python - "$dir" "$NEW" "${ADD_DATASETS:-}" "$NB" "${DATASETS:-}" "${@:4}" <<'PY' || exit 1
import json, os, sys, pathlib
d, new, extra, nb, exact = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(), pathlib.Path(sys.argv[4]), sys.argv[5].split()
edits = [e for e in sys.argv[6:] if e]
m = json.loads((d / "kernel-metadata.json").read_text())
src = d / m["code_file"]
json.loads(nb.read_text())                                  # a notebook, not something else
src.write_text(nb.read_text())
print("code file replaced by", nb, f"({nb.stat().st_size:,} bytes)")
if exact:
    print("datasets replaced:", len(m.get("dataset_sources", [])), "->", len(exact))
    m["dataset_sources"] = list(exact)
print("source", m["id"], "| file", m["code_file"], "| image", m.get("docker_image"), "| gpu", m.get("enable_gpu"))
print("datasets", len(m.get("dataset_sources", [])), "| kernels", m.get("kernel_sources"), "| competitions", m.get("competition_sources"))
m.pop("id_no", None)  # the source kernel's number: with it, push would try to overwrite the source (403)
m.update(id=f"robertomanea/{new}", title=new, is_private=True)
if os.environ.get("FORCE_GPU"):                         # a source saved with its accelerator off
    m["enable_gpu"] = True
    print("GPU forced on")
for ds in extra:
    if ds not in m.setdefault("dataset_sources", []):
        m["dataset_sources"].append(ds)
        print("attached dataset", ds)
for k in os.environ.get("ADD_KERNELS", "").split():      # kernel outputs (e.g. a public training notebook's model)
    if k not in m.setdefault("kernel_sources", []):
        m["kernel_sources"].append(k)
        print("attached kernel output", k)
bad = [x for x in m.get("dataset_sources", []) if not x.strip()]
if bad:                                                  # a source the API could not resolve (private or deleted)
    print(f"WARNING: {len(bad)} of the source's datasets cannot be resolved (private or deleted): dropped")
    m["dataset_sources"] = [x for x in m["dataset_sources"] if x.strip()]
for edit in edits:
    old, rep = edit.split("=>", 1)
    text = src.read_text()
    n = text.count(old)
    assert n == 1, f"the edit must occur exactly once, found {n}: {old!r}"
    src.write_text(text.replace(old, rep))
    print("edited:", repr(old), "->", repr(rep))
import os
if os.environ.get("APPEND_CELL"):          # a code cell added after the notebook's last cell
    code = pathlib.Path(os.environ["APPEND_CELL"]).read_text()
    nbj = json.loads(src.read_text())
    nbj["cells"].append({"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                         "source": code.splitlines(True)})
    src.write_text(json.dumps(nbj, indent=1))
    print("appended a final cell from", os.environ["APPEND_CELL"], f"({len(code)} chars)")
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
bad=0
while :; do
  s=$(uv run kaggle kernels status "robertomanea/$NEW" 2>&1)
  case "$s" in
    *COMPLETE*) echo "$s"; break ;;
    *ERROR*|*CANCEL*)
      # right after a push Kaggle can still report how the PREVIOUS version ended (a push refused for the GPU limit
      # leaves a cancelled version: 2026-11-26, vtnew1 v3 ran to the end after one "CANCEL_ACKNOWLEDGED"): a failure
      # counts only when four checks in a row report it
      bad=$((bad + 1)); echo "$s (check $bad of 4)"
      if [ "$bad" -ge 4 ]; then
        echo "the run failed: see https://www.kaggle.com/code/robertomanea/$NEW (run this script again if it is the input-mount error)"; exit 1
      fi ;;
    *) bad=0 ;;
  esac
  sleep 60
done
for try in 1 2 3; do  # the output download can stop part-way (large simulator folders): try again
  uv run kaggle kernels output "robertomanea/$NEW" -p "kout-$NEW" \
    --file-pattern '(^submission\.csv$|\.log$|e004_candidate_inputs\.json$|ice_out\.json|gl_out\.json)' >/dev/null 2>&1   # not the GBs of working folders
  [[ -s "kout-$NEW/submission.csv" ]] && break
done
ls "kout-$NEW" | head -40
[[ -s "kout-$NEW/submission.csv" ]] || echo "WARNING: submission.csv not downloaded (the run completed: submitting anyway; Kaggle refuses it if it is really missing)"
grep -ho 'FACTORIAL_VERIFICATION[^\\]*' kout-$NEW/*.log 2>/dev/null | cut -c1-300 | head -2
echo "==> submit robertomanea/$NEW v$ver"
until uv run kaggle competitions submit $COMP -k "robertomanea/$NEW" -v "$ver" -f submission.csv -m "$MSG"; do
  echo "refused (daily limit?): trying again in 10 minutes"; sleep 600
done
