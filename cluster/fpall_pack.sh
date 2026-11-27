#!/usr/bin/env bash
# FP4: the Kaggle dataset robertomanea/casmi26-fpall for scripts/cells/fp4_voice.py (our fingerprint model as a fourth
# voice of the 0.509 notebook's PubChem channel). The two `all` models (trained on every structure), the code they need
# (Ahmed's casmi package with our fpnet.py: fpall_code.tar), the fingerprint bits they predict and a manifest.
# Every file name starts with fpall_: the notebook's stages look files up by name under /kaggle/input.
# Before the upload the notebook's own prediction script runs here on 12 test molecules with the packed files.
#   bash cluster/submit.sh --name fpallpack --host gpu01 --cpus 4 --mem 16 --hours 1 --no-stage -- bash cluster/fpall_pack.sh
#   FPALL_MODELS="name name" (under $CASMI_RESULTS/engine1-fp-k3/models, without .pt) | FPALL_UPLOAD=0: no upload
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
ds="$CASMI_MASTER/datasets/ahmedberatozer"
R="$CASMI_RESULTS/engine1-fp-k3/models"
D="/scratch_local/$USER/fpall-ds"; st="/scratch_local/$USER/fpall-code"
kenv="$CASMI_NODE/kenv"
rm -rf "$D" "$st"; mkdir -p "$D" "$st"
echo "[$(date -Is)] fpall_pack on $(hostname) -> $D"
i=0
for m in ${FPALL_MODELS:-var360-dec_mz_rare_bkt_c2_all var360-dec_mz_rare_bkt_c2_all_s1}; do
  [ -s "$R/$m.pt" ] || { echo "no $R/$m.pt" >&2; exit 1; }
  cp "$R/$m.pt" "$D/fpall_$i.pt" || exit 1
  [ -f "$R/$m.json" ] && cp "$R/$m.json" "$D/fpall_$i.json"
  echo "fpall_$i.pt = $m"; i=$((i + 1))
done
[ "$i" = 2 ] || { echo "the cell expects two models, got $i" >&2; exit 1; }
# the code, as casmi26.fpnet2.code assembles it for training: fpnet.py -> fpnet_base.py, our override as fpnet.py
src="$ds/casmi26-v3-models/code/casmi"
[ -f "$src/fpnet.py" ] || { echo "no $src/fpnet.py" >&2; exit 1; }
cp -r "$src" "$st/casmi" && chmod -R u+w "$st" || exit 1
find "$st" -name __pycache__ -type d -prune -exec rm -rf {} +
mv "$st/casmi/fpnet.py" "$st/casmi/fpnet_base.py" && cp "$CASMI_REPO/src/casmi26/assets/casmi_fpnet_override.py" "$st/casmi/fpnet.py" || exit 1
used="$CASMI_NODE/fpn2-k3/code/casmi"       # the folder the training jobs used on this node, when it is here
if [ -d "$used" ]; then
  diff -rq -x __pycache__ "$used" "$st/casmi" >/dev/null && echo "code: identical to the training jobs' folder ($used)" \
    || echo "NOTE: the code packed here differs from $used (the repo's override changed since the last training job?)"
fi
tar -cf "$D/fpall_code.tar" -C "$st" casmi || exit 1
cp "$ds/casmi26-v2-pool/fp_bits.npy" "$D/fpall_bits.npy" || exit 1
# the notebook's prediction script on 12 molecules of the visible test file, with exactly these files
[ -x "$kenv/bin/python" ] || { echo "no $kenv on $(hostname): run on a node where the fingerprint jobs ran (gpu01)" >&2; exit 1; }
CUDA_VISIBLE_DEVICES="" "$kenv/bin/python" - "$CASMI_REPO/scripts/cells/fp4_voice.py" "$st" "$D" "$CASMI_MASTER/competition/test.parquet" <<'PY' || { echo "PACK TEST FAILED: nothing uploaded" >&2; exit 1; }
import subprocess, sys, tempfile
import numpy as np, pandas as pd
cell, code, d, test = sys.argv[1:5]
g = {}
exec(open(cell, encoding="utf-8").read(), g)                     # definitions and the cell's self-test; no notebook around it
bits = np.load(d + "/fpall_bits.npy")
with tempfile.TemporaryDirectory() as t:
    te = pd.read_parquet(test)
    keep = sorted(te.molecule_id.unique())[:12]
    te[te.molecule_id.isin(keep)].to_parquet(t + "/test.parquet")
    open(t + "/fp4_run.py", "w").write(g["_FP4_RUN"])
    r = subprocess.run([sys.executable, t + "/fp4_run.py", code, t + "/test.parquet", t + "/z.npz", d + "/fpall_0.pt", d + "/fpall_1.pt"],
                       capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-2500:])
    assert r.returncode == 0, "the prediction script failed"
    z = np.load(t + "/z.npz")["Z"]
assert z.shape == (len(keep), len(bits)) and np.isfinite(z).all(), (z.shape, len(bits))
print(f"PACK TEST ok: logits {z.shape}, mean {z.mean():.2f}, share of bits predicted on {(z > 0).mean():.3f}, "
      f"correlation between the first two molecules {np.corrcoef(z[0], z[1])[0, 1]:.3f}")
PY
( cd "$D" && md5sum fpall_* > fpall_manifest.txt && cat fpall_manifest.txt )
cat > "$D/dataset-metadata.json" <<META
{"title": "casmi26-fpall", "id": "robertomanea/casmi26-fpall", "licenses": [{"name": "other"}],
 "subtitle": "Spectrum-to-fingerprint models trained on every structure, with their code"}
META
ls -la "$D"; du -sh "$D"
if [ "${FPALL_UPLOAD:-1}" = 1 ]; then
  cd "$CASMI_REPO"
  if uv run --group dev kaggle datasets files robertomanea/casmi26-fpall >/dev/null 2>&1; then
    uv run --group dev kaggle datasets version -p "$D" -m "all pair ($(date -I))" --dir-mode skip
  else
    uv run --group dev kaggle datasets create -p "$D" --dir-mode skip
  fi
  echo "uploaded: give Kaggle 10-20 minutes to process it, then on the laptop: bash scripts/ship_0509_fp4.sh"
fi
echo "[$(date -Is)] fpall_pack done"
