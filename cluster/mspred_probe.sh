#!/usr/bin/env bash
# Facts for the ms-pred program: how V16 wraps ICEBERG / GLACIER (its datasets' notes, files, runner settings),
# what the competition's training spectra hold per library (instrument, collision energy, adduct, mode), and whether
# this cluster reaches the hosts ms-pred's weights and data come from.
#   bash cluster/submit.sh --name msprobe --gpus 1 --cpus 8 --mem 64 --hours 1 --no-stage --wait -- bash cluster/mspred_probe.sh
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
cd "$CASMI_REPO"
dg16_master > /dev/null 2>&1
B="$CASMI_MASTER/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"
for d in casmi26-iceberg casmi26-glacier; do
  echo "=================== $d"
  find "$B/$d" -maxdepth 3 -type f -printf '%10s %P\n' | grep -v "__pycache__\|/shim/" | sort -k2 | head -60
  for f in README.md MANIFEST.json LICENSE-NOTICE.txt; do [ -f "$B/$d/$f" ] && { echo "--- $f"; head -c 3500 "$B/$d/$f"; echo; }; done
  r=$(ls "$B/$d"/*_runner.py 2>/dev/null | head -1)
  [ -n "$r" ] && { echo "--- $(basename "$r"): key lines"; grep -nE "ckpt|checkpoint|\.pt\b|collision|_ce|ce_|nce|adduct|instrument|import ms_pred|from ms_pred|sys.path|binned|ppm|max_nodes|threshold|batch|def main|argparse|add_argument|version" "$r" | cut -c1-200 | head -80; }
done
echo "=================== pip ms_pred in the notebook env"
"$CASMI_NODE/kenv/bin/python" -c "import importlib.util as u; print('ms_pred', u.find_spec('ms_pred'))" 2>&1
echo "=================== competition training data"
comp=$(ls -d "$CASMI_MASTER/competition" "$CASMI_NODE/data/competition" 2>/dev/null | head -1)
echo "comp $comp"; ls -la "$comp" | head
uv run python - "$comp" <<'PY'
import sys
import pyarrow.parquet as pq, pandas as pd, numpy as np
comp = sys.argv[1]
for name in ("train.parquet", "test.parquet"):
    pf = pq.ParquetFile(f"{comp}/{name}")
    print(f"== {name}: {pf.metadata.num_rows:,} rows"); print(pf.schema_arrow)
    cols = [c for c in pf.schema_arrow.names if not c.startswith("ms2_")]
    df = pf.read(columns=cols).to_pandas()
    for c in df.columns:
        v = df[c]
        if v.dtype == object:
            try:
                vc = v.astype(str).value_counts()
            except Exception:
                continue
            if len(vc) <= 40:
                print(f"  {c}: {vc.to_dict()}")
            else:
                print(f"  {c}: {len(vc):,} distinct, e.g. {list(vc.index[:5])}")
        else:
            print(f"  {c}: {v.describe().round(3).to_dict()}")
    lib = next((c for c in ("library", "lib", "source", "dataset") if c in df.columns), None)
    if lib:
        g = df.groupby(lib)
        t = pd.DataFrame({"spectra": g.size()})
        for c in ("instrument_type", "instrument", "ionization_mode", "adduct", "fragmentation_method"):
            if c in df.columns:
                t[c] = g[c].agg(lambda s: dict(s.astype(str).value_counts().head(3)))
        if "collision_energy_ev" in df.columns:
            t["ce_known"] = g["collision_energy_ev"].agg(lambda s: float(s.notna().mean()))
        for c in ("inchikey14", "inchikey", "smiles", "molecule_id"):
            if c in df.columns:
                t[f"distinct_{c}"] = g[c].nunique(); break
        with pd.option_context("display.width", 250, "display.max_colwidth", 70):
            print(t.sort_values("spectra", ascending=False).to_string())
PY
echo "=================== network"
for u in https://www.dropbox.com https://huggingface.co https://zenodo.org https://github.com https://pypi.org; do
  printf '%s ' "$u"; curl -sS -o /dev/null -m 15 -w '%{http_code}\n' "$u" 2>&1 | tail -1
done
