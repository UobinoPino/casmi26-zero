#!/usr/bin/env bash
# What the competition's spectra hold per library (for the ms-pred export): spectra, structures, ionisation mode,
# instrument types, adducts, collision-energy coverage and units; the same for test.parquet.
#   bash cluster/submit.sh --name tstats --cpus 8 --mem 64 --hours 1 --no-stage --wait -- bash cluster/train_stats.sh
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
cd "$CASMI_REPO"
uv run python - /work/"$USER"/casmi-data/competition <<'PY'
import sys
import pyarrow.parquet as pq, pandas as pd
pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 90); pd.set_option("display.max_rows", 200)
comp = sys.argv[1]
top = lambda s, n=4: ", ".join(f"{k} {v:.0%}" for k, v in s.astype(str).value_counts(normalize=True).head(n).items())
for name in ("train.parquet", "test.parquet"):
    pf = pq.ParquetFile(f"{comp}/{name}")
    cols = [c for c in pf.schema_arrow.names if c not in ("ms2_mzs", "ms2_normalized_intensities")]
    df = pf.read(columns=cols).to_pandas()
    print(f"== {name}: {len(df):,} rows; columns {cols}")
    lib = "ingest_lib" if "ingest_lib" in df.columns else None
    key = next((c for c in ("inchikey14", "molecule_id") if c in df.columns), None)
    ce = df["collision_energy_ev"].map(lambda v: v is not None and len(v) > 0) if "collision_energy_ev" in df else None
    groups = df.groupby(lib) if lib else [("all", df)]
    rows = []
    for k, g in groups:
        r = {"lib": k, "spectra": len(g), "structures": g[key].nunique() if key else None,
             "mode": top(g["ionization_mode"], 2), "instrument": top(g["instrument_type"]), "adduct": top(g["adduct"]),
             "ce_known": float(ce[g.index].mean()) if ce is not None else None,
             "ce_units": top(g["collision_energy_orig_units"], 3) if "collision_energy_orig_units" in g else "",
             "peaks_median": float(g["num_peaks"].median()) if "num_peaks" in g else None}
        rows.append(r)
    t = pd.DataFrame(rows).sort_values("spectra", ascending=False)
    print(t.to_string(index=False)); print()
    if lib:
        pos = df[(df.ionization_mode.astype(str).str.lower().str.startswith("pos")) & df.adduct.isin(["[M+H]+", "[M+Na]+"])]
        print(f"positive [M+H]+/[M+Na]+ (what ICEBERG covers): {len(pos):,} spectra, {pos[key].nunique():,} structures; "
              f"CE known {float(ce[pos.index].mean()):.0%}")
        print("instrument types, all:", top(df["instrument_type"], 12)); print()
PY
