#!/usr/bin/env bash
# How enveda-180 (library spectra, what the fine-tunes learned) differs from enveda-np-examples (test-like: on its
# spectra the fine-tuned forward models lose, as on the board) and from test.parquet: per source, peaks per spectrum,
# collision energies, adducts, precursor peak presence and height, intensity floor, peaks above 5 % / 1 %, m/z span
# relative to the precursor; and, for structures measured in BOTH libraries at the same adduct and a close CE, how
# similar their spectra are (entropy similarity, 0.01 Da), next to the similarity of two spectra of one structure
# within enveda-180 (the same-library baseline).
#   bash cluster/submit.sh --name speccmp --cpus 8 --mem 64 --hours 1 --no-stage --wait -- bash cluster/spectra_compare.sh
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
cd "$CASMI_REPO"
uv run python - "/work/$USER/casmi-data/competition" <<'PY'
import sys
import numpy as np, pandas as pd, pyarrow.dataset as pads
comp = sys.argv[1]
cols = ["inchikey14", "ingest_lib", "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev", "collision_energy_orig",
        "ms2_mzs", "ms2_normalized_intensities", "instrument_type"]
tr = pads.dataset(f"{comp}/train.parquet").to_table(columns=cols, filter=pads.field("ingest_lib").isin(["enveda-180", "enveda-np-examples"])).to_pandas()
te = pd.read_parquet(f"{comp}/test.parquet")
te["ingest_lib"] = "TEST"
src = pd.concat([tr, te[[c for c in cols if c in te.columns]]], ignore_index=True)     # cols already holds ingest_lib
src = src[src["ionization_mode"].astype(str).str.lower().str.startswith("pos")]
def feats(r):
    mz, it = np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float)
    if len(mz) == 0:
        return pd.Series(dict(n=0))
    it = it / it.max() if it.max() > 0 else it
    p = float(r.precursor_mz)
    near = np.abs(mz - p) < 0.02
    ce = r.collision_energy_ev
    return pd.Series(dict(n=len(mz), n5=int((it >= 0.05).sum()), n1=int((it >= 0.01).sum()), floor=float(it.min()),
                          prec_present=bool(near.any()), prec_int=float(it[near].max()) if near.any() else 0.0,
                          above_prec=int((mz > p + 0.5).sum()), span=float((mz.max() - mz.min()) / p),
                          ce=float(np.mean(ce)) if ce is not None and len(ce) else np.nan,
                          ce_n=len(ce) if ce is not None else 0))
F = src.apply(feats, axis=1)
S = pd.concat([src[["ingest_lib", "adduct", "inchikey14"]], F], axis=1)
q = lambda s: f"{s.quantile(.1):.3g}/{s.median():.3g}/{s.quantile(.9):.3g}"
rows = []
for lib, g in S.groupby("ingest_lib"):
    rows.append(dict(source=lib, spectra=len(g), structures=g.inchikey14.nunique() if g.inchikey14.notna().any() else None,
                     peaks=q(g.n), peaks_5pct=q(g.n5), peaks_1pct=q(g.n1), floor=q(g.floor),
                     prec_present=f"{g.prec_present.mean():.2f}", prec_height=q(g.prec_int), above_prec=f"{(g.above_prec > 0).mean():.2f}",
                     ce=q(g.ce), ce_values_per_spectrum=q(g.ce_n), MH=f"{(g.adduct == '[M+H]+').mean():.2f}"))
with pd.option_context("display.width", 250, "display.max_colwidth", 30):
    print("positive-mode spectra, 10th/50th/90th percentiles:")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nCE values (eV), share of spectra:")
    for lib, g in S.groupby("ingest_lib"):
        print(f"  {lib}: {g.ce.round(0).value_counts(normalize=True).head(8).round(3).to_dict()}")
# same structure, both libraries, [M+H]+, CE within 5 eV
def ent_sim(m1, i1, m2, i2, tol=0.01):
    def norm(i): i = np.asarray(i, float); return i / i.sum() if i.sum() > 0 else i
    m1, i1, m2, i2 = np.asarray(m1, float), norm(i1), np.asarray(m2, float), norm(i2)
    allm = np.concatenate([m1, m2]); alli = np.concatenate([i1, -i2])
    o = np.argsort(allm); allm, alli = allm[o], alli[o]
    a, b, k = [], [], 0
    while k < len(allm):
        j = k
        while j + 1 < len(allm) and allm[j + 1] - allm[k] <= tol:
            j += 1
        seg = alli[k:j + 1]; a.append(seg[seg > 0].sum()); b.append(-seg[seg < 0].sum()); k = j + 1
    a, b = np.array(a), np.array(b)
    H = lambda x: -np.sum(x[x > 0] * np.log(x[x > 0]))
    mix = (a + b) / 2
    return 1 - (2 * H(mix) - H(a) - H(b)) / np.log(4)
mh = S[(S.adduct == "[M+H]+") & (S.n > 0)].copy()
mh["mz"] = src.loc[mh.index, "ms2_mzs"]; mh["it"] = src.loc[mh.index, "ms2_normalized_intensities"]
e180, enp = mh[mh.ingest_lib == "enveda-180"], mh[mh.ingest_lib == "enveda-np-examples"]
both = sorted(set(e180.inchikey14) & set(enp.inchikey14))
cross, within = [], []
rng = np.random.default_rng(0)
for k in both:
    A, Bn = e180[e180.inchikey14 == k], enp[enp.inchikey14 == k]
    for _, b in Bn.iterrows():
        c = A[(A.ce - b.ce).abs() <= 5]
        if len(c):
            a = c.iloc[0]; cross.append(ent_sim(a.mz, a.it, b.mz, b.it))
    if len(A) >= 2:
        for i in range(len(A)):
            for j in range(i + 1, len(A)):
                if abs(A.iloc[i].ce - A.iloc[j].ce) <= 5:
                    within.append(ent_sim(A.iloc[i].mz, A.iloc[i].it, A.iloc[j].mz, A.iloc[j].it))
print(f"\nstructures with [M+H]+ spectra in both Enveda libraries: {len(both)}")
for name, v in (("enveda-180 vs enveda-np-examples, same structure, CE within 5 eV", cross),
                ("two enveda-180 spectra of one structure, CE within 5 eV (baseline)", within)):
    v = np.array(v)
    if len(v):
        print(f"  {name}: {len(v)} pairs, entropy similarity median {np.median(v):.3f}, mean {v.mean():.3f}, share >0.7 {np.mean(v > 0.7):.2f}")
PY
