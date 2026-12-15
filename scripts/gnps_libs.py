"""Which GNPS sub-libraries (ORGANISM) the 2,191 GNPS spectra of the extlib bank came from.

The bank keeps no sub-library, so every bank row of ext-gnps is matched back to the GNPS records with the same
precursor m/z (4 decimals) and polarity, read with the bank's own reader and filters (casmi26.zero.extlib).
The bank stores the library and the adduct as codes: the library's name is ext_meta.json's libs[code].
A key that matches records of one sub-library only is attributed to it; a key shared by several is listed apart.
    python gnps_libs.py ALL_GNPS_NO_PROPOGATED.mgf EXTLIB_BANK_DIR
"""
import collections
import sys

import numpy as np
import pandas as pd

from casmi26.zero import extlib as X

raw, bank = sys.argv[1], sys.argv[2]
import json

rows = pd.read_parquet(f"{bank}/ext_rows.parquet")
libs = json.load(open(f"{bank}/ext_meta.json"))["libs"]
names = rows["lib"].map(lambda c: libs[int(c)] if str(c).lstrip("-").isdigit() else str(c))
print("GNPSLIB bank rows by library:", names.value_counts().to_dict())
g = rows[names == "ext-gnps"]
want = collections.Counter(zip(np.round(g["precursor"].astype(float), 4), g["pol"].astype(int)))
orgs = collections.defaultdict(set)
with open(raw, encoding="utf-8", errors="replace") as f:
    for fields, mz, it in X.read_mgf(f):
        if not mz or X.not_public(fields):
            continue
        prec = X._first_number(X._pick(fields, "precursor"))
        if not np.isfinite(prec) or prec <= 0:
            continue
        a = X._pick(fields, "adduct") or X.name_adduct(fields)
        pol = X._polarity(X._pick(fields, "ionmode"), a, X._pick(fields, "charge"))
        got = X.norm_adduct(a, pol)
        if got is None:
            continue
        if pol == 0 and got[0]:
            pol = 1 if got[0].endswith("+") else -1
        k = (round(prec, 4), int(pol))
        if k in want:
            orgs[k].add(fields.get("organism", "?"))
sole, shared, missing = collections.Counter(), collections.Counter(), 0
for k, n in want.items():
    o = orgs.get(k)
    if not o:
        missing += n
    elif len(o) == 1:
        sole[next(iter(o))] += n
    else:
        shared[" | ".join(sorted(o))] += n
print(f"GNPSLIB {len(g):,} GNPS rows in the bank; matched to one sub-library: {sum(sole.values()):,}; "
      f"to several: {sum(shared.values()):,}; not matched: {missing:,}")
for o, n in sole.most_common():
    print(f"GNPSLIB one   {n:6,}  {o}")
for o, n in shared.most_common(40):
    print(f"GNPSLIB many  {n:6,}  {o}")
for flag in ("SUMNER", "SCIEX", "HMDB"):
    alone = sum(n for o, n in sole.items() if flag in o)
    maybe = sum(n for o, n in shared.items() if flag in o)
    print(f"GNPSLIB flagged {flag}: {alone:,} rows of that sub-library alone, at most {maybe:,} more shared with others")
