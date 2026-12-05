"""Two pieces of evidence that no ranker reads, weighed into every candidate's chance before the lists are cut.

mass   The candidate's mass against the query's, in ppm (the table's mass_ppm). No ranker reads it: most of the bench's
       molecules come from public libraries whose precursor is computed from the formula, so there the right formula has
       an error of 0 and a column would learn that as certainty. Enveda's instrument is another matter: its masses sit
       1.5 to 2 ppm above the structure's with a spread of about 1 (the bench's gold and silver molecules and the
       visible test agree), and a query's candidates are spread over 20 ppm, so a candidate's error says how likely its
       formula is. A candidate's chance is multiplied by
           ((1 - EPS) exp(-z^2 / 2) + EPS) ^ weight,     z = (ppm - mu) / sigma
       and the chances of a molecule's candidates keep their sum. EPS is the share of errors that are not the
       instrument's (a wrong adduct, a run out of calibration): a candidate far off loses at most ln(EPS). mu and sigma
       are read from the file itself, from the molecules whose best known candidate the library matches strongly
       (lib_best >= FIRM): the median and a robust spread of those candidates' errors. A file with fewer than MIN such
       molecules takes the constants below.
docs   How documented a candidate is in PubChem (casmi26.zero.docs): inside the sets K and P a candidate's score takes
       weight x pop before the softmax; the set's own chance does not change, the derivatives are not touched.
lab    What the two are worth on the bench, on the files of Phase 1 (out of fold): every role's mass error, the lists
       with the mass evidence (each role by its own numbers, gold and silver by each other's, and by the constants), the
       lists with the documentation at a few weights, and the two together. The bronze molecules' lines are not to be
       read for the mass (their precursor is computed), and the documentation is worth more on the bench than on a test
       of molecules nobody published a spectrum of (the module text of casmi26.zero.docs): gold and silver are the roles
       to read, the board has the last word.
       The lab also measures how much a candidate looks like a natural product (casmi26.zero.nplike: RDKit's
       NP-likeness, cut at -3 and +3, added inside every set at NP_WEIGHTS), which no list for Kaggle applies yet either:
       the test is natural products and no column of the rankers says what kind of molecule a candidate is. Gold is the
       role to read (the molecules Enveda measured as natural products). Silver says nothing here: the split chose its
       molecules by this very number (NP-likeness above 0), so there the evidence gains by construction.
       The lab also measures a promotion from the library, which no list for Kaggle applies yet: the candidate of a list
       that the reference spectra match best, when that match is LIB_FROM or more, takes LIB_ODDS times its chance (at
       1000 it is first unless the list was all but sure of another). The rankers read the same similarity as columns;
       the question is what a rule on top of them is worth. In the world where the answer's spectra are public the rule
       can only help; in the others the best match is by construction another structure, and the lines say what that
       costs.

  python -m casmi26.zero.evid --rank RANK --folds FOLDS --lanes BENCH --out OUT [--docs docs.parquet] [--procs N]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

MU, SIGMA = -1.8, 1.3                # candidate minus query, ppm: Enveda's instrument on the bench (gold -1.5 +- 1.4, silver -2.2 +- 1.1)
EPS = 0.02
FIRM, MIN = 0.70, 20                 # the file's own numbers: the library's similarity that makes a candidate firm, the molecules it takes
MU_RANGE, SIGMA_RANGE = (-4.0, 1.0), (0.8, 2.0)
WINDOW = 10.0                        # an error beyond this is not this instrument's (the sets are cut at 10 ppm): the fit does not read it
DOCS_PPM = 12.0                      # the documentation's rows are read this far around a query's mass
DOCS_KINDS = ("K", "P")
NP_WEIGHTS = (0.25, 0.5, 1.0)        # the lab's NP-likeness: what one unit of it is worth inside a set, in the score's units
LIB_FROM = (0.9, 0.8, 0.7, 0.6)      # the lab's promotion from the library: the similarities from which the best match is promoted
LIB_ODDS = (1000.0, 20.0)            # ... and by how much its chance grows (1000: to the first place; 20: a strong push)


def _log(message: str, start: float) -> None:
    print(f"[{time.time() - start:7.1f}s] {message}", flush=True)


# ---- the mass ------------------------------------------------------------------------------------------

def ppm_of(t: pd.DataFrame) -> np.ndarray:
    """Every candidate's mass against its query's, in ppm (NaN: one of the two is not known)."""
    if "mass_ppm" in t.columns:
        return t["mass_ppm"].to_numpy(np.float64)
    if "cand_mass" in t.columns and "q_mass" in t.columns:
        return (t["cand_mass"].to_numpy(np.float64) / t["q_mass"].to_numpy(np.float64) - 1.0) * 1e6
    if "smiles" in t.columns and "q_mass" in t.columns:           # a pack whose rankers read no pieces: the masses are computed here
        return (masses(t["smiles"]) / t["q_mass"].to_numpy(np.float64) - 1.0) * 1e6
    raise ValueError("the candidates have no mass (neither mass_ppm, nor cand_mass or smiles with q_mass)")


def masses(smiles) -> np.ndarray:
    """The monoisotopic mass of every structure's parent (NaN: a structure RDKit does not read)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors

    from casmi26.zero.keys import parent_mol

    RDLogger.DisableLog("rdApp.*")
    s = pd.Series(np.asarray(smiles, dtype=object))
    said = {}
    for x in s.unique():
        try:
            mol = Chem.MolFromSmiles(str(x))
            said[x] = float(Descriptors.ExactMolWt(parent_mol(mol))) if mol is not None else np.nan
        except Exception:  # noqa: BLE001
            said[x] = np.nan
    return s.map(said).to_numpy(np.float64)


def spread(x) -> tuple[float, float]:
    """The median and a robust standard deviation (1.4826 x the median distance from it)."""
    x = np.asarray(x, np.float64)
    mu = float(np.median(x))
    return mu, float(1.4826 * np.median(np.abs(x - mu)))


def loglike(ppm, mu, sigma, eps: float = EPS) -> np.ndarray:
    """ln((1 - eps) exp(-z^2 / 2) + eps); NaN where the error is not known."""
    z = (np.asarray(ppm, np.float64) - mu) / sigma
    with np.errstate(invalid="ignore", over="ignore"):
        return np.log((1.0 - eps) * np.exp(-0.5 * np.minimum(z * z, 1400.0)) + eps)


def evidence(group, ppm, mu, sigma, eps: float = EPS) -> np.ndarray:
    """loglike for every candidate; a candidate whose error is not known takes the mean of its group's (it is neither
    preferred nor put last), and a group where none is known takes 0: the mass says nothing of it."""
    ll = loglike(ppm, mu, sigma, eps)
    s = pd.Series(ll)
    mean = s.groupby(np.asarray(group), sort=False).transform("mean").to_numpy(np.float64)      # (NaN skipped)
    return np.where(np.isfinite(ll), ll, np.nan_to_num(mean, nan=0.0))


def fit(t: pd.DataFrame) -> dict:
    """mu and sigma of the mass error, from the file: the error of each molecule's best known candidate when the library
    matches it strongly (FIRM; a wrong match among them does not move a median). Fewer than MIN such molecules: the constants."""
    ppm = ppm_of(t)
    lib = t["lib_best"].to_numpy(np.float64) if "lib_best" in t.columns else np.full(len(t), np.nan)
    ok = (t["set"].to_numpy() == "K") & np.isfinite(lib) & np.isfinite(ppm)
    f = pd.DataFrame({"mol": t["mol"].to_numpy()[ok], "lib": lib[ok], "ppm": ppm[ok]})
    first = f.loc[f.groupby("mol", sort=False)["lib"].idxmax()] if len(f) else f
    firm = first[(first["lib"] >= FIRM) & (first["ppm"].abs() <= WINDOW)]
    out = {"mu": MU, "sigma": SIGMA, "from": "the constants", "molecules": int(len(firm)), "firm": FIRM, "min": MIN}
    if len(firm) >= MIN:
        mu, sigma = spread(firm["ppm"])
        out.update(mu=float(np.clip(mu, *MU_RANGE)), sigma=float(np.clip(sigma, *SIGMA_RANGE)), read={"mu": round(mu, 3), "sigma": round(sigma, 3)})
        out["from"] = "the file"
    return out


def weigh(prob, mol, ll, weight: float) -> np.ndarray:
    """Every candidate's chance times exp(weight x ll), a molecule's chances keeping their sum."""
    prob, mol = np.asarray(prob, np.float64), np.asarray(mol)
    new = prob * np.exp(float(weight) * np.asarray(ll, np.float64))
    old_sum = pd.Series(prob).groupby(mol, sort=False).transform("sum").to_numpy(np.float64)
    new_sum = pd.Series(new).groupby(mol, sort=False).transform("sum").to_numpy(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(new_sum > 0, new * old_sum / new_sum, prob)


def promoted(group, lib, start: float) -> np.ndarray:
    """True for a list's candidate that the library matches best, when that match is `start` or more (ties: each of them)."""
    lib = np.asarray(lib, np.float64)
    known = np.where(np.isfinite(lib), lib, -np.inf)
    top = pd.Series(known).groupby(np.asarray(group), sort=False).transform("max").to_numpy(np.float64)
    return np.isfinite(lib) & (lib >= top) & (lib >= float(start))


def mass_line(m: dict) -> str:
    if m.get("error"):
        return f"ZINFER mass: FAILED ({m['error']}): the lists are without it"
    f = m["firsts"]
    return (f"ZINFER mass: weight {m['weight']:g}, the error centred at {m['mu']:+.2f} ppm with a spread of {m['sigma']:.2f}, from {m['from']} "
            f"({m['molecules']:,} molecules whose best known candidate the library matches at {m['firm']:g} or more"
            + (f": median {m['read']['mu']:+.2f}, spread {m['read']['sigma']:.2f}" if m.get("read") else f", fewer than {m['min']}")
            + f"); {m['known']:.1%} of the candidates have a mass | another first structure for {f['other']:,} of {f['of']:,} molecules")


# ---- the documentation ---------------------------------------------------------------------------------

def parse_docs(text) -> dict:
    """'0.3' -> the weight of both sets; 'K:0.2,P:0.4' -> each set's; '' or 0 -> {} (no documentation)."""
    if isinstance(text, dict):
        got = {str(k): float(v) for k, v in text.items()}
    elif text is None or str(text).strip() == "":
        return {}
    else:
        text = str(text).strip()
        try:
            got = {k: float(text) for k in DOCS_KINDS} if ":" not in text else {
                part.split(":")[0].strip().upper(): float(part.split(":")[1]) for part in text.split(",") if part.strip()}
        except (ValueError, IndexError):
            raise ValueError(f"--docs-weight is a number (0.3) or K:0.2,P:0.4, not {text!r}") from None
    bad = [k for k in got if k not in DOCS_KINDS]
    if bad or any(not np.isfinite(v) or v < 0 for v in got.values()):
        raise ValueError(f"--docs-weight names the sets {', '.join(DOCS_KINDS)} with weights of 0 or more, not {text!r}")
    return {k: v for k, v in got.items() if v > 0}


def docs_line(d: dict) -> str:
    if d.get("error"):
        return f"ZINFER docs: FAILED ({d['error']}): the lists are without it"
    f = d["firsts"]
    return ("ZINFER docs: " + ", ".join(f"{k} weight {w:g}" for k, w in d["weights"].items()) + f"; {d['rows']:,} documented structures in the "
            "queries' mass windows; " + ", ".join(f"{v['documented']:.1%} of {k}'s {v['candidates']:,} candidates have more than one deposit or "
                                                   f"an article" for k, v in d["sets"].items())
            + f" | another first structure for {f['other']:,} of {f['of']:,} molecules")


# ---- the lab: what the two are worth on the bench --------------------------------------------------------

def line(name: str, r: dict, plain: dict | None = None) -> str:
    from casmi26.zero import rank

    text = rank.line(name, r).replace(f"ZRANK {name:24}", f"ZEVID {name:44}", 1)
    if plain is not None:
        text += " | board: " + ", ".join(f"{role} {r['board'][role] - plain['board'][role]:+.4f}" for role in ("gold", "silver"))
    return text


def lab(rank_dir, folds, lanes, out, docs=None, procs: int = 1, lib_from=LIB_FROM, np_weights=NP_WEIGHTS) -> dict:
    from casmi26.zero import gate, rank
    from casmi26.zero import docs as zdocs

    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t, report, sets, scores = gate.read(rank_dir)
    kag = report["kaggle"]
    judge = rank.Judge(folds, lanes, t, procs)
    kinds = [k for k in ("K", "P", "D") if k in sets and float(kag["priors"].get(k) or 0.0) > 0 and len(sets[k].t)]
    temp = {k: float(kag[k]["temperature"] or 1.0) for k in kinds}
    prior = {k: float(kag["priors"][k]) for k in kinds}
    base = {k: np.asarray(scores[k][kag[k]["by"]], np.float64) / temp[k] for k in kinds}
    sizes = [len(sets[k].t) for k in kinds]
    cut = np.r_[0, np.cumsum(sizes)]
    whole = pd.concat([sets[k].t[["mol", "world"]].assign(
        kind=k, role=np.repeat(sets[k].role, sets[k].sizes), y=sets[k].y > 0, ppm=ppm_of(sets[k].t),
        lib=sets[k].t["lib_best"].to_numpy(np.float64) if "lib_best" in sets[k].t.columns else np.nan) for k in kinds], ignore_index=True)
    group = whole["mol"].astype(str) + whole["world"].astype(str)                    # a list: a molecule in a world
    role = whole["role"].to_numpy(dtype=object)
    _log(f"table: {len(t):,} rows, sets " + ", ".join(f"{k} {len(sets[k].starts):,}" for k in kinds) + f", worlds {''.join(judge.worlds)}; "
         "lists by " + ", ".join(f"{k} {kag[k]['by']} / {temp[k]:g} x {prior[k]:.4f}" for k in kinds), start)

    def listed(inside: dict | None = None, across: np.ndarray | None = None) -> pd.DataFrame:
        parts = []
        for j, k in enumerate(kinds):
            s = sets[k]
            x = base[k] + (inside[k] if inside and k in inside else 0.0)
            lp = np.log(prior[k]) + np.log(np.maximum(rank.softmax(x, s.starts, s.sizes), 1e-300))
            parts.append((s, lp if across is None else lp + across[cut[j]:cut[j + 1]]))
        return rank.shortlist(parts)

    res: dict = {"rank": str(rank_dir), "kinds": kinds, "priors": prior, "temperatures": temp, "variants": {}, "mass": {}, "docs": {}, "lib": {}, "np": {}}
    print("ZEVID MRR@25 out of fold by role and world, then (>) what the list would score on the board if the worlds' shares are right; "
          "at the end of a line, what it changes on that board against the list of Phase 1", flush=True)
    rows0 = listed()
    own = rank.gated([(sets[k], scores[k][kag[k]["by"]], temp[k]) for k in kinds], prior)
    same = len(rows0) == len(own) and bool((rows0[["mol", "world", "smiles"]].to_numpy() == own[["mol", "world", "smiles"]].to_numpy()).all())
    plain = judge(rows0)
    res["same_as_phase1"] = same
    print(f"ZEVID the list without evidence is the list of Phase 1: {'yes' if same else 'NO: the lines below are not about the list that is shipped'}",
          flush=True)

    def said(name: str, r: dict) -> None:
        res["variants"][name] = {"worlds": {w: {role: v["mrr"] for role, v in d.items()} for w, d in r["worlds"].items()}, "board": r["board"]}
        print(line(name, r, None if r is plain else plain), flush=True)

    said("the list of Phase 1", plain)

    # ---- the mass: every role's error, then the lists
    known = whole[whole["y"] & np.isfinite(whole["ppm"]) & (whole["ppm"].abs() <= WINDOW)]
    per = known.groupby(["role", "mol"], sort=False)["ppm"].median().reset_index()
    numbers = {}
    for r in ("gold", "silver", "bronze"):
        v = per.loc[per["role"] == r, "ppm"].to_numpy(np.float64)
        if len(v) < MIN:
            continue
        mu, sigma = spread(v)
        used = float(np.clip(sigma, *SIGMA_RANGE))
        numbers[r] = (mu, used)
        res["mass"][r] = {"molecules": int(len(v)), "mu": round(mu, 3), "sigma": round(sigma, 3), "sigma_used": used,
                          "p05": round(float(np.percentile(v, 5)), 2), "p95": round(float(np.percentile(v, 95)), 2),
                          "beyond_3_sigma": round(float((np.abs(v - mu) > 3 * used).mean()), 4)}
        m = res["mass"][r]
        print(f"ZEVID mass {r}: the answer's mass minus the query's over {m['molecules']:,} molecules: median {m['mu']:+.2f} ppm, spread "
              f"{m['sigma']:.2f} (5th to 95th percentile {m['p05']:+.2f} to {m['p95']:+.2f}); beyond 3 spreads: {m['beyond_3_sigma']:.1%}", flush=True)

    def mass(by: dict, weight: float, eps: float) -> np.ndarray:
        mu = np.array([by.get(r, (MU, SIGMA))[0] for r in role])
        sigma = np.array([by.get(r, (MU, SIGMA))[1] for r in role])
        return weight * evidence(group, whole["ppm"].to_numpy(np.float64), mu, sigma, eps)

    crossed = {**numbers, **({"gold": numbers["silver"], "silver": numbers["gold"]} if "gold" in numbers and "silver" in numbers else {})}
    const = {**numbers, "gold": (MU, SIGMA), "silver": (MU, SIGMA)}
    best_mass = None
    if numbers:
        for name, by, weight, eps in (("mass, each role's own numbers", numbers, 1.0, EPS),
                                      ("mass, gold and silver by each other's", crossed, 1.0, EPS),
                                      ("mass, each other's, weight 0.5", crossed, 0.5, EPS),
                                      ("mass, each other's, EPS 0.1", crossed, 1.0, 0.10),
                                      (f"mass, the constants ({MU:+g}, {SIGMA:g})", const, 1.0, EPS)):
            said(name, judge(listed(across=mass(by, weight, eps))))
        best_mass = mass(const, 1.0, EPS)

    # ---- the documentation: how documented the answers and the others are, then the lists
    if docs:
        d = zdocs.read(docs, np.unique(t["q_mass"].to_numpy(np.float64)[np.isfinite(t["q_mass"].to_numpy(np.float64))]), DOCS_PPM)
        pops = {k: zdocs.of(d, sets[k].t["key14"].to_numpy(dtype=object)) for k in kinds if k in DOCS_KINDS}
        _log(f"documentation: {len(d):,} documented structures in the queries' mass windows", start)
        for k, v in pops.items():
            y, r_of = sets[k].y > 0, np.repeat(sets[k].role, sets[k].sizes)
            res["docs"][k] = {}
            for r in ("gold", "silver", "bronze"):
                a, o = v[y & (r_of == r)], v[~y & (r_of == r)]
                if not len(a) or not len(o):
                    continue
                res["docs"][k][r] = {"answers": int(len(a)), "answers_documented": round(float((a > 0).mean()), 4), "answers_median": round(float(np.median(a)), 3),
                                     "others_documented": round(float((o > 0).mean()), 4), "others_median": round(float(np.median(o)), 3)}
                g = res["docs"][k][r]
                print(f"ZEVID docs {k} {r}: of {g['answers']:,} answers {g['answers_documented']:.1%} have more than one deposit or an article "
                      f"(median pop {g['answers_median']:.2f}); of the other candidates {g['others_documented']:.1%} (median {g['others_median']:.2f})",
                      flush=True)
        for name, w in (("docs, K 0.1", {"K": 0.1}), ("docs, K 0.3", {"K": 0.3}), ("docs, P 0.1", {"P": 0.1}), ("docs, P 0.3", {"P": 0.3}),
                        ("docs, P 0.5", {"P": 0.5}), ("docs, K and P 0.1", {"K": 0.1, "P": 0.1}), ("docs, K and P 0.2", {"K": 0.2, "P": 0.2}),
                        ("docs, K and P 0.3", {"K": 0.3, "P": 0.3}), ("docs, K and P 0.5", {"K": 0.5, "P": 0.5})):
            said(name, judge(listed(inside={k: x * pops[k] for k, x in w.items() if k in pops})))
        if best_mass is not None:
            for w in (0.2, 0.3):
                said(f"mass (the constants) and docs, K and P {w:g}", judge(listed(inside={k: w * v for k, v in pops.items()}, across=best_mass)))
    else:
        pops = {}
        print("ZEVID no table of the documentation given (--docs): the mass alone", flush=True)

    # ---- how much a candidate looks like a natural product: the answers against the others, then the lists
    if np_weights:
        from casmi26.zero import nplike

        raw = {k: nplike.scores(sets[k].t["smiles"].to_numpy(dtype=object), procs) for k in kinds}
        nat = {k: nplike.evidence(raw[k], np.repeat(np.arange(len(sets[k].sizes)), sets[k].sizes)) for k in kinds}
        _log(f"NP-likeness: {sum(len(v) for v in raw.values()):,} candidates, {sum(int(np.isfinite(v).sum()) for v in raw.values()):,} scored", start)
        for k in kinds:
            y, r_of = sets[k].y > 0, np.repeat(sets[k].role, sets[k].sizes)
            res["np"][k] = {}
            for r in ("gold", "silver", "bronze"):
                a, o = raw[k][y & (r_of == r)], raw[k][~y & (r_of == r)]
                a, o = a[np.isfinite(a)], o[np.isfinite(o)]
                if not len(a) or not len(o):
                    continue
                res["np"][k][r] = {"answers": int(len(a)), "answers_median": round(float(np.median(a)), 3), "answers_above_0": round(float((a > 0).mean()), 4),
                                   "others_median": round(float(np.median(o)), 3), "others_above_0": round(float((o > 0).mean()), 4)}
                g = res["np"][k][r]
                print(f"ZEVID np {k} {r}: of {g['answers']:,} answers {g['answers_above_0']:.1%} look like a natural product (NP-likeness above 0; "
                      f"median {g['answers_median']:+.2f}); of the other candidates {g['others_above_0']:.1%} (median {g['others_median']:+.2f})", flush=True)
        print("ZEVID np: gold is the role to read in the lines below; silver was chosen by this number (NP-likeness above 0) and gains by "
              "construction", flush=True)
        for w in np_weights:
            said(f"np, every set {w:g}", judge(listed(inside={k: w * nat[k] for k in kinds})))
        mid = sorted(np_weights)[len(np_weights) // 2]
        if len(kinds) > 1:
            for k in kinds:
                said(f"np, {k} alone {mid:g}", judge(listed(inside={k: mid * nat[k]})))
        if best_mass is not None and pops:
            for w in np_weights:
                said(f"mass, docs 0.3 and np {w:g}",
                     judge(listed(inside={k: w * nat[k] + (0.3 * pops[k] if k in pops else 0.0) for k in kinds}, across=best_mass)))

    # ---- the library: how often a list's best match is the answer, then the lists with that candidate promoted
    lib = whole["lib"].to_numpy(np.float64)
    if np.isfinite(lib).any():
        world, y = whole["world"].to_numpy(dtype=object), whole["y"].to_numpy(bool)
        for at in lib_from:
            flag = promoted(group, lib, at)
            got = pd.DataFrame({"list": group.to_numpy()[flag], "world": world[flag], "role": role[flag], "y": y[flag]})
            per_list = got.groupby(["role", "world", "list"], sort=False)["y"].max().reset_index()        # (a tie: right if one of them is)
            res["lib"][f"{at:g}"] = {}
            for r in ("gold", "silver", "bronze"):
                parts = []
                for w in judge.worlds:
                    v = per_list.loc[(per_list["role"] == r) & (per_list["world"] == w), "y"].to_numpy(bool)
                    res["lib"][f"{at:g}"].setdefault(r, {})[w] = {"lists": int(len(v)), "answer": round(float(v.mean()), 4) if len(v) else None}
                    parts.append(f"{w} {len(v):,} lists" + (f", the answer in {v.mean():.1%}" if len(v) else ""))
                if any(res["lib"][f"{at:g}"][r][w]["lists"] for w in judge.worlds):
                    print(f"ZEVID lib {r}: a list's best match, when it is {at:g} or more, by world: " + " | ".join(parts), flush=True)
        for at in lib_from:
            flag = promoted(group, lib, at)
            for odds in LIB_ODDS:
                said(f"lib, the best match from {at:g}, x{odds:g}", judge(listed(across=np.log(odds) * flag)))
        if best_mass is not None and pops:
            for at in lib_from:
                said(f"mass, docs 0.3 and lib from {at:g}, x{LIB_ODDS[0]:g}",
                     judge(listed(inside={k: 0.3 * v for k, v in pops.items()}, across=best_mass + np.log(LIB_ODDS[0]) * promoted(group, lib, at))))
    else:
        print("ZEVID lib: no candidate of the table has a similarity with reference spectra (lib_best): nothing to promote", flush=True)
    res["seconds"] = round(time.time() - start, 1)
    (out / "evid.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(f"ZEVID done: {out / 'evid.json'}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rank", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--lanes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", default=None)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--lib-from", default=",".join(f"{x:g}" for x in LIB_FROM),
                    help="the lab's promotion from the library: the similarities from which a list's best match is promoted")
    ap.add_argument("--np", default=",".join(f"{x:g}" for x in NP_WEIGHTS),
                    help="the lab's NP-likeness: what one unit of it is worth inside a set (several values: each is measured; '' leaves it out)")
    a = ap.parse_args()
    lab(a.rank, a.folds, a.lanes, a.out, a.docs, a.procs, tuple(float(x) for x in a.lib_from.split(",") if x.strip()),
        tuple(float(x) for x in a.np.split(",") if x.strip()))


if __name__ == "__main__":
    main()
