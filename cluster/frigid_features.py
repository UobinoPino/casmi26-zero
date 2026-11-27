"""Bounded, label-free spectrum/formula features for the official FRIGID MIST encoder.

The caller makes the official FRIGID ``src`` importable. ``mist_feature_batch``
returns CPU tensors for one molecule, one row per supported positive adduct.
Only the estimated neutral formula is used; no answer SMILES are required.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace


# The upstream formula vocabulary; checked against the actual package before use.
MIST_ELEMENTS = frozenset("C H As B Br Cl Co F Fe I K N Na O P S Se Si".split())


def formula_budget(formula, *, max_heavy_atoms=30, max_subformulae=200_000):
    """Validate a neutral elemental formula before allocating a subformula matrix."""
    if max_heavy_atoms < 1 or max_subformulae < 1:
        raise ValueError("Formula limits must be positive")
    out = dict(formula=str(formula), heavy_atoms=0, subformula_count=0)
    if not isinstance(formula, str) or not formula or len(formula) > 256:
        return {**out, "reason": "invalid_formula"}
    parts = re.findall(r"([A-Z][a-z]?)([0-9]*)", formula)
    if "".join(el + n for el, n in parts) != formula or not parts:
        return {**out, "reason": "invalid_formula"}
    counts = {}
    for el, n in parts:
        if el not in MIST_ELEMENTS:
            return {**out, "reason": "unsupported_element"}
        if el in counts or (n and (len(n) > 8 or int(n) < 1)):
            return {**out, "reason": "invalid_formula"}
        counts[el] = int(n) if n else 1
    out.update(heavy_atoms=sum(n for el, n in counts.items() if el != "H"),
               subformula_count=math.prod(n + 1 for n in counts.values()))
    if not out["heavy_atoms"]:
        return {**out, "reason": "no_heavy_atoms"}
    if out["heavy_atoms"] > max_heavy_atoms:
        return {**out, "reason": "heavy_atom_limit"}
    if out["subformula_count"] > max_subformulae:
        return {**out, "reason": "subformula_limit"}
    return {**out, "reason": None}


def _mist_dependencies():
    # These imports can require RDKit and torch. Rejected formulas need neither.
    import numpy as np
    from mist import utils
    from mist.data.featurizers import PeakFormula
    from mist.utils.spectra_utils import assign_subforms, process_spec_file
    return SimpleNamespace(np=np, utils=utils, PeakFormula=PeakFormula,
                           assign_subforms=assign_subforms, process_spec_file=process_spec_file)


def _instrument(name):
    s = str(name)
    if "tof" in s.lower():
        return "Bruker Q-ToF (LCMS)"
    if "orbitrap" in s.lower():
        return "Orbitrap (LCMS)"
    return s


def mist_feature_batch(g, formula, *, molecule_id=None, max_spectra=6, max_peaks=60,
                       feature_peaks=10, max_subformulae=200_000, max_heavy_atoms=30):
    """Return ``(batch_or_None, report)`` from one molecule's spectrum DataFrame.

    Filters unsupported/negative adducts, takes at most ``max_spectra`` valid source
    rows in input order, and merges by canonical adduct using upstream processing.
    Formula subset cardinality is bounded *before* upstream enumeration. At least
    one assigned fragment is required for each retained adduct; CLS-only rows are
    skipped. Tensors remain on CPU for the caller to move onto its assigned GPU.
    """
    if min(max_spectra, max_peaks, feature_peaks) < 1:
        raise ValueError("Spectrum and peak limits must be positive")
    budget = formula_budget(formula, max_heavy_atoms=max_heavy_atoms,
                            max_subformulae=max_subformulae)
    report = {**budget, "status": "skipped", "input_spectra": len(g),
              "used_spectra": 0, "groups": [], "skipped": {}}
    if budget["reason"]:
        return None, report
    if not len(g):
        report["reason"] = "no_spectra"
        return None, report
    required = {"adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"}
    if not required <= set(g.columns):
        raise ValueError(f"Missing spectrum columns: {sorted(required - set(g.columns))}")
    if "molecule_id" in g:
        ids = g.molecule_id.astype(str).unique()
        if len(ids) != 1:
            raise ValueError("mist_feature_batch requires spectra from exactly one molecule")
        if molecule_id is None:
            molecule_id = ids[0]
    molecule_id = str(molecule_id if molecule_id is not None else "query")
    dep = _mist_dependencies()
    if set(dep.utils.VALID_ELEMENTS) != MIST_ELEMENTS:
        raise RuntimeError("The loaded MIST formula vocabulary differs from this feature contract")
    np = dep.np
    grouped, skipped = {}, Counter()
    for row in g.itertuples(index=False):
        mode = str(getattr(row, "ionization_mode", "")).lower().strip()
        raw_adduct = str(row.adduct).replace(" ", "")
        if mode.startswith("neg") or mode == "-" or raw_adduct.endswith("-"):
            skipped["negative_mode"] += 1
            continue
        ion = dep.utils.ion_remap.get(raw_adduct, raw_adduct)
        if ion not in dep.utils.ION_LST or not ion.endswith("+"):
            skipped["unsupported_adduct"] += 1
            continue
        if report["used_spectra"] >= max_spectra:
            skipped["spectra_limit"] += 1
            continue
        try:
            precursor = float(row.precursor_mz)
            mz = np.asarray(row.ms2_mzs, dtype=float)
            intens = np.asarray(row.ms2_normalized_intensities, dtype=float)
        except (TypeError, ValueError):
            skipped["invalid_spectrum"] += 1
            continue
        if (not math.isfinite(precursor) or precursor <= 0 or mz.ndim != 1
                or intens.ndim != 1 or mz.shape != intens.shape):
            skipped["invalid_spectrum"] += 1
            continue
        keep = np.isfinite(mz) & np.isfinite(intens) & (mz > 0) & (intens > 0) & (mz <= precursor + 1)
        if not keep.any():
            skipped["empty_spectrum"] += 1
            continue
        spec = np.column_stack((mz[keep], intens[keep]))
        grouped.setdefault(ion, []).append((precursor, spec, _instrument(getattr(row, "instrument_type", "unknown"))))
        report["used_spectra"] += 1
    features = []
    with TemporaryDirectory(prefix="frigid-mist-") as temp:
        featurizer = dep.PeakFormula(subform_folder=temp, augment_data=False,
                                    cls_type="ms1", inten_transform="float", max_peaks=feature_peaks)
        for i, (ion, rows) in enumerate(grouped.items()):
            name = f"query_{i}"
            precursor = float(np.median([r[0] for r in rows]))
            # Refilter against the merged precursor to avoid upstream's empty max().
            tuples = [(name, r[1][r[1][:, 0] <= precursor + 1].copy()) for r in rows]
            if not any(len(s) for _, s in tuples):
                skipped["empty_group"] += 1
                continue
            processed = dep.process_spec_file({"parentmass": precursor}, tuples, max_peaks=max_peaks)
            tree = dep.assign_subforms(formula, processed, ion, mass_diff_thresh=15)
            table = tree["output_tbl"]
            if table is None or not len(table["formula"]):
                skipped["no_assigned_fragments"] += 1
                continue
            path = Path(temp, name + ".json")
            path.write_text(json.dumps(tree, default=lambda value: value.item()), encoding="utf-8")
            featurizer.spec_name_to_subform_file[name] = path
            spec_obj = SimpleNamespace(get_spec_name=lambda name=name: name,
                                       get_instrument=lambda inst=rows[0][2]: inst)
            feat = featurizer.featurize(spec_obj, train_mode=False)
            feat["name"] = molecule_id + "|" + ion
            features.append(feat)
            report["groups"].append(dict(adduct=ion, spectra=len(rows),
                                         processed_peaks=len(processed),
                                         assigned_fragments=len(table["formula"]),
                                         feature_fragments=len(feat["peak_type"]) - 1))
    report["skipped"] = dict(skipped)
    if not features:
        report["reason"] = "no_supported_spectra" if not grouped else "no_assigned_fragments"
        return None, report
    report.update(status="ok", reason=None, batch_size=len(features))
    return dep.PeakFormula.collate_fn(features), report
