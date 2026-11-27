"""casmi26.v29: the final pass of the public notebook "CASMI26 V1.1 - metric audit and safe tail" (its metric helpers
verbatim; the pass itself rewritten as a function).

Every list is rewritten in the metric's own identity (InChIKey14 of the tautomer-canonical structure with the
stereochemistry removed *before* canonicalisation, as the competition metric does since its version 14): the first
occurrence of every identity keeps its order, invalid SMILES and later duplicates go, and the freed or empty slots up to
25 are filled with further ranked candidates of the pipeline (extras, in the order given) and then, only if still short,
with mass-compatible structures (+-10 ppm of the neutral target, closest first). No identity of the original list can
lose rank: assert_monotone checks it for every molecule.
"""
from functools import lru_cache

import numpy as np

_TAUT = None


def canonicalize_smiles_to_ik14(smiles):
    """The metric's canonicalisation (verbatim from the notebook): stereo removed, tautomer canonical, InChIKey14."""
    global _TAUT
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    if _TAUT is None:
        RDLogger.DisableLog('rdApp.*')
        _TAUT = rdMolStandardize.TautomerEnumerator()
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        inchikey = Chem.MolToInchiKey(_TAUT.Canonicalize(mol))
        return inchikey[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


def heavy_atom_composition(smiles):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    counts = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym != 'H':
            counts[sym] = counts.get(sym, 0) + 1
    return tuple(sorted(counts.items()))


@lru_cache(maxsize=150000)
def metric_identity(smiles):
    key = canonicalize_smiles_to_ik14(smiles)
    return (key, heavy_atom_composition(smiles)) if key else None


def safe_extend(original, extra, limit=25):
    """Preserve first valid metric identities; fill only unoccupied ranks."""
    out, seen = [], set()
    for smi in list(original) + list(extra):
        smi = str(smi).strip()
        identity = metric_identity(smi)
        if identity is not None and identity not in seen:
            seen.add(identity)
            out.append(smi)
            if len(out) == limit:
                break
    return out


def first_ranks(smiles):
    ranks = {}
    for rank, smi in enumerate(smiles, 1):
        identity = metric_identity(smi)
        if identity is not None:
            ranks.setdefault(identity, rank)
    return ranks


def assert_monotone(original, revised):
    old, new = first_ranks(original), first_ranks(revised)
    assert all(identity in new and new[identity] <= rank for identity, rank in old.items())


def apply(final, extras, targets, mass=None, mass_smiles=None, ppm=10.0, limit=25):
    """final {mid: [smiles]} -> (revised {mid: [smiles]}, stats). extras {mid: [smiles]} ranked further candidates;
    targets {mid: neutral mass}; mass / mass_smiles: arrays of a mass-indexed structure list (optional)."""
    st = dict(molecules=0, changed=0, invalid=0, duplicates=0, ranked_added=0, mass_added=0, promoted=0)
    order = srt = None
    if mass is not None and len(mass):
        mass = np.asarray(mass, np.float64)
        order = np.argsort(mass, kind='stable'); srt = mass[order]
        mass_smiles = np.asarray(mass_smiles, dtype=object)
    out = {}
    for mid, lst in final.items():
        original = [s.strip() for s in lst if isinstance(s, str) and s.strip()]
        if original == ['CCO']:                     # the pipeline's placeholder for an empty list
            original = []
        if not original and not extras.get(mid):
            out[mid] = lst
            continue
        st['molecules'] += 1
        ranks = first_ranks(original)
        clean = safe_extend(original, [], limit)
        revised = safe_extend(clean, extras.get(mid, []), limit)
        st['invalid'] += sum(metric_identity(s) is None for s in original)
        st['duplicates'] += sum(metric_identity(s) is not None for s in original) - len(ranks)
        st['ranked_added'] += len(revised) - len(clean)
        t = targets.get(mid, targets.get(str(mid)))
        if len(revised) < limit and order is not None and t is not None and np.isfinite(t) and t > 0:
            n0 = len(revised)
            lo, hi = np.searchsorted(srt, [t * (1 - ppm * 1e-6), t * (1 + ppm * 1e-6)])
            ix = order[lo:hi]
            ix = ix[np.argsort(np.abs(mass[ix] - t), kind='stable')]
            cands = [s.decode() if isinstance(s, bytes) else str(s) for s in mass_smiles[ix]]
            revised = safe_extend(revised, cands, limit)
            st['mass_added'] += len(revised) - n0
        if not revised:
            out[mid] = lst
            continue
        assert len(revised) <= limit and len(first_ranks(revised)) == len(revised)
        assert_monotone(original, revised)
        new = first_ranks(revised)
        st['promoted'] += sum(new[k] < v for k, v in ranks.items())
        st['changed'] += int(revised != original)
        out[mid] = revised
    return out, st
