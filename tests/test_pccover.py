"""pccover: whether an answer is in the PubChem tier's window."""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

from casmi26 import pccover


def test_answer_in_tier_window(tmp_path):
    d = tmp_path / "master" / "datasets" / "o" / "tier"
    d.mkdir(parents=True)
    smi = sorted(["CCCCO", "CCOCC", "c1ccccc1O"], key=lambda s: ExactMolWt(Chem.MolFromSmiles(s)))
    np.save(d / "pc_mass.npy", np.array([ExactMolWt(Chem.MolFromSmiles(s)) for s in smi]))
    np.save(d / "pc_off.npy", np.cumsum([0] + [len(s) for s in smi]).astype(np.int64))
    np.save(d / "pc_smiles.npy", np.frombuffer("".join(smi).encode(), np.uint8))
    np.save(d / "pc_ik14.npy", np.array(["A" * 14] * 10))
    run = tmp_path / "run"
    run.mkdir()
    pd.DataFrame({"smiles": ["OCCCC", "CC(C)CO"], "metric_key": ["k1", "k2"], "role": ["gold", "silver"]}).to_csv(run / "truth.csv", index=False)
    head, t = pccover.cover(tmp_path / "master", [run], procs=1)
    t = t.set_index("metric_key")
    assert head["tier_structures"] == 3 and head["pubchem_keys"] == 10
    assert t.loc["k1", "in_tier"] and not t.loc["k2", "in_tier"] and t.loc["k2", "tier_window"] == 2
