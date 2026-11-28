"""The names of ms_pred.glacier.predict_smis_joint that casmi26.zero.pubsim reads, with the same signatures."""
import ast
import math
import os
import time

import torch
from rdkit import Chem
from rdkit.Chem import Descriptors
from torch.utils.data import Dataset, get_worker_info

joint_model = None
glacier_dataset = None


def _lazy_imports():
    global joint_model, glacier_dataset
    if joint_model is None:
        from ms_pred.glacier import dataset as _gd
        from ms_pred.glacier import joint_model as _jm
        joint_model, glacier_dataset = _jm, _gd


def prepare_entry(entry):
    smi, adduct, name = entry["smiles"], entry["ionization"], entry["spec"]
    instrument = entry["instrument"] if "instrument" in entry else "Orbitrap"
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() > 100 or any(a.GetSymbol() == "Se" for a in mol.GetAtoms()):
        return []
    smi = Chem.MolToSmiles(mol)
    return [(smi, f"pred_{name}", float(ce), adduct, instrument, "ikey STANDIN") for ce in ast.literal_eval(entry["collision_energies"])
            if not math.isnan(float(ce))]


def _prepare_entries_parallel(all_rows, num_workers):
    return [t for row in all_rows for t in prepare_entry(row)]


def _resolve_loader_settings(num_entries, requested_workers, dedup, requested_cache_size):
    workers = 0 if requested_workers <= 0 or num_entries <= 1 else min(requested_workers, num_entries)
    return workers, (0 if not dedup else max(64, math.ceil(requested_cache_size / max(workers, 1))))


class GraphormerFeatDataset(Dataset):
    def __init__(self, entries, tree_processor, sort_for_batching=True, feat_cache_size=8192):
        _lazy_imports()
        if sort_for_batching:
            entries = sorted(entries, key=lambda e: (len(e[0]), e[0]))
        self.entries = entries

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        smi, pred_name, ce, adduct, instrument, ikey = self.entries[idx]
        if "Br" in smi:
            raise ValueError("the stand-in's featuriser refuses bromine")
        die = os.environ.get("FAKE_DIE")                     # a worker that dies on a structure: iodine, or the text given
        if die and ("I" if die == "1" else die) in smi and get_worker_info() is not None:
            os._exit(1)
        time.sleep(float(os.environ.get("FAKE_SLOW", "0")))
        mol = Chem.MolFromSmiles(smi)
        return {"name": pred_name, "mass": torch.tensor(Descriptors.ExactMolWt(mol), dtype=torch.float64),
                "atoms": torch.tensor(mol.GetNumAtoms()), "collision_energy": ce,
                "_pred_name": pred_name, "_adduct_str": adduct, "_ikey": ikey, "_ce": ce, "_smi": smi}


def collate_predict(batch):
    return {"mass": torch.stack([b["mass"] for b in batch]), "atoms": torch.stack([b["atoms"] for b in batch]),
            "collision_engs": torch.tensor([b["_ce"] for b in batch]), "adducts": torch.zeros(len(batch), dtype=torch.long),
            "pred_names": [b["_pred_name"] for b in batch], "adduct_strs": [b["_adduct_str"] for b in batch],
            "ikeys": [b["_ikey"] for b in batch], "ces": [b["_ce"] for b in batch], "smis_canon": [b["_smi"] for b in batch]}


def _batch_to_device(batch, device):
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(device)
    return batch
