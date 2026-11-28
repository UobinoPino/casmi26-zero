import os
from pathlib import Path

import numpy as np

PROTON = 1.007276466812
LOSSES = (0.0, 18.010565, 18.010565, 27.994915, 43.989829, 46.005479, 60.021129)   # the second water twice: one mass, two pieces


class JointModel:
    pe_embed_k, embed_elem_group, multi_hop_max_dist = 0, False, 3

    def __init__(self):
        self.supported_adducts = ["[M+H]+", "[M+Na]+"]
        self.supported_instruments = os.environ.get("FAKE_INSTRUMENTS", "Orbitrap,QTOF").split(",")
        self.device = "cpu"

    @classmethod
    def load_from_checkpoint(cls, path):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        return cls()

    def validate_adducts(self, adducts):
        for a in ([adducts] if isinstance(adducts, str) else adducts):
            if isinstance(a, str) and a not in self.supported_adducts:
                raise ValueError(f"untrained adduct {a}")

    def validate_instruments(self, instruments):
        for i in ([instruments] if isinstance(instruments, str) else instruments or []):
            if isinstance(i, str) and i not in self.supported_instruments:
                raise ValueError(f"untrained instrument {i}")

    def eval(self):
        return self

    def freeze(self):
        return self

    def to(self, device):
        self.device = device
        return self

    def predict_inten_frag_batch_sparse(self, batch, sparse_k):
        mass, atoms, ce = batch["mass"].numpy(), batch["atoms"].numpy(), batch["collision_engs"].numpy()
        if len(mass) > int(os.environ.get("FAKE_MAX_BATCH", "1000000")) and atoms.max() > 12:
            raise RuntimeError("CUDA out of memory (the stand-in's)")
        k = min(sparse_k, len(LOSSES) + 2)
        masses, intens = np.zeros((len(mass), k), np.float32), np.zeros((len(mass), k), np.float32)
        counts = np.zeros(len(mass), np.int64)
        for i in range(len(mass)):
            ion = mass[i] + PROTON
            mz = [ion - x for x in LOSSES if ion - x > 20.0] + [20.0 + atoms[i]]
            hot = ce[i] / 40.0                                # the precursor fades with the energy, the pieces grow
            it = [np.exp(-hot) if j == 0 else hot * (0.9 ** j) / (1 + abs(atoms[i] % 5 - j)) for j in range(len(mz))]
            if os.environ.get("FAKE_BAD"):
                mz = [m + 500.0 for m in mz]
            counts[i] = min(len(mz), k)
            masses[i, :counts[i]], intens[i, :counts[i]] = mz[:k], it[:k]
        return {"masses": masses, "intens": intens, "frags": np.zeros((len(mass), k, 1), bool), "counts": counts}
