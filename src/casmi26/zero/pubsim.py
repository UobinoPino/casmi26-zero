"""The public simulator's own side of casmi26.zero.pub.

GLACIER is the tandem-spectrum simulator of the research code ms-pred (Coley group, MIT:
https://github.com/coleygroup/ms-pred, MIT licence); its authors publish a checkpoint trained on MassSpecGym. Here it
predicts the spectrum of every known structure, as [M+H]+ at a few collision energies. Nothing is trained, and nothing
of this project is imported: the file runs under ms-pred's own Python (cluster/zero_pub.sh builds that environment at
one fixed commit) and follows ms_pred.glacier.predict_smis_joint.run_shard, with plain arrays instead of its HDF5
files, a structure that cannot be read costing that structure only, and a job that can be launched again as it is.
With --model iceberg it is ICEBERG of the same code instead (its MassSpecGym checkpoints: the generator's with
--checkpoint, the intensities' with --inten), as ms_pred.iceberg.predict_smis calls JointModel.predict_mol, in batches
of --batch spectra; the files it writes are the same.

    python pubsim.py --structs structs.tsv --checkpoint best.ckpt --out DIR [--ce 20,40,60] [--adduct "[M+H]+"]
        [--instrument QTOF] [--shard 0/2] [--device cuda:0] [--workers 12] [--batch 64] [--hours 6] [--top 64]
        [--rows 60000] [--block 20000] [--floor 0.005] [--limit N] [--check 6] [--tag TEXT]

structs.tsv   sid, key, smiles: one line per structure (casmi26.zero.pub list); a shard takes the sids that leave its
              number when divided by the number of shards
DIR           chunk_s<shard>_<n>.npz: per predicted spectrum the structure's sid, the collision energy and its peaks
              (m/z of the ions, intensity against the strongest peak; peaks of one mass merged, the ones under
              --floor of the strongest dropped, the strongest --top kept). A structure with all its energies in the
              chunks is not predicted again. The list is predicted in blocks of --block structures, in its order.
              A worker of the featuriser that dies does not say on which structure: the ones it may have held are
              set aside (aside_s<shard>.txt), the list goes on, and at the end they are tried one at a time; the
              ones a worker dies on again are left out for good (dead_s<shard>.txt). After --deaths deaths in one
              launch the exit code is 5: launched again, it goes on.
              shard<i>.json: what was asked, written and left out, and whether the list was finished.
--check N     first the N structures at the head of the shard alone, into check_s<shard>_*.npz (no chunk: they are
              predicted again with the rest): when their spectra are not spectra (no peak, a mass above the ion's
              own, an intensity that is not a number, every energy and every structure the same spectrum) nothing
              else is predicted and the exit code is 3.
The last line printed starts with ZPUBSIM.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROTON = 1.007276466812
MERGE_DA = 0.002          # predicted peaks nearer than this are one peak (the pieces of one formula)
NEED = ("_lazy_imports", "prepare_entry", "_prepare_entries_parallel", "_resolve_loader_settings", "GraphormerFeatDataset",
        "collate_predict", "_batch_to_device")   # of ms_pred.glacier.predict_smis_joint, at the commit of cluster/zero_pub.sh


def log(message: str) -> None:
    print(f"[pubsim {time.strftime('%H:%M:%S')}] {message}", flush=True)


def read_structs(path, shard: tuple[int, int] = (0, 1), limit: int = 0) -> list[tuple[int, str]]:
    out = []
    with open(path) as f:
        head = f.readline().rstrip("\n").split("\t")
        i_sid, i_smi = head.index("sid"), head.index("smiles")
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) > max(i_sid, i_smi) and p[i_smi]:
                out.append((int(p[i_sid]), p[i_smi]))
    if limit:
        out = out[:limit]
    return [s for s in out if s[0] % shard[1] == shard[0]]


def chunks_of(out, shard: int, kind: str = "chunk") -> list[Path]:
    return sorted(Path(out).glob(f"{kind}_s{shard}_*.npz"))


def done_sids(out, shard: int, n_ce: int) -> set:
    """The structures whose every energy is in a chunk of this shard."""
    count: dict = {}
    for p in chunks_of(out, shard):
        try:
            with np.load(p) as z:
                sid, ce = z["sid"], z["ce"]
        except Exception as err:  # noqa: BLE001  (a chunk cut short by a killed job: its structures are predicted again)
            log(f"{p.name} cannot be read ({type(err).__name__}: {err}): its structures are predicted again")
            continue
        for s, c in set(zip(sid.tolist(), np.round(ce, 3).tolist())):
            count.setdefault(s, set()).add(c)
    return {s for s, c in count.items() if len(c) >= n_ce}


def tidy(mz, it, top: int, floor: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """A predicted spectrum as the store keeps it: peaks of one mass merged, the ones under `floor` of the strongest
    dropped, the strongest `top` kept, in order of mass, intensities against the strongest."""
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 0)
    mz, it = mz[ok], it[ok]
    if not len(mz):
        return np.zeros(0, np.float32), np.zeros(0, np.float16)
    order = np.argsort(mz, kind="stable")
    mz, it = mz[order], it[order]
    group = np.concatenate([[0], np.cumsum(np.diff(mz) > MERGE_DA)])
    total = np.bincount(group, weights=it)
    mass = np.bincount(group, weights=mz * it) / total
    keep = np.sort(np.argsort(-total, kind="stable")[:top])
    mass, total = mass[keep], total[keep]
    strong = total >= floor * total.max()
    mass, total = mass[strong], total[strong]
    scaled = np.maximum(total / total.max(), 1e-4)           # float16 keeps it apart from nothing
    return mass.astype(np.float32), scaled.astype(np.float16)


class Writer:
    """The rows of a shard, written a chunk at a time (whole, then renamed: a killed job leaves no half chunk)."""

    def __init__(self, out, shard: int, rows: int, kind: str = "chunk"):
        self.out, self.shard, self.rows, self.kind = Path(out), shard, rows, kind
        self.out.mkdir(parents=True, exist_ok=True)
        self.n = 1 + max([int(p.stem.rsplit("_", 1)[1]) for p in chunks_of(out, shard, kind)] or [-1])
        self.sid, self.ce, self.mz, self.it = [], [], [], []
        self.written = 0

    def add(self, sid: int, ce: float, mz: np.ndarray, it: np.ndarray) -> None:
        self.sid.append(sid); self.ce.append(ce); self.mz.append(mz); self.it.append(it)
        if len(self.sid) >= self.rows:
            self.flush()

    def flush(self) -> None:
        if not self.sid:
            return
        path = self.out / f"{self.kind}_s{self.shard}_{self.n:05d}.npz"
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, sid=np.array(self.sid, np.int64), ce=np.array(self.ce, np.float32),
                     n=np.array([len(m) for m in self.mz], np.int32),
                     mz=np.concatenate(self.mz) if self.mz else np.zeros(0, np.float32),
                     it=np.concatenate(self.it) if self.it else np.zeros(0, np.float16))
        tmp.replace(path)
        self.written += len(self.sid)
        self.n += 1
        self.sid, self.ce, self.mz, self.it = [], [], [], []


def spectra_of(out, shard: int, sids, kind: str = "chunk") -> dict:
    """{(sid, energy): (mz, it)} of the given structures, from the files of a shard (the check reads its own)."""
    want, got = set(sids), {}
    for p in chunks_of(out, shard, kind):
        with np.load(p) as z:
            sid, ce, n, mz, it = z["sid"], z["ce"], z["n"], z["mz"], z["it"]
        off = np.concatenate([[0], np.cumsum(n)])
        for j in np.flatnonzero(np.isin(sid, list(want))):
            got[(int(sid[j]), round(float(ce[j]), 3))] = (mz[off[j]:off[j + 1]], it[off[j]:off[j + 1]].astype(np.float32))
    return got


def check(spectra: dict, structs: list, ces: list, adduct: str) -> list[str]:
    """What is wrong with the spectra of the check's structures (nothing: an empty list). A structure the simulator
    does not read is not wrong by itself: most of them without a spectrum is."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    wrong, shapes, without = [], {}, []
    for sid, smiles in structs:
        mol = Chem.MolFromSmiles(smiles)
        ion = Descriptors.ExactMolWt(mol) + PROTON if mol is not None and adduct == "[M+H]+" else None
        if not any((sid, round(float(ce), 3)) in spectra for ce in ces):
            without.append(sid)
            continue
        for ce in ces:
            s = spectra.get((sid, round(float(ce), 3)))
            if s is None:
                wrong.append(f"structure {sid} at {ce:g}: no spectrum, and it has one at another energy")
                continue
            mz, it = s
            if not len(mz):
                wrong.append(f"structure {sid} at {ce:g}: no peak")
            elif not (np.isfinite(mz).all() and np.isfinite(it).all() and (it > 0).all() and it.max() <= 1.001):
                wrong.append(f"structure {sid} at {ce:g}: intensities or masses that are not numbers of a spectrum")
            elif ion is not None and (mz.max() > ion + 0.5 or mz.min() < 1.0):
                wrong.append(f"structure {sid} at {ce:g}: masses from {mz.min():.3f} to {mz.max():.3f}, the ion weighs {ion:.3f}")
            else:
                shapes[(sid, ce)] = (len(mz), round(float(mz[np.argmax(it)]), 2), round(float((mz * it).sum() / it.sum()), 1))
    if 2 * len(without) > len(structs):
        wrong.append(f"{len(without)} of {len(structs)} structures got no spectrum at all (sids {without[:6]})")
    if not wrong and len(shapes) > 1 and len(set(shapes.values())) < 2:
        wrong.append("every structure at every energy gives the same spectrum")
    return wrong


def sid_of(name) -> int:
    return int(str(name).rsplit("_", 1)[1])


def ordered(entries: list, block: int) -> list:
    """The entries as they are predicted: the list's order in blocks of `block` structures, and inside a block by size
    (molecules of one size share a batch: half the padding), a structure's energies together. A job that runs out
    of time has then predicted the head of the list whole, not the small molecules of all of it."""
    from rdkit import Chem

    atoms, place = {}, {}
    for e in entries:
        if e[0] not in atoms:
            mol = Chem.MolFromSmiles(e[0])
            atoms[e[0]] = mol.GetNumAtoms() if mol is not None else 0
        place.setdefault(e[1], len(place))
    return sorted(entries, key=lambda e: (place[e[1]] // block, atoms[e[0]], e[0], e[1], e[2]))


def predict(P, model, entries: list, device: str, workers: int, batch: int, sparse: int, writer: Writer, top: tuple, stop_at: float,
            failed: dict, torch, last_try: bool = False) -> tuple[int, list, bool, list]:
    """ms_pred.glacier.predict_smis_joint.run_shard over `entries`, into the writer. Gives (rows written, the entries
    whose batch the model refused, whether the list was finished, the sids near the place where a worker died).
    last_try: a batch the model refuses is counted as left out (else the caller tries its entries again)."""
    from torch.utils.data import DataLoader

    class Safe(P.GraphormerFeatDataset):                     # a structure the featuriser cannot read costs that structure only
        def __getitem__(self, idx):
            try:
                return super().__getitem__(idx)
            except Exception as err:  # noqa: BLE001
                return {"_failed": self.entries[idx], "_why": f"features: {type(err).__name__}"}

    def collate(items):
        good = [b for b in items if "_failed" not in b]
        out = P.collate_predict(good) if good else {}
        out["_failed"] = [(b["_failed"], b["_why"]) for b in items if "_failed" in b]
        return out

    tree = P.glacier_dataset.TreeProcessor(pe_embed_k=model.pe_embed_k, root_encode="graphormer",
                                           embed_elem_group=model.embed_elem_group, multi_hop_max_dist=model.multi_hop_max_dist)
    n_workers, cache = P._resolve_loader_settings(num_entries=len(entries), requested_workers=workers, dedup=True, requested_cache_size=8192)
    data = Safe(entries, tree_processor=tree, sort_for_batching=False, feat_cache_size=cache)   # the order is the caller's (ordered)
    by_name = {(e[1], round(float(e[2]), 3)): e for e in data.entries}
    kw = dict(num_workers=n_workers, collate_fn=collate, shuffle=False, batch_size=batch)
    if n_workers > 0:                                        # fork: the workers inherit the imported stack and never touch the GPU
        kw.update(multiprocessing_context="fork", prefetch_factor=4, persistent_workers=False, pin_memory=False)
    it = iter(DataLoader(data, **kw))                         # (the workers start before the model meets the GPU, as run_shard does)
    model.to(device)
    rows, seen, refused, near, finished, start, last = 0, 0, [], [], True, time.time(), time.time()
    try:
        with torch.inference_mode():
            for b in it:
                names, ces = list(b.get("pred_names", [])), list(b.get("ces", []))
                seen += len(names) + len(b["_failed"])
                for _entry, why in b.pop("_failed"):
                    failed[why] = failed.get(why, 0) + 1
                if names:
                    try:
                        res = model.predict_inten_frag_batch_sparse(P._batch_to_device(b, device), sparse)
                    except Exception as err:  # noqa: BLE001  (most often the GPU's memory: the caller tries small batches)
                        refused.extend(by_name[(n, round(float(c), 3))] for n, c in zip(names, ces))
                        if last_try:
                            why = f"model: {type(err).__name__}"
                            failed[why] = failed.get(why, 0) + len(names)
                        if "out of memory" in str(err).lower() and device.startswith("cuda"):
                            torch.cuda.empty_cache()
                        continue
                    masses, intens, counts = res["masses"], res["intens"], res["counts"]
                    for i, name in enumerate(names):
                        c = int(counts[i])
                        mz, inten = tidy(masses[i, :c], intens[i, :c], *top)
                        writer.add(sid_of(name), float(ces[i]), mz, inten)
                        rows += 1
                now = time.time()
                if now - last > 300:
                    last = now
                    log(f"{rows:,} of {len(entries):,} spectra, {rows / max(now - start, 1e-9):.0f} a second")
                if now > stop_at:
                    finished = False
                    break
    except Exception as err:  # noqa: BLE001  (a worker died on a structure: the ones it may have held are set aside)
        span = (5 * max(n_workers, 1) + 1) * batch           # what the workers held, and what they had done and not yet handed over
        near = sorted({sid_of(e[1]) for e in data.entries[seen:seen + span]})
        finished = False
        log(f"the featuriser's workers stopped ({type(err).__name__}: {str(err)[:200]}): {len(near):,} structures near that place are set aside")
    del it
    writer.flush()
    return rows, refused, finished, near


# what a checkpoint of ms-pred may hold besides tensors (its hyperparameters: paths, numbers of numpy), allowed one by one
# to torch.load with weights_only kept on (torch 2.6 and later): nothing in the file is run
SAFE_GLOBALS = {"pathlib.PosixPath", "pathlib.PurePosixPath", "pathlib._local.PosixPath", "pathlib._local.PurePosixPath", "argparse.Namespace", "numpy.dtype", "numpy.core.multiarray.scalar",
                "numpy._core.multiarray.scalar"}


def load_safely(load, torch, tries: int = 12):
    """load() with the globals of SAFE_GLOBALS allowed as torch.load names them; any other global stops it (said)."""
    import importlib
    import re

    for _ in range(tries):
        try:
            return load()
        except Exception as err:  # noqa: BLE001
            m = re.search(r"Unsupported global: GLOBAL ([\w.]+)", str(err))
            name = m.group(1) if m else None
            if name is None or (name not in SAFE_GLOBALS and not name.startswith("numpy.dtypes.")):
                if name:
                    log(f"the checkpoint holds the global {name}, which is not among the ones allowed (SAFE_GLOBALS): not loaded")
                raise
            mod, _, attr = name.rpartition(".")
            torch.serialization.add_safe_globals([getattr(importlib.import_module(mod), attr)])
            log(f"the checkpoint holds {name}: allowed to torch.load (weights only)")
    return load()


def predict_iceberg(model, entries: list, device: str, batch: int, writer: Writer, top: tuple, stop_at: float, failed: dict, torch,
                    adduct: str, instrument: str, last_try: bool = False, max_nodes: int = 100) -> tuple[int, list, bool, list]:
    """ICEBERG (ms_pred.iceberg.joint_model.JointModel.predict_mol, as ms_pred.iceberg.predict_smis calls it) over
    `entries` (smiles, name, energy), into the writer: the same four values as predict (no worker can die here)."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    mass: dict = {}

    def precursor(smi: str) -> float:
        if smi not in mass:
            mol = Chem.MolFromSmiles(smi)
            mass[smi] = Descriptors.ExactMolWt(mol) + PROTON if mol is not None else float("nan")
        return mass[smi]

    rows, refused, finished, start, last = 0, [], True, time.time(), time.time()
    model.to(device)
    with torch.inference_mode():
        for k in range(0, len(entries), batch):
            part = entries[k:k + batch]
            smis, names, ces = [e[0] for e in part], [e[1] for e in part], [float(e[2]) for e in part]
            try:
                res = model.predict_mol(smis, collision_eng=ces, precursor_mz=[precursor(x) for x in smis], adduct=[adduct] * len(part),
                                        threshold=0.0, device=device, max_nodes=max_nodes, instrument=[instrument] * len(part),
                                        binned_out=False, adduct_shift=False, canonical_root_smi=True)
                specs = [sp.detach().float().cpu().numpy() for sp in res["spec"]]
            except Exception as err:  # noqa: BLE001  (the GPU's memory, or one structure the model cannot take: smaller batches)
                refused.extend(part)
                if last_try:
                    why = f"model: {type(err).__name__}"
                    failed[why] = failed.get(why, 0) + len(part)
                if "out of memory" in str(err).lower() and device.startswith("cuda"):
                    torch.cuda.empty_cache()
                continue
            for name, ce, sp in zip(names, ces, specs):
                mz, inten = tidy(sp[:, 0], sp[:, 1], *top)
                writer.add(sid_of(name), ce, mz, inten)
                rows += 1
            now = time.time()
            if now - last > 300:
                last = now
                log(f"{rows:,} of {len(entries):,} spectra, {rows / max(now - start, 1e-9):.1f} a second")
            if now > stop_at:
                finished = False
                break
    writer.flush()
    return rows, refused, finished, []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--structs", required=True); ap.add_argument("--checkpoint", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ce", default="20,40,60"); ap.add_argument("--adduct", default="[M+H]+"); ap.add_argument("--instrument", default="QTOF")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--device", default="")
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--sparse", type=int, default=100); ap.add_argument("--top", type=int, default=64)
    ap.add_argument("--rows", type=int, default=60000); ap.add_argument("--hours", type=float, default=0.0)
    ap.add_argument("--block", type=int, default=20000); ap.add_argument("--floor", type=float, default=0.005)
    ap.add_argument("--deaths", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--check", type=int, default=0); ap.add_argument("--tag", default="")
    ap.add_argument("--model", default="glacier", choices=("glacier", "iceberg")); ap.add_argument("--inten", default="")
    a = ap.parse_args(argv)
    ice = a.model == "iceberg"
    if ice and not a.inten:
        print("ZPUBSIM FAILED: --model iceberg needs the intensities' checkpoint (--inten) next to the generator's (--checkpoint)")
        return 2
    start = time.time()
    shard = tuple(int(x) for x in a.shard.split("/"))
    ces = [float(x) for x in a.ce.split(",") if x.strip()]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stop_at = start + a.hours * 3600 if a.hours > 0 else float("inf")

    import torch

    device = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if ice:
        from ms_pred.iceberg import joint_model as IJ

        P = None
        model = load_safely(lambda: IJ.JointModel.from_checkpoints(a.checkpoint, a.inten), torch)
        adducts = getattr(model.gen_model_obj, "supported_adducts", None)
        instruments = getattr(model.gen_model_obj, "supported_instruments", None)
    else:
        from ms_pred.glacier import predict_smis_joint as P

        missing = [name for name in NEED if not hasattr(P, name)]
        if missing:
            print(f"ZPUBSIM FAILED: ms_pred.glacier.predict_smis_joint has no {', '.join(missing)}: this is not the commit cluster/zero_pub.sh fixes")
            return 2
        P._lazy_imports()
        model = P.joint_model.JointModel.load_from_checkpoint(a.checkpoint)
        adducts, instruments = getattr(model, "supported_adducts", None), getattr(model, "supported_instruments", None)
    log(f"checkpoint {a.checkpoint}: trained for the adducts {adducts or 'not said'}, the instruments {instruments or 'not said'}; device {device}")
    if adducts and a.adduct not in adducts:
        print(f"ZPUBSIM FAILED: the checkpoint was not trained for {a.adduct} (it knows {adducts})")
        return 2
    instrument = a.instrument
    if instruments and instrument not in instruments:
        instrument = "Orbitrap" if "Orbitrap" in instruments else instruments[0]
        log(f"the checkpoint was not trained for the instrument {a.instrument}: {instrument} instead")
    if not ice:
        model.validate_adducts({a.adduct})
        model.validate_instruments({instrument})
    model.eval()
    model.freeze()

    structs = read_structs(a.structs, shard, a.limit)
    mine = {s[0] for s in structs}
    done = done_sids(out, shard[0], len(ces))
    # a worker of the featuriser that dies does not say on which structure: the ones it may have held are set aside
    # (aside), the list goes on, and at the end they are tried one at a time; the few a worker dies on again are dead
    aside_file, dead_file = out / f"aside_s{shard[0]}.txt", out / f"dead_s{shard[0]}.txt"
    aside = {int(x) for x in aside_file.read_text().split()} if aside_file.exists() else set()
    dead = {int(x) for x in dead_file.read_text().split()} if dead_file.exists() else set()
    todo = [s for s in structs if s[0] not in done and s[0] not in aside and s[0] not in dead]
    log(f"shard {shard[0]} of {shard[1]}: {len(structs):,} structures, {len(done & mine):,} already written, {len(todo):,} to predict "
        f"at {', '.join(f'{c:g}' for c in ces)} as {a.adduct} on {instrument}"
        + (f"; {len((aside - dead - done) & mine):,} set aside to try one at a time" if (aside - dead - done) & mine else ""))
    failed: dict = {}
    writer = Writer(out, shard[0], a.rows)

    def entries_of(some: list, left: dict) -> list:
        if ice:                                               # (smiles, name, energy), as ms_pred.iceberg.predict_smis prepares them
            from rdkit import Chem

            got = []
            for sid, smiles in some:
                try:
                    mol = Chem.MolFromSmiles(smiles)
                    smi = Chem.MolToSmiles(mol) if mol is not None and "." not in Chem.MolToSmiles(mol) else None
                except Exception:  # noqa: BLE001
                    smi = None
                if smi:
                    got.extend((smi, f"pred_{sid}", ce) for ce in ces)
            left["not read by ms-pred"] = left.get("not read by ms-pred", 0) + len(some) - len({e[1] for e in got})
            return got
        rows = [{"smiles": smiles, "ionization": a.adduct, "spec": str(sid), "instrument": instrument, "collision_energies": str(ces)}
                for sid, smiles in some]
        try:
            got = P._prepare_entries_parallel(rows, a.workers)
        except Exception as err:  # noqa: BLE001  (one line the pool cannot take: line by line, that line alone is lost)
            log(f"the entries could not be prepared together ({type(err).__name__}: {str(err)[:160]}): one by one")
            got = []
            for row in rows:
                try:
                    got.extend(P.prepare_entry(row))
                except Exception:  # noqa: BLE001
                    pass
        left["not read by ms-pred"] = left.get("not read by ms-pred", 0) + len(some) - len({e[1] for e in got})
        return got

    def run(some: list, batch: int, into: Writer, left: dict, workers: int) -> tuple[int, bool, list]:
        entries = ordered(entries_of(some, left), a.block)
        if not entries:
            return 0, True, []
        small = max(1, batch // 8)
        if ice:
            rows, refused, finished, near = predict_iceberg(model, entries, device, batch, into, (a.top, a.floor), stop_at, left, torch,
                                                            a.adduct, instrument, last_try=batch <= 1)
            if refused and finished and batch > 1:            # the batches the model refused: one spectrum at a time
                log(f"{len(refused):,} spectra the model refused in batches of {batch}: again one at a time")
                more, _, finished, near = predict_iceberg(model, refused, device, 1, into, (a.top, a.floor), stop_at, left, torch,
                                                          a.adduct, instrument, last_try=True)
                rows += more
            return rows, finished, near
        rows, refused, finished, near = predict(P, model, entries, device, workers, batch, a.sparse, into, (a.top, a.floor), stop_at, left, torch,
                                                last_try=batch <= small)
        if refused and finished and not near and batch > small:   # the batches the model refused, again in small ones
            log(f"{len(refused):,} spectra the model refused in batches of {batch}: again in batches of {small}")
            more, _, finished, near = predict(P, model, refused, device, min(workers, 4), small, a.sparse, into, (a.top, a.floor), stop_at, left,
                                              torch, last_try=True)
            rows += more
        return rows, finished, near

    def note(path: Path, sids: list) -> None:
        with open(path, "a") as f:
            f.write("\n".join(str(x) for x in sids) + "\n")

    rows, finished, crashed, deaths = 0, True, False, 0
    if a.check and todo:                                      # into files of its own: what the check wrote is never a chunk
        head = todo[:a.check]
        trial = Writer(out, shard[0], a.rows, "check")
        trial.n = 0
        head_left: dict = {}
        _, _, near = run(head, min(a.batch, 8), trial, head_left, a.workers)
        if near:                                              # a worker died on one of them: the next launch checks others
            note(aside_file, near)
            print(f"ZPUBSIM shard {shard[0]} of {shard[1]}: a worker died during the check: the next launch goes on past that place", flush=True)
            return 5
        got = spectra_of(out, shard[0], [s[0] for s in head], "check")
        wrong = check(got, head, ces, a.adduct)
        if wrong:
            for w in wrong[:12]:
                print(f"ZPUBSIM check: {w}")
            print(f"ZPUBSIM FAILED: the first {len(head)} structures did not give spectra (above"
                  + (": " + ", ".join(f"{k} {v}" for k, v in head_left.items() if v) if any(head_left.values()) else "")
                  + "): nothing else was predicted")
            return 3
        sid, smiles = next(s for s in head if (s[0], round(ces[0], 3)) in got)
        mz, it = got[(sid, round(ces[0], 3))]
        top = np.argsort(-it)[:5]
        log(f"check: {len({k[0] for k in got})} of {len(head)} structures gave spectra; {smiles[:60]} at {ces[0]:g}: {len(mz)} peaks, the strongest "
            + ", ".join(f"{mz[j]:.3f} ({it[j]:.2f})" for j in top))
    while todo:                                               # the list; past every place where a worker dies
        n, finished, near = run(todo, a.batch, writer, failed, a.workers)
        rows += n
        if not near:
            break
        deaths += 1
        aside |= set(near)
        note(aside_file, near)
        have = done_sids(out, shard[0], len(ces))
        todo = [s for s in todo if s[0] not in have and s[0] not in aside]
        finished = time.time() < stop_at
        if deaths >= a.deaths or not finished:
            crashed = deaths >= a.deaths
            finished = False
            break
    again = [s for s in structs if s[0] in aside and s[0] not in dead and s[0] not in done_sids(out, shard[0], len(ces))] if finished else []
    if again:
        log(f"{len(again):,} structures set aside where a worker died: one at a time")
    while again:                                              # one worker, one entry at a time: a death leaves two or three names,
        n, finished, near = run(again, 1, writer, failed, 1)   # and each of those alone says which one it was
        rows += n
        if not near:
            break
        deaths += 1
        for sid in near:
            n, _, alone = run([s for s in again if s[0] == sid], 1, writer, failed, 1)
            rows += n
            if alone:
                dead.add(sid)
                note(dead_file, [sid])
        have = done_sids(out, shard[0], len(ces))
        again = [s for s in again if s[0] not in have and s[0] not in dead]
        finished = time.time() < stop_at
        if deaths >= 20 * a.deaths or not finished:
            crashed = deaths >= 20 * a.deaths
            finished = False
            break
    seconds = time.time() - start
    have = done_sids(out, shard[0], len(ces))
    left = len(mine - have)
    if dead & mine:
        failed["a worker of the featuriser dies on them"] = len(dead & mine)
    if (aside - dead - have) & mine:
        failed["set aside where a worker died, not tried again yet"] = len((aside - dead - have) & mine)
    info = {"shard": list(shard), "structures": len(structs), "already": len(done & mine), "spectra": rows,
            "without_spectrum": left, "left_out": failed, "finished": bool(finished), "crashed": bool(crashed), "deaths": deaths,
            "seconds": round(seconds, 1), "energies": ces, "adduct": a.adduct, "instrument": instrument, "top": a.top, "floor": a.floor,
            "tag": a.tag, "checkpoint": str(a.checkpoint), "model": a.model}
    (out / f"shard{shard[0]}.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"ZPUBSIM shard {shard[0]} of {shard[1]}: {rows:,} spectra in {seconds / 60:.1f} minutes ({rows / max(seconds, 1e-9):.0f} a second); "
          f"{left:,} of {len(structs):,} structures without all their spectra"
          + (" (" + ", ".join(f"{k} {v:,}" for k, v in failed.items() if v) + ")" if any(failed.values()) else "")
          + ("" if finished else f" | workers died {deaths} times: the next launch goes on past those places" if crashed
             else " | THE TIME WAS OVER: launch the job again, it goes on from here"), flush=True)
    return 5 if crashed else 0

if __name__ == "__main__":
    sys.exit(main())
