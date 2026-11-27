"""Fuse several submissions into one (weighted reciprocal-rank fusion on the metric's key).

    casmi26-fuse --sub public.csv=0.75 --sub ours.csv=0.25 --out submission.csv

Each candidate gets sum_i w_i / (k + rank_i) over the lists that contain it (rank 1-based); lists
are matched on the metric's tautomer-canonical key, so a tautomer in one list and its partner in
another count as one structure. `protect` keeps the first N guesses of the heaviest list in place
(only the rest is re-ordered), for blends that must not disturb a strong model's head.

`--insert picks.csv` (columns molecule_id, smiles, slots; from casmi26-library --gate-picks) then
puts each molecule's picks at the 1-based positions `slots` of the fused list (the PubChem gate
applied after fusion); a pick already in the list moves there.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from casmi26.metric import MAX_GUESSES, metric_key, split_guesses
from casmi26.submission import validate


def fuse_lists(lists: list[list[str]], weights: list[float], k: float = 2.0, protect: int = 0,
               top: int = MAX_GUESSES) -> list[str]:  # fmt: skip
    """One molecule: the fused ranking of several ranked SMILES lists."""
    order = sorted(range(len(lists)), key=lambda i: -weights[i])  # heaviest list first
    score: dict[str, float] = {}
    best: dict[str, tuple[int, int]] = {}  # key -> (list position by weight, rank): tie-break
    smiles_of: dict[str, str] = {}
    for pos, i in enumerate(order):
        seen = set()
        for rank, smi in enumerate(lists[i], start=1):
            key = metric_key(smi) or smi
            if key in seen:
                continue
            seen.add(key)
            score[key] = score.get(key, 0.0) + weights[i] / (k + rank)
            best.setdefault(key, (pos, rank))
            smiles_of.setdefault(key, smi)
    head: list[str] = []
    if protect and lists:
        for smi in lists[order[0]]:
            key = metric_key(smi) or smi
            if key not in head:
                head.append(key)
            if len(head) == protect:
                break
    rest = sorted((key for key in score if key not in head),
                  key=lambda key: (-score[key], best[key][1], best[key][0]))  # fmt: skip
    return [smiles_of[key] for key in (head + rest)[:top]]


def fuse(subs: list[tuple[pd.DataFrame, float]], k: float = 2.0, protect: int = 0) -> pd.DataFrame:
    ids = list(subs[0][0]["molecule_id"])
    fields = [dict(zip(df["molecule_id"], df["smiles"])) for df, _ in subs]
    weights = [w for _, w in subs]
    rows = []
    for mid in ids:
        lists = [split_guesses(f.get(mid, "")) for f in fields]
        fused = fuse_lists(lists, weights, k, protect)
        rows.append({"molecule_id": mid, "smiles": ";".join(fused) if fused else "C"})
    return pd.DataFrame(rows, columns=["molecule_id", "smiles"])


def insert_list(guesses: list[str], picks: list[str], slots: list[int],
                top: int = MAX_GUESSES) -> list[str]:  # fmt: skip
    """`picks` (in order) at the 1-based positions `slots`; duplicates (metric key) of a pick
    elsewhere in the list are removed. A pick the list already holds at or above its slot stays
    where it is (the picks only check our own list, so engine B may already rank one higher:
    moving it down to its slot would cost that molecule)."""
    picks, slots = picks[: len(slots)], sorted(slots)[: len(picks)]
    keys = [metric_key(g) or g for g in guesses]
    moved = []
    for slot, pick in zip(slots, picks):
        k = metric_key(pick) or pick
        if k in keys[: slot - 1]:
            continue  # already better placed: leave it (and its slot to the list)
        moved.append((slot, pick, k))
    drop = {k for _, _, k in moved}
    out = [g for g, k in zip(guesses, keys) if k not in drop]
    for slot, pick, _ in moved:
        out.insert(min(slot - 1, len(out)), pick)
    return out[:top]


def insert(sub: pd.DataFrame, picks: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """(submission with each molecule's picks inserted, number of molecules changed). A molecule
    can have several rows (e.g. PubChem gate, then de novo): applied in file order."""
    from casmi26.gate import parse_slots

    by_id: dict = {}
    for row in picks.itertuples(index=False):
        by_id.setdefault(row.molecule_id, []).append(row)
    fields, changed = [], 0
    for mid, field in zip(sub["molecule_id"], sub["smiles"]):
        guesses = split_guesses(field)
        for row in by_id.get(mid, []):
            if isinstance(row.smiles, str) and row.smiles:
                guesses = insert_list(guesses, row.smiles.split(";"), parse_slots(row.slots))
        new = ";".join(guesses)
        changed += new != field
        fields.append(new)
    return sub.assign(smiles=fields), changed


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Weighted reciprocal-rank fusion of submissions")
    parser.add_argument("--sub", action="append", required=True, metavar="CSV=WEIGHT")
    parser.add_argument("--k", type=float, default=2.0, help="rank offset (larger: flatter)")
    parser.add_argument("--protect", type=int, default=0, help="keep the heaviest list's top N")
    parser.add_argument("--insert", type=Path, default=None,
                        help="picks to insert after fusion (casmi26-library --gate-picks)")  # fmt: skip
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    subs = []
    for item in args.sub:
        path, _, weight = item.rpartition("=")
        subs.append((pd.read_csv(path), float(weight)))
    out = fuse(subs, args.k, args.protect)
    if args.insert is not None:
        picks = pd.read_csv(args.insert) if args.insert.stat().st_size else pd.DataFrame()
        if len(picks):
            out, n = insert(out, picks)
            print(f"inserted picks from {args.insert} into {n} molecules")
    validate(out, list(subs[0][0]["molecule_id"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    changed = sum(a != b for a, b in zip(out["smiles"], subs[0][0]["smiles"]))
    print(
        f"fused {len(subs)} submissions: {len(out)} molecules, {changed} lists differ from the first"
    )
    return args.out


def cli() -> None:
    main()


if __name__ == "__main__":
    cli()
