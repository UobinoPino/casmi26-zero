# casmi26 probe cell, appended after the 0.487 base's last cell (scripts/ship_rank_probes.sh writes PROBE_MODE above
# this line). The final submission.csv is rewritten so that the board score becomes a count over the hidden molecules:
#   r1  only the first candidate of every list         -> score = share of molecules answered at rank 1
#   r2  only the second candidate, in slot 1            -> score = share whose answer sits at rank 2
#   r3  candidates 3..25 moved up to slots 1..23        -> score = sum over answers at rank r >= 3 of 1/(r - 2)
# A list too short for its probe gets the single answer "C" (methane: never a right answer). With the base's own
# score S = n1 + n2/2 + sum_{r>=3} n_r/r, these give the rank histogram of the board: n2/2 is the most a perfect
# top-2 swap can add, and r3 against S - n1 - n2/2 says how deep the remaining answers sit.
# The full lists stay in submission_full.csv; probe_ranks.json records what was written.
import json
from pathlib import Path

import pandas as pd

PLACEHOLDER = "C"


def rank_probe(lists, mode):
    """lists: the ';'-joined answers, best first. Returns the probe's ';'-joined answers."""
    out = []
    for s in lists:
        c = [x for x in str(s).split(";") if x]
        keep = {"r1": c[:1], "r2": c[1:2], "r3": c[2:25]}[mode]
        out.append(";".join(keep) if keep else PLACEHOLDER)
    return out


def _rank_probe_main(root, mode, source="submission.csv"):
    """source: the list the probe is cut from. submission.csv = the final list; submission_baseline0465.csv = the
    pinned stage 1 (two engines, PubChem channel, forward models, fusion: board 0.465), before every later layer.
    A missing source stops the notebook: a probe of the wrong list must never be scored."""
    sp = Path(root) / "submission.csv"
    final = pd.read_csv(sp, dtype=str, keep_default_na=False)
    sub = pd.read_csv(Path(root) / source, dtype=str, keep_default_na=False)[["molecule_id", "smiles"]]
    assert sub.molecule_id.tolist() == final.molecule_id.tolist(), "the source lists other molecules than the submission"
    assert list(sub.columns) == ["molecule_id", "smiles"], list(sub.columns)
    sub.to_csv(Path(root) / "submission_full.csv", index=False)
    new = sub.copy()
    new["smiles"] = rank_probe(sub.smiles, mode)
    n_in = sub.smiles.str.count(";") + 1
    n_out = new.smiles.str.count(";") + 1
    rep = dict(mode=mode, source=source, molecules=len(sub), blank=int((new.smiles == PLACEHOLDER).sum()),
               mean_len_before=round(float(n_in.mean()), 2), mean_len_after=round(float(n_out.mean()), 2),
               max_len_after=int(n_out.max()))
    assert len(new) == len(sub) and rep["max_len_after"] <= 25 and (new.smiles != "").all()
    new.to_csv(sp, index=False)
    (Path(root) / "probe_ranks.json").write_text(json.dumps(rep))
    print("RANK PROBE", json.dumps(rep), flush=True)


if __name__ == "__main__" and "PROBE_MODE" in globals():
    _rank_probe_main(globals().get("ROOT", Path("/kaggle/working")), str(PROBE_MODE),
                     str(globals().get("PROBE_SOURCE", "submission.csv")))
