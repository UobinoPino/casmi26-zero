"""The new pipeline's foundations: the two keys, split Z (panel, margin, sealed part, the twin check), duplicates."""
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("rdkit")
from rdkit import Chem

from casmi26.metric import metric_key
from casmi26.synthetic import SMILES
from casmi26.zero import dups, folds, keys, sources

OCTANOL, NONANOL, GLUCOSE, NITRO = "CCCCCCCCO", "CCCCCCCCCO", "OCC1OC(O)C(O)C(O)C1O", "O=[N+]([O-])c1ccccc1"
QUERCETIN, PIPERIDINE, CAFFEINE = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "C1CCNCC1", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"


def ik(smiles):
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))[:14]


def test_keys_follow_the_metric_and_merge_twins():
    odd = ["CC(=O)[O-].[Na+]", "[2H]C([2H])([2H])C(=O)O", "C[N+](C)(C)CCO.[Cl-]", "NCC(=O)O.Cl", "[NH3+]CC(=O)[O-]",
           "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "Oc1ccccn1", "OCC1OC(O)C(O)C(O)C1O.O"]
    t = keys.key_table(SMILES + odd + ["not a smiles", None])
    assert list(t.columns) == keys.COLUMNS and len(t) == len(SMILES) + len(odd) + 2
    for s, mk, wk in zip(SMILES + odd, t.metric_key, t.wide_key):
        assert mk == metric_key(s)                              # the metric key is the metric's, whatever path computed it
        assert wk == metric_key(keys.parent_smiles(s)) == keys.wide_key(s)
    assert pd.isna(t.metric_key.iloc[-2]) and pd.isna(t.wide_key.iloc[-1]) and t["mass"].isna().sum() == 2
    w = dict(zip(SMILES + odd, t.wide_key))
    assert w["CC(=O)[O-].[Na+]"] == w["[2H]C([2H])([2H])C(=O)O"] == metric_key("CC(=O)O")     # salt, label -> the acid
    assert metric_key("CC(=O)[O-].[Na+]") != metric_key("CC(=O)O")                              # the metric tells them apart
    assert w["NCC(=O)O.Cl"] == w["[NH3+]CC(=O)[O-]"] == metric_key("NCC(=O)O")
    assert w["OCC1OC(O)C(O)C(O)C1O.O"] == w["OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"]         # hydrate, stereo
    plain = t.iloc[: len(SMILES)]
    assert (plain.metric_key == plain.wide_key).all()                                           # nothing to strip: equal
    c = dict(zip(SMILES + odd, t.canon))
    assert c["CC(=O)c1ccccc1"] == c["C=C(O)c1ccccc1"]                                           # one drawing per molecule
    assert t.mass.iloc[len(SMILES)] == pytest.approx(60.0211, abs=1e-3) and t.formula.iloc[len(SMILES)] == "C2H4O2"
    assert keys.key_table(SMILES * 40, procs=2, chunk=100).metric_key.tolist() == t.metric_key.iloc[: len(SMILES)].tolist() * 40


def _train(tmp_path, rows):
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame([dict(inchikey14=k, normalized_smiles=s, smiles=s, ingest_lib=lib) for k, s, lib in rows]).to_parquet(data / "train.parquet")
    return data


def test_split_z_roles_margin_and_check(tmp_path):
    salt = "CCCCCCCC[O-].[Na+]"                                  # the gold molecule's salt, filed under another key
    rows = [(ik(OCTANOL), OCTANOL, "enveda-np-examples"), (ik(OCTANOL), OCTANOL, "gnps"), (ik(OCTANOL), OCTANOL, "gnps"),
            (ik(salt), salt, "mona"),
            (ik(NONANOL), NONANOL, "mona"),                      # a relative of the gold molecule
            (ik(GLUCOSE), GLUCOSE, "enveda-180"),                # only Enveda, natural-product like
            (ik(NITRO), NITRO, "enveda-180"),                    # only Enveda, not natural-product like
            (ik(QUERCETIN), QUERCETIN, "gnps"), (ik(QUERCETIN), QUERCETIN, "mona"), (ik(QUERCETIN), QUERCETIN, "mona"),
            (ik(CAFFEINE), CAFFEINE, "gnps"), (ik(CAFFEINE), CAFFEINE, "enveda-180"),   # COCONUT lists it, Enveda measured it
            (ik(PIPERIDINE), PIPERIDINE, "gnps"),
            ("UNREADABLEXXXX", "not a smiles", "gnps")]
    data = _train(tmp_path, rows)
    pd.DataFrame({"standard_inchi_key": [ik(s) + "-UHFFFAOYSA-N" for s in (QUERCETIN, CAFFEINE, OCTANOL)]}).to_csv(tmp_path / "coconut.csv", index=False)
    prev = tmp_path / "prev"
    prev.mkdir()
    pd.DataFrame([dict(inchikey14=ik(OCTANOL), metric_key=ik(OCTANOL), role="gold", fold=-1)]).to_csv(prev / "splitk_eval.csv", index=False)
    out = tmp_path / "out"
    man = folds.build(data, out, tmp_path / "coconut.csv", prev=prev, bronze=10, margin=0.5, sealed_gold=0, sealed_silver=0.0, sealed_bronze=0.0)
    m = pd.read_parquet(out / "molecules.parquet").set_index("inchikey14")
    p = pd.read_csv(out / "panel.csv").set_index("mol")
    assert m.loc[ik(OCTANOL), "role"] == "gold" and m.loc[ik(salt), "role"] == "gold"          # the salt follows its molecule
    assert m.loc[ik(salt), "mol"] == m.loc[ik(OCTANOL), "mol"] and not m.loc[ik(salt), "trainable"]
    assert m.loc[ik(NONANOL), "role"] == "margin" and not m.loc[ik(NONANOL), "trainable"]
    assert m.loc[ik(GLUCOSE), "role"] == "silver" and m.loc[ik(NITRO), "role"] == "train"
    assert m.loc[ik(QUERCETIN), "role"] == "bronze" and m.loc[ik(CAFFEINE), "role"] == "train"  # Enveda measured caffeine: not bronze
    assert m.loc[ik(PIPERIDINE), "trainable"] and m.loc["UNREADABLEXXXX", "trainable"]
    assert m.loc[ik(PIPERIDINE), "fold"] == folds.NOT_PANEL
    gold_mol = m.loc[ik(OCTANOL), "mol"]
    assert p.loc[gold_mol, "fold"] == -1                                                        # sealed before: stays sealed
    assert p.loc[gold_mol, "query_lib"] == "enveda-np-examples" and p.loc[gold_mol, "n_query"] == 1 and p.loc[gold_mol, "structures"] == 2
    assert p.loc[m.loc[ik(GLUCOSE), "mol"], "query_lib"] == "enveda-180" and p.loc[m.loc[ik(QUERCETIN), "mol"], "query_lib"] == "mona"
    assert set(p.fold) <= {-1, 0, 1, 2, 3, 4} and man["molecules_by_role"]["gold"] == 1 and man["previous_split"]["in_the_panel"] == 1
    assert (out / "margin_keys.txt").read_text().split() == [ik(NONANOL)]
    s = folds.Split(out)
    assert s.trainable_keys("fold") == {ik(NITRO), ik(CAFFEINE), ik(PIPERIDINE), "UNREADABLEXXXX"}
    assert len(s.trainable_keys("all")) == 9 and len(s.panel_molecules()) == 2 and len(s.panel_molecules(sealed=True)) == 1
    res = folds.check(out, sample=50)
    assert res["ok"] and json.loads((out / "manifest.json").read_text())["check"]["ok"]
    assert res["structures_sampled_for_the_metric"] == 8 and res["metric_keys_differing_from_the_metric"] == 0
    text = "\n".join(folds.summary(out))
    assert "panel: gold 1, silver 1, bronze 1 | margin 1" in text and "check: OK" in text and "split K3: 1 of its 1 queries" in text

    bad = pd.read_parquet(out / "molecules.parquet")                                            # a twin and a relative let through
    bad.loc[bad.inchikey14.isin([ik(salt), ik(NONANOL)]), ["role", "trainable", "fold"]] = ["train", True, folds.NOT_PANEL]
    bad.to_parquet(out / "molecules.parquet", index=False)
    res = folds.check(out, sample=50)
    assert not res["ok"] and res["molecules_with_two_roles"] == 1 and res["train_structures_sharing_a_wide_key_with_the_panel"] == 1
    assert res["train_molecules_at_or_above_the_margin_to_a_sampled_panel_molecule"] >= 1


def test_sealed_share_and_groups(tmp_path):
    alcohols = ["C" * n + "O" for n in range(6, 16)]             # linked in a chain at a low margin: one group
    others = [QUERCETIN, CAFFEINE, GLUCOSE, PIPERIDINE, "NC(Cc1c[nH]c2ccccc12)C(=O)O", "COc1cc(C=O)ccc1O"]
    rows = [(ik(s), s, "enveda-np-examples") for s in alcohols + others]
    data = _train(tmp_path, rows)
    (tmp_path / "coconut.txt").write_text("")
    folds.build(data, tmp_path / "out", tmp_path / "coconut.txt", bronze=0, margin=0.6, sealed_gold=3)
    p = pd.read_csv(tmp_path / "out/panel.csv")
    assert (p.role == "gold").all() and p.groupby("group").fold.nunique().max() == 1            # a group never straddles folds
    assert p.groupby("group").size().max() >= 5                                                 # the alcohols hang together
    assert (p.fold == -1).sum() >= 3                                                            # at least the asked number, whole groups
    again = folds.build(data, tmp_path / "out2", tmp_path / "coconut.txt", bronze=0, margin=0.6, sealed_gold=3)
    assert pd.read_csv(tmp_path / "out2/panel.csv").equals(p) and again["groups"] == p.group.nunique()   # deterministic


def test_duplicates(tmp_path):
    a = ([100.0, 150.0, 200.0, 250.0, 300.0], [0.1, 1.0, 0.5, 0.2, 0.3])
    a_scaled = (a[0][::-1], [v * 100 for v in a[1]][::-1])       # the same spectrum on another scale and peak order
    b = ([101.0, 151.0, 201.0, 251.0, 301.0], [1.0, 0.2, 0.2, 0.2, 0.2])
    c = ([50.0, 60.0], [1.0, 1.0])
    rows = [(OCTANOL, "gnps", a), (OCTANOL, "gnps", a), (OCTANOL, "mona", a_scaled), (OCTANOL, "enveda-np-examples", b),
            (NONANOL, "mona", a), (NONANOL, "mona", b), (PIPERIDINE, "gnps", c), (PIPERIDINE, "gnps", c), (PIPERIDINE, "gnps", ([], []))]
    data = tmp_path / "data"
    data.mkdir()
    table = pa.table({
        "inchikey14": [ik(s) for s, _, _ in rows], "normalized_smiles": [s for s, _, _ in rows], "ingest_lib": [lib for _, lib, _ in rows],
        "precursor_mz": [300.0] * len(rows), "adduct": ["[M+H]+"] * len(rows), "instrument_type": ["QTOF"] * len(rows),
        "ms2_mzs": pa.array([p[0] for _, _, p in rows], type=pa.list_(pa.float32())),
        "ms2_normalized_intensities": pa.array([p[1] for _, _, p in rows], type=pa.list_(pa.float32())),
    })
    pq.write_table(table, data / "train.parquet", row_group_size=4)
    (tmp_path / "coconut.txt").write_text("")
    folds.build(data, tmp_path / "out", tmp_path / "coconut.txt", bronze=0, margin=0.99)
    res = dups.report(data, tmp_path / "out")
    assert res["rows"] == 9 and res["molecules"] == 3 and res["spectra_with_fewer_than_3_peaks"] == 3
    assert res["exact_copies"] == 2 and res["exact_copies_within_one_library"] == 1 and res["exact_copies_across_libraries"] == 1
    assert np.load(tmp_path / "out/dup_rows.npy").tolist() == [1, 2]                           # the first of each stays
    assert res["library_pairs_sharing_exact_copies"] == {"gnps + mona": 1}
    assert res["peak_lists_filed_under_two_molecules"] == 2 and res["molecules_touched_by_them"] == 2
    assert res["gold_molecules"] == 1 and res["gold_with_public_spectra"] == 1 and res["gold_by_public_library"] == {"gnps": 1, "mona": 1}
    assert res["libraries"]["gnps"]["spectra"] == 5 and res["gold_spectra_that_copy_another_library"] == 0
    text = "\n".join(folds.summary(tmp_path / "out"))
    assert "exact copies: 2 spectra" in text and "label conflicts: 2 peak lists" in text


def test_panel_sources(tmp_path):
    rows = [(ik(OCTANOL), OCTANOL, "enveda-np-examples"), (ik(GLUCOSE), GLUCOSE, "enveda-180"), (ik(QUERCETIN), QUERCETIN, "gnps"),
            (ik(PIPERIDINE), PIPERIDINE, "gnps")]
    data = _train(tmp_path, rows)
    (tmp_path / "coconut.txt").write_text(ik(QUERCETIN) + "\n")
    folds.build(data, tmp_path / "out", tmp_path / "coconut.txt", bronze=5, margin=0.99, sealed_gold=0, sealed_silver=0.0, sealed_bronze=0.0)
    mass = {s: keys.describe(s)[5] for s in (OCTANOL, GLUCOSE, QUERCETIN, NONANOL)}
    pd.DataFrame({"smiles": [QUERCETIN], "key14": [ik(QUERCETIN)], "mass": [mass[QUERCETIN]]}).to_parquet(tmp_path / "coconut.parquet")
    pc = pd.DataFrame({"smiles": [OCTANOL, GLUCOSE, GLUCOSE, NONANOL], "key14": [ik(OCTANOL), ik(GLUCOSE), "ISOMEROFGLUCOS", ik(NONANOL)],
                       "mass": [mass[OCTANOL], mass[GLUCOSE], mass[GLUCOSE], mass[NONANOL]]}).sort_values("mass")
    pc.to_parquet(tmp_path / "pubchem_smiles.parquet")
    p = sources.panel_sources(tmp_path / "out", tmp_path / "coconut.parquet", tmp_path / "pubchem_smiles.parquet").set_index("role")
    assert p.loc["gold", "in_pubchem"] and not p.loc["gold", "in_coconut"] and p.loc["gold", "n_pubchem"] == 1
    assert p.loc["silver", "in_pubchem"] and p.loc["silver", "n_pubchem"] == 2 and p.loc["silver", "n_coconut"] == 0
    assert p.loc["bronze", "in_coconut"] and not p.loc["bronze", "in_pubchem"]
    text = "\n".join(sources.summary(p.reset_index()))
    assert "gold 1 | in coconut 0.0%" in text and "only PubChem 100.0%" in text and (tmp_path / "out/panel_sources.csv").exists()
