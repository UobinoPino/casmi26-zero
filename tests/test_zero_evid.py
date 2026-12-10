"""The evidence weighed in before the lists are cut (casmi26.zero.evid) and the documentation's table (casmi26.zero.docs)."""
import gzip

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from casmi26.zero import docs, evid


def test_the_mass_error_as_evidence():
    ll = evid.loglike([-1.8, -0.5, -3.1, 8.0, np.nan], -1.8, 1.3)
    assert ll[0] == pytest.approx(0.0, abs=1e-12)                     # at the instrument's centre: nothing is taken
    assert ll[1] == pytest.approx(ll[2]) and ll[3] < ll[1] < 0        # as far above as below; farther costs more
    assert ll[3] == pytest.approx(np.log(evid.EPS), abs=1e-3)         # ... but never more than the share of wild errors
    assert np.isnan(ll[4])
    assert evid.loglike([1e6, -1e6], 0.0, 1.0).tolist() == pytest.approx([np.log(evid.EPS)] * 2)

    e = evid.evidence(np.array([0, 0, 0, 1, 1]), [-1.8, 8.0, np.nan, np.nan, np.nan], -1.8, 1.3)
    assert e[2] == pytest.approx((e[0] + e[1]) / 2)                   # no mass: neither preferred nor put last
    assert (e[3:] == 0).all()                                         # a molecule whose candidates have no mass: nothing is said

    prob, mol = np.array([0.5, 0.3, 0.1, 0.2, 0.1]), np.array([0, 0, 0, 1, 1])
    new = evid.weigh(prob, mol, e, 1.0)
    assert new[:3].sum() == pytest.approx(0.9) and new[3:].tolist() == pytest.approx([0.2, 0.1])   # a molecule's chances keep their sum
    assert new[0] / new[1] == pytest.approx(prob[0] / prob[1] * np.exp(e[0] - e[1]))
    assert new[0] > prob[0] and new[1] < prob[1]
    half = evid.weigh(prob, mol, e, 0.5)
    assert prob[0] < half[0] < new[0]
    assert evid.weigh(prob, mol, e, 0.0).tolist() == pytest.approx(prob.tolist())
    assert evid.weigh(np.array([0.0, 0.0]), np.array([0, 0]), np.array([-1.0, 0.0]), 1.0).tolist() == [0.0, 0.0]


def test_the_instrument_is_read_from_the_file():
    rng = np.random.default_rng(0)
    rows = []
    for m in range(40):                                               # 30 molecules with a strong library match, 10 without
        firm = m < 30
        rows.append((m, "K", 0.95 if firm else 0.3, rng.normal(-2.2, 0.9)))
        rows += [(m, "K", 0.2, rng.uniform(-10, 10)) for _ in range(5)]
        rows += [(m, "P", np.nan, rng.uniform(-10, 10)) for _ in range(5)]
    t = pd.DataFrame(rows, columns=["mol", "set", "lib_best", "mass_ppm"])
    m = evid.fit(t)
    assert m["from"] == "the file" and m["molecules"] == 30
    assert abs(m["mu"] + 2.2) < 0.5 and evid.SIGMA_RANGE[0] <= m["sigma"] <= 1.5
    few = evid.fit(t[t["mol"] < 10])
    assert few["from"] == "the constants" and (few["mu"], few["sigma"]) == (evid.MU, evid.SIGMA) and few["molecules"] == 10
    far = evid.fit(t.assign(mass_ppm=t["mass_ppm"] - 6.0))            # a file off calibration: read, but held to the range
    assert far["from"] == "the file" and far["mu"] == evid.MU_RANGE[0] and far["read"]["mu"] < -7
    one = evid.fit(t.assign(mass_ppm=-2.0))
    assert one["sigma"] == evid.SIGMA_RANGE[0]                        # no spread at all: the narrowest the instrument is given
    by_mass = t.assign(q_mass=300.0, cand_mass=300.0 * (1 + t["mass_ppm"] * 1e-6)).drop(columns="mass_ppm")
    assert evid.ppm_of(by_mass) == pytest.approx(t["mass_ppm"].to_numpy(), abs=1e-6)
    with pytest.raises(ValueError, match="the candidates have no mass"):
        evid.fit(t.drop(columns="mass_ppm"))
    by_smiles = pd.DataFrame({"smiles": ["CCO", "CC(=O)[O-].[Na+]", "not a structure"], "q_mass": [46.0, 60.0, 50.0]})
    ppm = evid.ppm_of(by_smiles)                                      # no pieces: the parent's own mass, computed here
    assert ppm[0] == pytest.approx((46.041865 / 46.0 - 1) * 1e6, abs=0.5) and abs(ppm[1] - (60.021129 / 60.0 - 1) * 1e6) < 0.5 and np.isnan(ppm[2])
    line = evid.mass_line({**m, "weight": 1.0, "known": 1.0, "firsts": {"other": 3, "of": 40}})
    assert line.startswith("ZINFER mass: weight 1, the error centred at -") and "from the file (30 molecules" in line
    assert evid.mass_line({"error": "ValueError: x"}) == "ZINFER mass: FAILED (ValueError: x): the lists are without it"


def test_the_documentation_weights():
    assert evid.parse_docs("0.3") == {"K": 0.3, "P": 0.3}
    assert evid.parse_docs("K:0.2,P:0.4") == {"K": 0.2, "P": 0.4} and evid.parse_docs("p:1") == {"P": 1.0}
    assert evid.parse_docs("") == {} and evid.parse_docs(None) == {} and evid.parse_docs("0") == {} and evid.parse_docs("K:0") == {}
    assert evid.parse_docs({"K": 0.5}) == {"K": 0.5}
    for bad in ("D:1", "x", "K:-1", "K:a", "0.3,0.4"):
        with pytest.raises(ValueError, match="--docs-weight"):
            evid.parse_docs(bad)
    assert docs.pop([1, 2, 10, 0], [0, 0, 5, 0]).tolist() == pytest.approx([0.0, np.log(2), np.log(10) + np.log(6), 0.0])


def test_the_documentation_table(tmp_path):
    # our PubChem table: 400 compounds sorted by mass; the compounds 2k and 2k + 1 are two stereo forms of one structure
    rng = np.random.default_rng(1)
    mass = np.sort(np.repeat(rng.uniform(150, 900, 200), 2))
    keys = np.repeat([f"KEY{i:011d}" for i in range(200)], 2)
    cid = rng.permutation(np.arange(1, 401))
    pc = tmp_path / "pubchem_smiles.parquet"
    pq.write_table(pa.table({"smiles": ["C"] * 400, "key14": keys, "mass": mass, "cid": cid}), pc, row_group_size=64)
    n_sid = rng.integers(1, 4, 401)
    n_sid[0] = 0
    n_pm = np.where(rng.random(401) < 0.3, rng.integers(1, 30, 401), 0)
    with gzip.open(tmp_path / "CID-SID.gz", "wt") as f:               # three columns, each line twice, not in order
        for c in rng.permutation(np.arange(1, 401)):
            for j in range(n_sid[c]):
                f.write(f"{c}\t{1000 * c + j}\t1\n" * 2)
        f.write("999\t5\t1\n")                                        # a compound our table does not hold
    with gzip.open(tmp_path / "CID-PMID.gz", "wt") as f:              # two columns
        for c in range(1, 401):
            for j in range(n_pm[c]):
                f.write(f"{c}\t{70 + j}\n")
    out = tmp_path / "docs" / "docs.parquet"
    info = docs.build(tmp_path / "CID-SID.gz", tmp_path / "CID-PMID.gz", pc, out, row_group=32, batch=90)
    got = pd.read_parquet(out)
    assert list(got.columns) == ["key14", "mass", "sids", "pmids"] and got["mass"].is_monotonic_increasing
    want = pd.DataFrame({"key14": keys, "sids": n_sid[cid], "pmids": n_pm[cid]}).groupby("key14").sum()
    want = want[(want["sids"] >= 2) | (want["pmids"] >= 1)]            # one deposit and no article: not written (its push is 0)
    assert len(got) == len(want) == info["kept"] and info["structures"] == 200 and info["compounds"] == 400
    assert got.set_index("key14")["sids"].to_dict() == want["sids"].to_dict()      # a structure's stereo forms add, a line twice counts once
    assert got.set_index("key14")["pmids"].to_dict() == want["pmids"].to_dict()
    assert info["sid"]["columns"] == 3 and info["pmid"]["columns"] == 2 and info["sid"]["pairs"] == int(n_sid.sum()) + 1
    assert pq.ParquetFile(out).metadata.num_row_groups > 3

    q = mass[[10, 200, 390]]
    near = docs.read(out, q, 12.0)
    inside = got[np.any(np.abs(got["mass"].to_numpy()[:, None] / q[None, :] - 1) <= 12e-6, axis=1)]
    assert set(near["key14"]) == set(inside["key14"]) and len(near) == len(inside) > 0
    asked = [near["key14"].iloc[0], "NOT-IN-THE-TABLE"]
    row = near.iloc[0]
    assert evid.DOCS_PPM == 12.0 and docs.of(near, asked).tolist() == pytest.approx([float(docs.pop(row["sids"], row["pmids"])), 0.0])
    assert len(docs.read(out, [5000.0], 12.0)) == 0 and docs.of(docs.read(out, [5000.0], 12.0), asked).tolist() == [0.0, 0.0]

    # files that are not what the code reads are refused, and nothing is written over the table
    (tmp_path / "head.txt").write_text("cid\tsid\n1\t2\n")
    with pytest.raises(ValueError, match="is not lines of CID, tab, id"):
        docs.counts(tmp_path / "head.txt")
    pq.write_table(pa.table({"smiles": ["C"] * 3, "key14": ["A", "B", "C"], "mass": [3.0, 2.0, 1.0], "cid": [1, 2, 3]}), tmp_path / "unsorted.parquet")
    with pytest.raises(ValueError, match="is not sorted by mass"):
        docs.build(tmp_path / "CID-SID.gz", tmp_path / "CID-PMID.gz", tmp_path / "unsorted.parquet", tmp_path / "x.parquet")
    before = out.read_bytes()
    with pytest.raises(SystemExit, match="ZDOCS FAILED: the files do not say of caffeine or aspirin what everyone knows"):
        docs.build(tmp_path / "CID-SID.gz", tmp_path / "CID-PMID.gz", pc, out, check=True)
    assert out.read_bytes() == before and not out.with_name(out.name + ".part").exists()

    # the names and the patents: lines of CID, tab, a text; each file given adds its column, the rows stay the same
    n_syn, n_pat = rng.integers(0, 6, 401), np.where(rng.random(401) < 0.2, rng.integers(1, 9, 401), 0)
    with gzip.open(tmp_path / "CID-Synonym-filtered.gz", "wt") as f:
        for c in range(1, 401):
            for j in range(n_syn[c]):
                f.write(f"{c}\tname {j} of {c}\n")
        f.write("999\ta compound our table does not hold\n")
    with gzip.open(tmp_path / "CID-Patent.gz", "wt") as f:
        for c in rng.permutation(np.arange(1, 401)):
            for j in range(n_pat[c]):
                f.write(f"{c}\tUS-{c}{j}-A1\n")
    out2 = tmp_path / "docs" / "docs2.parquet"
    info2 = docs.build(tmp_path / "CID-SID.gz", tmp_path / "CID-PMID.gz", pc, out2, row_group=32, batch=90, syn=tmp_path / "CID-Synonym-filtered.gz",
                       pat=tmp_path / "CID-Patent.gz")
    got2 = pd.read_parquet(out2)
    assert list(got2.columns) == ["key14", "mass", "sids", "pmids", "syns", "pats"] and info2["columns"] == ["sids", "pmids", "syns", "pats"]
    assert got2[["key14", "mass", "sids", "pmids"]].equals(got) and info2["syns"]["lines"] == int(n_syn[1:].sum()) + 1
    want2 = pd.DataFrame({"key14": keys, "syns": n_syn[cid], "pats": n_pat[cid]}).groupby("key14").sum().loc[got2["key14"]]
    assert got2["syns"].tolist() == want2["syns"].tolist() and got2["pats"].tolist() == want2["pats"].tolist()
    only = tmp_path / "docs" / "docs_pat.parquet"
    docs.build(tmp_path / "CID-SID.gz", tmp_path / "CID-PMID.gz", pc, only, row_group=32, batch=90, pat=tmp_path / "CID-Patent.gz")
    assert list(pd.read_parquet(only).columns) == ["key14", "mass", "sids", "pmids", "pats"]
    near2 = docs.read(out2, q, 12.0)
    assert list(near2.columns) == ["key14", "sids", "pmids", "syns", "pats"] and set(near2["key14"]) == set(near["key14"])
    said = docs.more(near2, asked)
    row2 = near2.iloc[0]
    assert list(said) == ["d_sids", "d_pmids", "d_syns", "d_pats"] and all(v[1] == 0.0 for v in said.values())
    assert said["d_sids"][0] + said["d_pmids"][0] == pytest.approx(docs.of(near2, asked)[0])
    assert said["d_syns"][0] == pytest.approx(np.log1p(row2["syns"])) and said["d_pats"][0] == pytest.approx(np.log1p(row2["pats"]))
    assert list(docs.more(near, asked)) == ["d_sids", "d_pmids"]                    # a table of the two counts: the two
    (tmp_path / "names.txt").write_text("cid\tname\n1\tx\n")
    with pytest.raises(ValueError, match="is not lines of CID, tab, a text"):
        docs.lines_of(tmp_path / "names.txt")

    # the same table from the one of the two counts: its rows, deposits and articles kept, the two count files not read
    for at, batch in enumerate((90, 37, 1000)):
        ext = tmp_path / "docs" / f"docs_ext{at}.parquet"
        info3 = docs.extend(out, pc, ext, syn=tmp_path / "CID-Synonym-filtered.gz", pat=tmp_path / "CID-Patent.gz", row_group=32, batch=batch)
        assert pd.read_parquet(ext).equals(got2) and info3["kept"] == info3["found"] == len(got) and info3["structures"] == 200
        assert pq.ParquetFile(ext).schema_arrow.equals(pq.ParquetFile(out2).schema_arrow)
    docs.extend(out, pc, ext, pat=tmp_path / "CID-Patent.gz", batch=90)
    assert pd.read_parquet(ext).equals(pd.read_parquet(only))
    with pytest.raises(ValueError, match="give --syn, --pat or both"):
        docs.extend(out, pc, ext)
    with pytest.raises(ValueError, match="it is not a table `build` wrote"):
        docs.extend(pc, pc, ext, pat=tmp_path / "CID-Patent.gz")
    kept = ext.read_bytes()
    with pytest.raises(SystemExit, match="ZDOCS FAILED: CID-Synonym-filtered.gz gives caffeine and aspirin fewer than 20 names"):
        docs.extend(out, pc, ext, syn=tmp_path / "CID-Synonym-filtered.gz", check=True)
    assert ext.read_bytes() == kept and not ext.with_name(ext.name + ".part").exists()
    # a row whose structure the PubChem table does not hold (the table was built from another): no name, no patent, and said
    lone = pd.concat([got, pd.DataFrame({"key14": ["ZZZZZZZZZZZZZZ"], "mass": [got["mass"].iloc[40]], "sids": [5], "pmids": [1]})]).sort_values(
        ["mass", "key14"], kind="stable").reset_index(drop=True).astype(got.dtypes)
    pq.write_table(pa.Table.from_pandas(lone, schema=docs.SCHEMA, preserve_index=False), tmp_path / "lone.parquet", row_group_size=32)
    info4 = docs.extend(tmp_path / "lone.parquet", pc, ext, syn=tmp_path / "CID-Synonym-filtered.gz", pat=tmp_path / "CID-Patent.gz", batch=90)
    got4 = pd.read_parquet(ext)
    assert info4["kept"] == len(got) + 1 and info4["found"] == len(got) and got4[["key14", "mass", "sids", "pmids"]].equals(lone)
    assert got4.loc[got4["key14"] == "ZZZZZZZZZZZZZZ", ["syns", "pats"]].to_numpy().tolist() == [[0, 0]]
    assert got4[got4["key14"] != "ZZZZZZZZZZZZZZ"].reset_index(drop=True).equals(got2)
    pq.write_table(pq.read_table(pc).slice(0, 40), tmp_path / "few.parquet")
    with pytest.raises(SystemExit, match="found their structure"):
        docs.extend(tmp_path / "lone.parquet", tmp_path / "few.parquet", ext, pat=tmp_path / "CID-Patent.gz", check=True)


def test_the_library_promotes_the_best_match_of_a_list():
    group = np.array(["a", "a", "a", "b", "b", "c", "c", "d"], dtype=object)
    lib = np.array([0.95, 0.70, np.nan, 0.65, 0.65, np.nan, np.nan, 0.85])
    assert evid.promoted(group, lib, 0.9).tolist() == [True, False, False, False, False, False, False, False]
    assert evid.promoted(group, lib, 0.8).tolist() == [True, False, False, False, False, False, False, True]
    assert evid.promoted(group, lib, 0.6).tolist() == [True, False, False, True, True, False, False, True]   # a tie: each of them
    assert not evid.promoted(group, np.full(8, np.nan), 0.0).any()                                           # nobody measured: nobody promoted
    assert evid.promoted(group[::-1].copy(), lib[::-1].copy(), 0.8).tolist() == [True, False, False, False, False, False, False, True]


def test_how_natural_a_candidate_looks():
    from casmi26.zero import nplike

    glycoside = "C[C@H]1O[C@@H](O[C@@H]2[C@@H](O)[C@H](O)[C@@H](CO)O[C@H]2Oc2cc(O)c3c(c2)OC(c2ccc(O)cc2)CC3=O)[C@H](O)[C@H](O)[C@H]1O"
    sulfonamide = "FC(F)(F)c1ccc(Cl)cc1S(=O)(=O)N"
    got = nplike.scores([glycoside, sulfonamide, "not a structure", None, glycoside])
    assert got[0] > 1.0 and got[1] < -1.0                      # a flavonoid glycoside is natural, a fluorinated sulfonamide is not
    assert np.isnan(got[2]) and np.isnan(got[3]) and got[4] == got[0]
    assert np.allclose(nplike.scores([glycoside, sulfonamide] * 3, procs=2)[:2], got[:2])        # the same in several processes
    assert np.isnan(nplike.scores([None, ""])).all()
    # as evidence: cut at the ends; a candidate without a score takes its list's mean, a list without any takes 0
    e = nplike.evidence([5.0, -4.0, np.nan, np.nan, np.nan, 1.0], ["a", "a", "a", "b", "b", "c"])
    assert np.allclose(e, [3.0, -3.0, 0.0, 0.0, 0.0, 1.0])
    e = nplike.evidence([2.0, np.nan, 0.0], ["a", "a", "a"])
    assert np.allclose(e, [2.0, 1.0, 0.0])
    # the weights a list for Kaggle is asked with: one for every set, or each set's own
    assert nplike.parse("0.5") == {"K": 0.5, "P": 0.5, "D": 0.5} and list(nplike.parse("d:2,P:1")) == ["P", "D"]
    assert nplike.parse("P:1,K:0.5") == {"K": 0.5, "P": 1.0} and nplike.parse({"P": 0.25}) == {"P": 0.25}
    assert nplike.parse("") == {} and nplike.parse(None) == {} and nplike.parse("0") == {} and nplike.parse("P:0") == {}
    for bad in ("much", "X:1", "P:-1", "P:", "K:nan"):
        with pytest.raises(ValueError, match="--np "):
            nplike.parse(bad)
    said = nplike.line({"weights": {"K": 0.5, "P": 1.0}, "structures": 12345, "seconds": 7.4, "firsts": {"other": 9, "of": 400},
                        "sets": {"K": {"candidates": 5000, "scored": 0.999, "natural": 0.66}, "P": {"candidates": 9000, "scored": 1.0, "natural": 0.37}}})
    assert said == ("ZINFER np: K weight 0.5, P weight 1; 12,345 structures scored in 7 s; 66.0% of K's 5,000 candidates look like a natural product "
                    "(99.9% have a number), 37.0% of P's 9,000 candidates look like a natural product (100.0% have a number) | another first "
                    "structure for 9 of 400 molecules")
    assert nplike.line({"error": "ValueError: x"}) == "ZINFER np: FAILED (ValueError: x): the lists are without it"
