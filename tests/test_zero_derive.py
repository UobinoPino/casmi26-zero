"""The rules of lane 4 on real natural products: pairs that differ by one or two known modifications are found from
either side, a derivative has the formula its rule promises, groups come off only where they are, and the work is
bounded and the same every time."""
import numpy as np
import pytest

pytest.importorskip("rdkit")
from rdkit import Chem

from casmi26.zero import derive

MOLS = {
    "kaempferol": "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "quercetin": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "isorhamnetin": "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O",
    "isoquercitrin": "O=c1c(OC2OC(CO)C(O)C(O)C2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "quercitrin": "CC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O",
    "rutin": "CC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O",
    "naringenin": "O=C1CC(c2ccc(O)cc2)Oc2cc(O)cc(O)c21",
    "naringenin_chalcone": "O=C(C=Cc1ccc(O)cc1)c1c(O)cc(O)cc1O",
    "apigenin": "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "prenylnaringenin": "CC(C)=CCc1c(O)cc(O)c2c1OC(c1ccc(O)cc1)CC2=O",
    "vitexin": "O=c1cc(-c2ccc(O)cc2)oc2c(C3OC(CO)C(O)C(O)C3O)c(O)cc(O)c12",
    "caffeic": "O=C(O)C=Cc1ccc(O)c(O)c1",
    "ferulic": "COc1cc(C=CC(=O)O)ccc1O",
    "quinic": "O=C(O)C1(O)CC(O)C(O)C(O)C1",
    "chlorogenic": "O=C(C=Cc1ccc(O)c(O)c1)OC1CC(O)(C(=O)O)CC(O)C1O",
    "morphine": "CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5",
    "codeine": "COc1ccc2c3c1OC1C(O)C=CC4C(C2)N(C)CCC341",
    "normorphine": "Oc1ccc2c3c1OC1C(O)C=CC4C(C2)NCCC341",
    "morphine_glucuronide": "CN1CCC23c4c5ccc(OC6OC(C(=O)O)C(O)C(O)C6O)c4OC2C(O)C=CC3C1C5",
    "daidzein": "O=c1c(-c2ccc(O)cc2)coc2cc(O)ccc12",
    "genistein": "O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12",
    "genistin": "O=c1c(-c2ccc(O)cc2)coc2cc(OC3OC(CO)C(O)C(O)C3O)cc(O)c12",
    "malonylgenistin": "O=C(O)CC(=O)OCC1OC(Oc2cc(O)c3c(=O)c(-c4ccc(O)cc4)coc3c2)C(O)C(O)C1O",
    "resveratrol": "Oc1ccc(C=Cc2cc(O)cc(O)c2)cc1",
    "piceid": "Oc1ccc(C=Cc2cc(O)cc(OC3OC(CO)C(O)C(O)C3O)c2)cc1",
    "pterostilbene": "COc1cc(C=Cc2ccc(O)cc2)cc(OC)c1",
    "salicylic": "O=C(O)c1ccccc1O",
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "methyl_salicylate": "COC(=O)c1ccccc1O",
    "estradiol": "CC12CCC3c4ccc(O)cc4CCC3C1CCC2O",
    "estrone": "CC12CCC3c4ccc(O)cc4CCC3C1CCC2=O",
    "estradiol_sulfate": "CC12CCC3c4ccc(OS(=O)(=O)O)cc4CCC3C1CCC2O",
    "tyrosine": "NC(Cc1ccc(O)cc1)C(=O)O",
    "tyramine": "NCCc1ccc(O)cc1",
    "methyltyramine": "CNCCc1ccc(O)cc1",
    "hordenine": "CN(C)CCc1ccc(O)cc1",
    "feruloyltyramine": "COc1cc(C=CC(=O)NCCc2ccc(O)cc2)ccc1O",
    "oleanolic": "CC1(C)CCC2(C(=O)O)CCC3(C)C(=CCC4C5(C)CCC(O)C(C)(C)C5CCC43C)C2C1",
    "hederagenin": "CC1(C)CCC2(C(=O)O)CCC3(C)C(=CCC4C5(C)CCC(O)C(C)(CO)C5CCC43C)C2C1",
    "mevalonic": "CC(O)(CCO)CC(=O)O",
    "mevalonolactone": "CC1(O)CCOC(=O)C1",
    "epicatechin": "Oc1cc(O)c2c(c1)OC(c1ccc(O)c(O)c1)C(O)C2",
    "epicatechin_gallate": "O=C(OC1Cc2c(O)cc(O)cc2OC1c1ccc(O)c(O)c1)c1cc(O)c(O)c(O)c1",
    "epigallocatechin": "Oc1cc(O)c2c(c1)OC(c1cc(O)c(O)c(O)c1)C(O)C2",
    "jatrorrhizine": "COc1ccc2cc3[n+](cc2c1OC)CCc1cc(O)c(OC)cc1-3",
    "palmatine": "COc1ccc2cc3[n+](cc2c1OC)CCc1cc(OC)c(OC)cc1-3",
    "scoulerine": "COc1ccc2c(c1O)CN1CCc3cc(OC)c(O)cc3C1C2",
    "cheilanthifoline": "COc1cc2c(cc1O)C1Cc3ccc4c(c3CN1CC2)OCO4",
    "protocatechuic": "O=C(O)c1ccc(O)c(O)c1",
    "piperonylic": "O=C(O)c1ccc2c(c1)OCO2",
    "gallic": "O=C(O)c1cc(O)c(O)c(O)c1",
    "glucose_gallate": "O=C(OC1OC(CO)C(O)C(O)C1O)c1cc(O)c(O)c(O)c1",
    "testosterone": "CC12CCC3C(CCC4=CC(=O)CCC43C)C1CCC2O",
    "androstenedione": "CC12CCC3C(CCC4=CC(=O)CCC43C)C1CCC2=O",
    "dihydrotestosterone": "CC12CCC3C(CCC4CC(=O)CCC43C)C1CCC2O",
    "lovastatin": "CCC(C)C(=O)OC1CC(C)C=C2C=CC(C)C(CCC3CC(O)CC(=O)O3)C21",
    "simvastatin": "CCC(C)(C)C(=O)OC1CC(C)C=C2C=CC(C)C(CCC3CC(O)CC(=O)O3)C21",
    "cholic": "CC(CCC(=O)O)C1CCC2C3C(O)CC4CC(O)CCC4(C)C3CC(O)C12C",
    "deoxycholic": "CC(CCC(=O)O)C1CCC2C3CCC4CC(O)CCC4(C)C3CC(O)C12C",
    "glycocholic": "CC(CCC(=O)NCC(=O)O)C1CCC2C3C(O)CC4CC(O)CCC4(C)C3CC(O)C12C",
    "taurocholic": "CC(CCC(=O)NCCS(=O)(=O)O)C1CCC2C3C(O)CC4CC(O)CCC4(C)C3CC(O)C12C",
    "caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "theobromine": "Cn1cnc2c1c(=O)[nH]c(=O)n2C",
    "tryptophan": "NC(Cc1c[nH]c2ccccc12)C(=O)O",
    "hydroxytryptophan": "NC(Cc1c[nH]c2ccc(O)cc12)C(=O)O",
    "tryptamine": "NCCc1c[nH]c2ccccc12",
    "dimethyltryptamine": "CN(C)CCc1c[nH]c2ccccc12",
    "serotonin": "NCCc1c[nH]c2ccc(O)cc12",
    "melatonin": "COc1ccc2[nH]cc(CCNC(C)=O)c2c1",
    "cinnamic": "O=C(O)C=Cc1ccccc1",
    "coumaric": "O=C(O)C=Cc1ccc(O)cc1",
    "ursolic": "CC1CCC2(C(=O)O)CCC3(C)C(=CCC4C5(C)CCC(O)C(C)(C)C5CCC43C)C2C1C",
    "corosolic": "CC1CCC2(C(=O)O)CCC3(C)C(=CCC4C5(C)CC(O)C(O)C(C)(C)C5CCC43C)C2C1C",
    "luteolin": "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "cynaroside": "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(OC3OC(CO)C(O)C(O)C3O)cc(O)c12",
    "artemisinic": "C=C(C(=O)O)C1CCC(C)C2CCC(C)=CC21",
    "dihydroartemisinic": "CC(C(=O)O)C1CCC(C)C2CCC(C)=CC21",
    "linalool": "C=CC(C)(O)CCC=C(C)C",
    "linalyl_acetate": "C=CC(C)(CCC=C(C)C)OC(C)=O",
    "abscisic": "CC(C=CC1(O)C(C)=CC(=O)CC1(C)C)=CC(=O)O",
    "abscisic_glucose_ester": "CC(C=CC1(O)C(C)=CC(=O)CC1(C)C)=CC(=O)OC1OC(CO)C(O)C(O)C1O",
    "jasmonic": "CCC=CCC1C(=O)CCC1CC(=O)O",
    "jasmonoyl_isoleucine": "CCC=CCC1C(=O)CCC1CC(=O)NC(C(=O)O)C(C)CC",
    "emodin": "Cc1cc(O)c2c(c1)C(=O)c1cc(O)cc(O)c1C2=O",
    "physcion": "COc1cc(O)c2c(c1)C(=O)c1cc(C)cc(O)c1C2=O",
    "aloe_emodin": "O=C1c2cccc(O)c2C(=O)c2c(O)cc(CO)cc21",
    "rhein": "O=C(O)c1cc(O)c2c(c1)C(=O)c1cccc(O)c1C2=O",
    "chrysophanol": "Cc1cc(O)c2c(c1)C(=O)c1cccc(O)c1C2=O",
    "pellitorine": "CCCCCC=CC=CC(=O)NCC(C)C",
    "decadienoic": "CCCCCC=CC=CC(=O)O",
    "palmitic": "CCCCCCCCCCCCCCCC(=O)O",
    "stearic": "CCCCCCCCCCCCCCCCCC(=O)O",
    "oleic": "CCCCCCCCC=CCCCCCCCC(=O)O",
    "senecionine": "CC=C1CC(C)C(C)(O)C(=O)OCC2=CCN3CCC(OC1=O)C23",
    "senecionine_oxide": "CC=C1CC(C)C(C)(O)C(=O)OCC2=CC[N+]3([O-])CCC(OC1=O)C23",
}
# (one molecule, another, how many rules apart)
PAIRS = [
    ("kaempferol", "quercetin", 1), ("quercetin", "isorhamnetin", 1), ("quercetin", "isoquercitrin", 1), ("quercetin", "quercitrin", 1),
    ("quercetin", "rutin", 2), ("isoquercitrin", "rutin", 1), ("naringenin", "apigenin", 1), ("naringenin", "prenylnaringenin", 1),
    ("naringenin_chalcone", "naringenin", 1), ("apigenin", "vitexin", 1), ("caffeic", "ferulic", 1), ("quinic", "chlorogenic", 1),
    ("morphine", "codeine", 1), ("morphine", "normorphine", 1), ("morphine", "morphine_glucuronide", 1), ("daidzein", "genistein", 1),
    ("genistein", "genistin", 1), ("daidzein", "genistin", 2), ("genistin", "malonylgenistin", 1), ("resveratrol", "piceid", 1),
    ("resveratrol", "pterostilbene", 2), ("salicylic", "aspirin", 1), ("salicylic", "methyl_salicylate", 1), ("estradiol", "estrone", 1),
    ("estradiol", "estradiol_sulfate", 1), ("tyrosine", "tyramine", 1), ("tyramine", "methyltyramine", 1), ("tyramine", "hordenine", 2),
    ("tyramine", "feruloyltyramine", 1), ("ferulic", "feruloyltyramine", 1), ("oleanolic", "hederagenin", 1), ("mevalonic", "mevalonolactone", 1),
    ("epicatechin", "epicatechin_gallate", 1), ("epicatechin", "epigallocatechin", 1), ("jatrorrhizine", "palmatine", 1),
    ("scoulerine", "cheilanthifoline", 1), ("protocatechuic", "piperonylic", 1), ("gallic", "glucose_gallate", 1),
    ("testosterone", "androstenedione", 1), ("testosterone", "dihydrotestosterone", 1), ("lovastatin", "simvastatin", 1),
    ("cholic", "deoxycholic", 1), ("cholic", "glycocholic", 1), ("cholic", "taurocholic", 1), ("glycocholic", "taurocholic", 2),
    ("caffeine", "theobromine", 1), ("tryptophan", "hydroxytryptophan", 1), ("tryptamine", "dimethyltryptamine", 2),
    ("tryptophan", "tryptamine", 1), ("serotonin", "melatonin", 2), ("cinnamic", "coumaric", 1), ("coumaric", "caffeic", 1),
    ("ursolic", "corosolic", 1), ("apigenin", "luteolin", 1), ("luteolin", "cynaroside", 1), ("artemisinic", "dihydroartemisinic", 1),
    ("linalool", "linalyl_acetate", 1), ("abscisic", "abscisic_glucose_ester", 1), ("jasmonic", "jasmonoyl_isoleucine", 1),
    ("emodin", "physcion", 1), ("chrysophanol", "emodin", 1), ("chrysophanol", "aloe_emodin", 1), ("aloe_emodin", "rhein", 1),
    ("chrysophanol", "rhein", 2), ("decadienoic", "pellitorine", 1), ("palmitic", "stearic", 1), ("stearic", "oleic", 1),
    ("palmitic", "oleic", 2), ("senecionine", "senecionine_oxide", 1),
]


def canon(name: str) -> str:
    return Chem.MolToSmiles(derive.read(MOLS[name]))


def mass(name: str) -> float:
    return derive.mass_of(derive.read(MOLS[name]))


def test_every_rule_is_undone_by_a_rule_of_the_list():
    rules = derive.rules()
    assert len(rules) > 140 and all(derive.read(s) is not None for s in MOLS.values())
    for r in rules.values():
        back = rules[r.inverse]
        assert back.inverse == r.name and tuple(-x for x in back.delta) == r.delta and back.mass == pytest.approx(-r.mass, abs=1e-9)
        assert r.mass == pytest.approx(float(np.array(r.delta) @ derive.EL_MASS), abs=1e-9)
        assert r.kind == {"+": "add", "-": "cut"}.get(r.name[0], "simple")
    assert rules["hydroxy"].delta == (0, 0, 0, 1, 0, 0, 0, 0, 0, 0) and rules["+hexose"].mass == pytest.approx(162.0528, abs=1e-4)
    assert rules["methyl"].mass == pytest.approx(14.01565, abs=1e-5) and rules["chroman"].mass == 0 and rules["close"].mass == pytest.approx(-2.01565, abs=1e-5)
    c = derive.combos()
    assert (np.diff(c["mass"]) >= 0).all() and len(c["mass"]) == len(c["seqs"]) == len(c["steps"]) and set(c["steps"].tolist()) == {1, 2}
    assert c["zero"].sum() == 1
    moves = c["seqs"][int(np.flatnonzero(c["zero"])[0])]                 # a group that moves comes off first: one order only
    assert ("-hexose", "+hexose") in moves and ("+hexose", "-hexose") not in moves and ("demethyl", "methyl") in moves
    assert ("methyl", "demethyl") not in moves and ("chroman",) in moves and ("flavanone",) in moves
    for seqs in c["seqs"]:                                              # one rule before two, the likelier rules first
        assert [derive.likelihood(q) for q in seqs] == sorted(derive.likelihood(q) for q in seqs)
    assert derive.likelihood(("methyl",)) < derive.likelihood(("bromo",)) < derive.likelihood(("methyl", "methyl"))


@pytest.mark.parametrize("a,b,steps", PAIRS, ids=[f"{a}-{b}" for a, b, _ in PAIRS])
def test_real_pairs_are_found_from_either_side(a, b, steps):
    for x, y in ((a, b), (b, a)):
        got = derive.derive(canon(x), mass(y))
        path = got.get(canon(y))
        assert path is not None and path.count(">") + 1 == steps, (x, y, path, len(got))
        assert canon(x) not in got                                       # a structure is not its own derivative
        rules = derive.rules()
        want = derive._vector(derive.read(MOLS[x])) + sum(np.array(rules[name].delta) for name in path.split(">"))
        assert (derive._vector(derive.read(MOLS[y])) == want).all()


def test_a_derivative_has_the_formula_its_rule_promises():
    rules = derive.rules()
    for name in ("quercetin", "morphine", "chlorogenic", "oleanolic", "jatrorrhizine", "senecionine"):
        mol = derive.read(MOLS[name])
        base = derive._vector(mol)
        near = derive.neighbours(MOLS[name])
        assert len(near) > 40 and canon(name) not in near
        for smiles, rule in near.items():
            got = Chem.MolFromSmiles(smiles)
            assert got is not None and Chem.MolToSmiles(got) == smiles and "@" not in smiles and "." not in smiles
            assert (derive._vector(got) == base + np.array(rules[rule].delta)).all(), (name, rule, smiles)
    assert derive.neighbours("not a smiles") == {} and derive.neighbours("CCO.Cl") == {} and derive.read("C[Si](C)(C)C") is None
    assert derive.read("C[C@H](N)C(=O)O") is not None and Chem.MolToSmiles(derive.read("C[C@H](N)C(=O)O")) == "CC(N)C(=O)O"
    assert derive.key_of("C[C@H](N)C(=O)O") == derive.key_of("CC(N)C(=O)O") == Chem.MolToInchiKey(Chem.MolFromSmiles("CC(N)C(=O)O"))[:14]


def test_a_group_comes_off_only_where_it_stands_alone():
    step = lambda name, rule: derive.step(derive.read(MOLS[name]), rule)   # noqa: E731
    assert step("rutin", "-deoxyhexose") == {canon("isoquercitrin")} and step("rutin", "-hexose") == set()   # the glucose carries the rhamnose
    assert step("vitexin", "-hexose") == {canon("apigenin")}               # from a carbon of the ring too
    assert step("quercetin", "-hexose") == set() and step("chlorogenic", "-caffeoyl") == {canon("quinic")}
    assert step("salicylic", "+acetyl") == {canon("aspirin")}              # the acid's own hydroxyl takes no acyl
    assert canon("methyl_salicylate") in step("salicylic", "methyl") and step("aspirin", "-acetyl") == {canon("salicylic")}
    assert step("glycocholic", "-glycine") == {canon("cholic")} and step("cholic", "-glycine") == set()
    assert step("feruloyltyramine", "-tyramine") == {canon("ferulic")} and step("feruloyltyramine", "-feruloyl") == {canon("tyramine")}
    assert len(step("quercetin", "+hexose")) == 10                          # five hydroxyls and five free ring carbons
    assert len(step("quercetin", "+deoxyhexose")) == 5


def test_rings_the_rules_must_tell_apart():
    step = lambda smiles, rule: derive.step(derive.read(smiles), rule)     # noqa: E731
    assert step(MOLS["apigenin"], "hydrogen") == {canon("naringenin")}     # the 2,3 bond of a flavone, not its benzene rings
    assert step("c1ccccc1", "hydrogen") == set() and step("c1ccncc1", "hydrogen") == set()
    assert step("O=c1ccc2ccccc2o1", "hydrogen") == {"O=C1CCc2ccccc2O1"} and step("c1ccc2[nH]ccc2c1", "hydrogen") == {"c1ccc2c(c1)CCN2"}
    assert step(MOLS["mevalonic"], "dewater") >= {canon("mevalonolactone")}
    far = "OCCCCCCCCCCCC(=O)O"                                             # a hydroxy acid closes into a ring of 5 to 7 only
    assert not any("1" in s for s in step(far, "dewater")) and step("OCCCC(=O)O", "dewater") >= {"O=C1CCCO1"}
    assert step("O=C1CCCO1", "water") == {"O=C(O)CCCO"}
    assert step("COc1ccccc1O", "close") == {"c1ccc2c(c1)OCO2"} and step("c1ccc2c(c1)OCO2", "open") == {"COc1ccccc1O"}
    assert step("Oc1ccccc1O", "bridge") == {"c1ccc2c(c1)OCO2"} and step("c1ccc2c(c1)OCO2", "unbridge") == {"Oc1ccccc1O"}
    assert step("CC(C)=CCc1ccccc1O", "pyran") == {"CC1(C)C=Cc2ccccc2O1"} and step("CC(C)=CCc1ccccc1O", "chroman") == {"CC1(C)CCc2ccccc2O1"}
    assert step("CCCCCC", "homolog") == {"CCCCCCC"} and step("C1CCCCC1", "homolog") == set() and step("CCCCCCC", "shorten") == {"CCCCC"}


def test_the_work_is_bounded_and_the_same_every_time():
    parent, target = canon("isoquercitrin"), mass("rutin")
    full = derive.derive(parent, target)
    assert canon("rutin") in full and len(full) <= 300 and derive.derive(parent, target) == full
    paths = list(full.values())
    one = [p.count(">") == 0 for p in paths]
    assert one[0] and one == sorted(one, reverse=True)                     # one rule before two
    few = derive.derive(parent, target, limit=7)
    assert len(few) == 7 and list(few.items()) == list(full.items())[:7]
    assert set(derive.derive(parent, target, steps=1).values()) == {"+deoxyhexose"}
    assert len(derive.derive(parent, target, calls=3)) < len(derive.derive(parent, target, limit=10**6, calls=10**6))
    assert derive.derive(parent, 100.0) == {} and derive.derive("not a smiles", target) == {} and derive.derive(parent, float("nan")) == {}
    moved = derive.derive(canon("isoquercitrin"), mass("isoquercitrin"))   # an isomer: the sugar, a hydroxyl, moved
    assert canon("isoquercitrin") not in moved and "-hexose>+hexose" in set(moved.values()) and "dehydroxy>hydroxy" in set(moved.values())


def test_changes_say_what_a_parent_is():
    iv = derive.changes(mass("rutin"))
    assert len(iv["low"]) == len(iv["high"]) == len(iv["kind"]) == len(derive.combos()["mass"]) and (iv["high"] > iv["low"]).all()

    def kind(name: str) -> set:
        inside = (iv["low"] <= mass(name)) & (mass(name) <= iv["high"])
        return set(iv["kind"][inside].tolist())

    assert kind("isoquercitrin") == {derive.ONE} and kind("quercetin") == {derive.TWO} and kind("rutin") == {derive.SAME}
    assert kind("caffeine") == set()


def test_command_line(capsys):
    derive.cli(["rules"])
    out = capsys.readouterr().out
    assert "+hexose" in out and "undone by -hexose" in out and "an isomer" in out and f"{len(derive.rules())} rules" in out
    derive.cli(["show", MOLS["caffeic"], "--mass", f"{mass('ferulic'):.4f}"])
    out = capsys.readouterr().out
    assert canon("ferulic") in out and "methyl" in out
    derive.cli(["show", "CCO"])
    assert "structures" in capsys.readouterr().out
