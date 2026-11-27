"""Builder invariants and generation/merge guardrails, without GPUs or downloads."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import pandas as pd

ROOT = Path(__file__).parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


builder = module("nb_frigid_public", "scripts/nb_frigid_public.py")
launch = module("frigid_public_launch", "scripts/cells/frigid_public_launch.py")
merge = module("frigid_public_merge", "scripts/cells/frigid_public_merge.py")


def cell(text):
    return dict(cell_type="code", metadata={"preserve": True}, source=text.splitlines(True),
                execution_count=7, outputs=[{"output_type": "stream", "name": "stdout", "text": "keep"}])


class FrigidPublicNotebookTest(unittest.TestCase):
    def test_build_preserves_base_and_anchor_order(self):
        original = dict(cells=[cell("COMMIT_MODE = 'fast'\n"), cell(builder.RUN + "\n"),
                              cell("other = 1\n"), cell("try:\n    " + builder.APEX + " Exception:\n    pass\n"),
                              cell("report_only = 1\n")], metadata={}, nbformat=4, nbformat_minor=5)
        with TemporaryDirectory() as td:
            base, out = Path(td, "base.ipynb"), Path(td, "new.ipynb")
            base.write_text(json.dumps(original))
            before = base.read_bytes()
            builder.build(base, out)
            self.assertEqual(base.read_bytes(), before)
            nb = json.loads(out.read_text())
        cells = nb["cells"]
        self.assertEqual(len(cells), len(original["cells"]) + 3)
        self.assertEqual(len({c["id"] for c in cells}), len(cells))
        run = next(i for i, c in enumerate(cells) if "".join(c["source"]).startswith(builder.RUN))
        apex = next(i for i, c in enumerate(cells) if builder.APEX in "".join(c["source"]))
        self.assertIn("def launch_frigid_public", "".join(cells[run - 1]["source"]))
        self.assertIn("def finish_frigid_public", "".join(cells[apex + 1]["source"]))
        existing = [cells[1], cells[3], cells[4], cells[5], cells[7]]
        for old, new in zip(original["cells"], existing):
            new = {k: v for k, v in new.items() if k != "id"}
            expected = dict(old)
            expected["source"] = [s.replace(builder.FAST, builder.SMOKE) for s in old["source"]]
            self.assertEqual(new, expected)

    def test_builder_rejects_missing_anchor_and_inplace_output(self):
        with TemporaryDirectory() as td:
            base = Path(td, "base.ipynb")
            base.write_text(json.dumps(dict(cells=[cell("COMMIT_MODE = 'fast'\n")], metadata={})))
            with self.assertRaisesRegex(ValueError, "pipeline run"):
                builder.build(base, Path(td, "out.ipynb"))
            with self.assertRaisesRegex(ValueError, "different path"):
                builder.build(base, base)

    def test_only_compatible_wheels_are_selected(self):
        with TemporaryDirectory() as td:
            Path(td, "example-1.0-py3-none-any.whl").touch()
            Path(td, "example-2.0-cp310-cp310-nonexistent_platform.whl").touch()
            Path(td, "example-0.9-py3-none-any.whl").touch()
            self.assertEqual([Path(w).name for w in launch._frigid_public_wheels(td)],
                             ["example-1.0-py3-none-any.whl"])
        compile(launch._FRIGID_PUBLIC_WATCHER, "watcher", "exec")

    def test_merge_preserves_first_and_deduplicates_connectivity(self):
        facts = {s: (s, 10, "C10H20") for s in ("a", "b", "c", "d", "e", "new")}
        facts["c_stereo"] = facts["c"]
        sub = pd.DataFrame(dict(molecule_id=["q", "r"], smiles=["a;b;c;c_stereo;d", "a;b;c;d"]))
        records = {"q": dict(status="ok", formula="C10H20", preds=[["c_stereo", 1, 0.8]]),
                   "r": dict(status="ok", formula="C10H20", preds=[["new", 2, 0.7]])}
        result, report = merge.merge_frigid_public(sub, records, facts.__getitem__)
        self.assertEqual(result.smiles.tolist(), ["a;c_stereo;b;d", "a;new;b;c;d"])
        self.assertEqual(report["moved"], 1)
        self.assertEqual(report["inserted"], 1)
        self.assertEqual(report["top1_changed"], 0)

    def test_merge_guards_similarity_formula_size_and_top_two(self):
        facts = {s: (s, 10, "C10H20") for s in ("a", "b", "new")}
        facts["big"] = ("big", 31, "C10H20")
        facts["wrong_formula"] = ("wrong", 10, "C11H22")
        sub = pd.DataFrame(dict(molecule_id=["q"], smiles=["a;b"]))
        cases = [("new", 0.69), ("new", float("nan")), ("new", 1.1), ("a", 0.9),
                 ("b", 0.9), ("big", 0.9), ("wrong_formula", 0.9)]
        for candidate, sim in cases:
            with self.subTest(candidate=candidate, similarity=sim):
                record = dict(status="ok", formula="C10H20", preds=[[candidate, 1, sim]])
                result, _ = merge.merge_frigid_public(sub, {"q": record}, facts.__getitem__)
                self.assertEqual(result.smiles.iloc[0], "a;b")
        failed = dict(status="error", preds=[["new", 1, 0.9]])
        result, _ = merge.merge_frigid_public(sub, {"q": failed}, facts.__getitem__)
        self.assertEqual(result.smiles.iloc[0], "a;b")

    def test_merge_at_rank_three_keeps_the_first_two(self):
        facts = {s: (s, 10, "C10H20") for s in ("a", "b", "c", "d", "new")}
        sub = pd.DataFrame(dict(molecule_id=["q", "r", "s"], smiles=["a;b;c;d", "a;b;c;d", "a;b"]))
        records = {"q": dict(status="ok", formula="C10H20", preds=[["new", 1, 0.8]]),
                   "r": dict(status="ok", formula="C10H20", preds=[["d", 1, 0.8]]),
                   "s": dict(status="ok", formula="C10H20", preds=[["b", 1, 0.8]])}
        result, report = merge.merge_frigid_public(sub, records, facts.__getitem__, at=3)
        self.assertEqual(result.smiles.tolist(), ["a;b;new;c;d", "a;b;d;c", "a;b"])
        self.assertEqual((report["inserted"], report["moved"], report["kept"]), (1, 1, 1))
        with self.assertRaises(ValueError):
            merge.merge_frigid_public(sub, records, facts.__getitem__, at=1)

    def test_merge_limits_full_list_to_twenty_five(self):
        candidates = [f"candidate{i}" for i in range(25)]
        sub = pd.DataFrame(dict(molecule_id=["q"], smiles=[";".join(candidates)]))
        records = {"q": dict(status="ok", formula="C10H20", preds=[["new", 1, 0.9]])}
        result, _ = merge.merge_frigid_public(sub, records, lambda s: (s, 10, "C10H20"))
        new = result.smiles.iloc[0].split(";")
        self.assertEqual(new[:2], [candidates[0], "new"])
        self.assertEqual(len(new), 25)
        self.assertNotIn(candidates[-1], new)

    def test_finish_rejects_failure_and_missing_model_confirmation(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            log, status, out = root / "run.log", root / "status.json", root / "preds.jsonl"
            log.write_text("runner failed\n")
            proc = SimpleNamespace(returncode=1, wait=lambda **kw: 1)
            state = dict(proc=proc, root=root, log=log, status=status, out=out, deadline=10**15)
            with self.assertRaisesRegex(RuntimeError, "failed with exit"):
                merge.finish_frigid_public(state)
            proc.returncode = 0
            status.write_text(json.dumps(dict(phase="finished", eligible_molecules=2, child_returncode=0)))
            with self.assertRaisesRegex(RuntimeError, "did not confirm trained model loading"):
                merge.finish_frigid_public(state)

    def test_explicit_no_eligible_preserves_existing_submission(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            sub = root / "submission.csv"
            sub.write_text("molecule_id,smiles\nq,C\n")
            before = sub.read_bytes()
            status = root / "status.json"
            status.write_text(json.dumps(dict(phase="no_eligible", eligible_molecules=0, child_returncode=0)))
            state = dict(proc=SimpleNamespace(returncode=0, wait=lambda **kw: 0), root=root,
                         log=root / "missing.log", status=status, out=root / "missing.jsonl", deadline=10**15)
            merge.finish_frigid_public(state)
            self.assertEqual(sub.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
