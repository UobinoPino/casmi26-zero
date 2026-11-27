"""Budget handling follows upstream's variable-length decoded SMILES output."""
from contextlib import nullcontext
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location("frigid_public_runner", Path(__file__).parents[1] / "cluster/frigid_public_runner.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class Sampler:
    def __init__(self, returns):
        self.returns, self.requests = iter(returns), []

    def unified_conditioned_generation(self, **kwargs):
        self.requests.append(kwargs["num_samples"])
        return next(self.returns)


class FrigidPublicRunnerTest(unittest.TestCase):
    def generate(self, sampler, **kwargs):
        def rank(collected, formula, bits):
            return ([["valid", len(collected), 0.8]] if collected else []), len(collected)
        with patch.dict("sys.modules", {"torch": SimpleNamespace(inference_mode=nullcontext)}), \
                patch.object(runner, "rank_generated", side_effect=rank):
            return runner.generate(sampler, None, "C2H6O", deadline=10**15, **kwargs)

    def test_failed_decodes_consume_attempt_budget(self):
        sampler = Sampler([[], ["valid"], []])
        predictions, stats = self.generate(sampler, attempts=5, batch_size=2)
        self.assertEqual(sampler.requests, [2, 2, 1])
        self.assertEqual(stats, dict(generated=5, decoded=1, valid=1, unique_formula_matches=1))
        self.assertEqual(len(predictions), 1)

    def test_all_empty_decodes_stop_at_attempt_limit(self):
        sampler = Sampler([[], [], []])
        predictions, stats = self.generate(sampler, attempts=6, batch_size=2)
        self.assertEqual(sampler.requests, [2, 2, 2])
        self.assertEqual(predictions, [])
        self.assertEqual(stats["generated"], 6)
        self.assertEqual(stats["decoded"], 0)

    def test_success_can_stop_after_minimum_matches(self):
        sampler = Sampler([["valid"]])
        _, stats = self.generate(sampler, attempts=128, batch_size=8, minimum=1)
        self.assertEqual(sampler.requests, [8])
        self.assertEqual(stats["generated"], 8)

    def test_impossible_more_decodes_than_requested_is_rejected(self):
        sampler = Sampler([["valid", "extra"]])
        with self.assertRaisesRegex(RuntimeError, "invalid decoded-sample"):
            self.generate(sampler, attempts=1, batch_size=1)


if __name__ == "__main__":
    unittest.main()
