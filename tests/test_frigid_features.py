"""Bounds and spectrum selection for the label-free FRIGID/MIST bridge."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd


spec = importlib.util.spec_from_file_location("frigid_features", Path(__file__).parents[1] / "cluster/frigid_features.py")
ff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ff)


def spectrum(adduct="[M+H]+", mode="positive", mz=(20.0, 30.0)):
    return dict(molecule_id="q", adduct=adduct, ionization_mode=mode, precursor_mz=47.049,
                ms2_mzs=np.array(mz), ms2_normalized_intensities=np.ones(len(mz)), instrument_type="timsTOF")


class FakePeakFormula:
    def __init__(self, **kwargs):
        self.spec_name_to_subform_file = {}

    def featurize(self, s, train_mode=False):
        assert not train_mode
        assert s.get_instrument() == "Bruker Q-ToF (LCMS)"
        return dict(peak_type=np.array([0, 3]), name=s.get_spec_name())

    @staticmethod
    def collate_fn(features):
        return {"names": [f["name"] for f in features]}


class FrigidFeaturesTest(unittest.TestCase):
    def test_formula_budget_counts_hydrogen_subsets_and_heavy_atoms(self):
        b = ff.formula_budget("C2H6O")
        self.assertIsNone(b["reason"])
        self.assertEqual(b["heavy_atoms"], 3)
        self.assertEqual(b["subformula_count"], 42)
        self.assertEqual(ff.formula_budget("C31H64")["reason"], "heavy_atom_limit")
        self.assertEqual(ff.formula_budget("C5H10N5O5S5P5F5")["reason"], "subformula_limit")

    def test_invalid_or_unsupported_formulas(self):
        for formula in ("", "C2H6O+", "C2H6O.Cl", "C0H6", "CH3COOH", None):
            with self.subTest(formula=formula):
                self.assertEqual(ff.formula_budget(formula)["reason"], "invalid_formula")
        self.assertEqual(ff.formula_budget("C2H6Xe")["reason"], "unsupported_element")

    def test_formula_limit_rejects_before_loading_model_dependencies(self):
        with patch.object(ff, "_mist_dependencies", side_effect=AssertionError("must not import")):
            for formula, reason in (("C31H64", "heavy_atom_limit"),
                                    ("C5H10N5O5S5P5F5", "subformula_limit")):
                batch, report = ff.mist_feature_batch(pd.DataFrame([spectrum()]), formula)
                self.assertIsNone(batch)
                self.assertEqual(report["reason"], reason)

    def test_supported_groups_and_row_limit(self):
        calls = []

        def process(meta, tuples, **kwargs):
            self.assertEqual(kwargs["max_peaks"], 60)
            calls.append((meta, tuples))
            return np.vstack([s for _, s in tuples])[:60]

        def assign(formula, peaks, ion, **kwargs):
            self.assertEqual(formula, "C2H6O")
            self.assertEqual(kwargs["mass_diff_thresh"], 15)
            return dict(cand_form=formula, cand_ion=ion,
                        output_tbl=dict(formula=["CH4"], ms2_inten=[1.0], ions=[ion]))

        dep = SimpleNamespace(np=np, PeakFormula=FakePeakFormula, process_spec_file=process,
                              assign_subforms=assign, utils=SimpleNamespace(
                                  VALID_ELEMENTS=ff.MIST_ELEMENTS, ION_LST=["[M+H]+", "[M+H3N+H]+"],
                                  ion_remap={"[M+NH4]+": "[M+H3N+H]+"}))
        data = pd.DataFrame([spectrum("[M-H]-", "negative"), spectrum("[M+Ca]+"),
                             spectrum(), spectrum(), spectrum("[M+NH4]+"), spectrum()])
        with patch.object(ff, "_mist_dependencies", return_value=dep):
            batch, report = ff.mist_feature_batch(data, "C2H6O", max_spectra=3)
        self.assertEqual(batch["names"], ["q|[M+H]+", "q|[M+H3N+H]+"])
        self.assertEqual(report["used_spectra"], 3)
        self.assertEqual(report["skipped"], dict(negative_mode=1, unsupported_adduct=1, spectra_limit=1))
        self.assertEqual([len(tuples) for _, tuples in calls], [2, 1])
        self.assertEqual(report["status"], "ok")

        # Negative/unsupported/empty rows cannot become a CLS-only prediction.
        calls.clear()
        data = pd.DataFrame([spectrum("[M-H]-", "negative"), spectrum("[M+Ca]+"), spectrum(mz=())])
        with patch.object(ff, "_mist_dependencies", return_value=dep):
            batch, report = ff.mist_feature_batch(data, "C2H6O")
        self.assertIsNone(batch)
        self.assertEqual(report["reason"], "no_supported_spectra")
        self.assertEqual(report["skipped"]["empty_spectrum"], 1)
        self.assertEqual(calls, [])

        dep.assign_subforms = lambda *a, **kw: {"output_tbl": None}
        with patch.object(ff, "_mist_dependencies", return_value=dep):
            batch, report = ff.mist_feature_batch(pd.DataFrame([spectrum()]), "C2H6O")
        self.assertIsNone(batch)
        self.assertEqual(report["reason"], "no_assigned_fragments")
        self.assertEqual(report["skipped"]["no_assigned_fragments"], 1)

    def test_mixed_molecules_rejected(self):
        data = pd.DataFrame([spectrum(), {**spectrum(), "molecule_id": "other"}])
        with self.assertRaisesRegex(ValueError, "exactly one molecule"):
            ff.mist_feature_batch(data, "C2H6O")

    def test_official_featurizer_when_dependencies_are_available(self):
        try:
            dep = ff._mist_dependencies()
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional upstream package/dependency unavailable: {exc.name}")
        # Ethanol-derived neutral fragment masses plus the actual upstream H+ mass.
        mz = [dep.utils.formula_mass(form) + dep.utils.ion_to_mass["[M+H]+"]
              for form in ("CH2O", "C2H4", "C2H6O")]
        batch, report = ff.mist_feature_batch(pd.DataFrame([spectrum(mz=mz)]), "C2H6O")
        self.assertEqual(report["status"], "ok")
        self.assertEqual(batch["form_vec"].shape[0], 1)
        self.assertEqual(batch["form_vec"].shape[-1], 18)
        self.assertEqual(int((batch["types"] == 3).sum()), 1)
        self.assertLessEqual(int(batch["num_peaks"][0]), 11)
        self.assertEqual(batch["form_vec"].device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
