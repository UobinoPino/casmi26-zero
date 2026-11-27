"""Exercise dependency setup without a Kaggle session or installing any wheels."""
import ast
import glob
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from packaging.tags import Tag


NOTEBOOK = Path(__file__).resolve().parents[1] / "experiments/kaggle/nb/kp.ipynb"
CP310 = "/input/rdkit-2026.3.3-cp310-cp310-manylinux_2_28_x86_64.whl"
CP312 = "/input/rdkit-2026.3.3-cp312-cp312-manylinux_2_28_x86_64.whl"
XGB = "/input/xgboost_cpu-2.1.4-py3-none-manylinux2014_x86_64.whl"
TAGS = [Tag("cp312", "cp312", "manylinux_2_28_x86_64"),
        Tag("cp310", "abi3", "manylinux_2_28_x86_64"),
        Tag("py3", "none", "manylinux2014_x86_64")]


def bootstrap_source():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    source = next("".join(c["source"]) for c in nb["cells"]
                  if c["cell_type"] == "code" and "def pip_install(" in "".join(c["source"]))
    return source[source.index("def pip_install("):
                  source.index("cmd = [sys.executable, '/kaggle/working/kpcode/kp_kaggle.py'")]


class BootstrapTests(unittest.TestCase):
    def namespace(self, runner=None):
        return dict(os=os, glob=glob, subprocess=SimpleNamespace(run=runner),
                    sys=SimpleNamespace(executable="test-python", version="3.12.0"), ds="/input")

    def functions(self):
        nodes = [n for n in ast.parse(bootstrap_source()).body if isinstance(n, ast.FunctionDef)]
        ns = self.namespace()
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(NOTEBOOK), "exec"), ns)
        return ns

    def test_selects_cp312_instead_of_first_cp310(self):
        ns = self.functions()
        with patch("packaging.tags.sys_tags", return_value=iter(TAGS)):
            self.assertEqual(ns["compatible_wheels"]([CP310, CP312]), [CP312])

    def test_accepts_compatible_abi3_but_rejects_wrong_platform(self):
        ns = self.functions()
        abi3 = "/input/rdkit-2026.3.3-cp310-abi3-manylinux_2_28_x86_64.whl"
        windows = "/input/rdkit-2026.3.3-cp312-cp312-win_amd64.whl"
        with patch("packaging.tags.sys_tags", return_value=iter(TAGS)):
            self.assertEqual(ns["compatible_wheels"]([abi3, windows, "not-a-wheel"]), [abi3])

    def test_pip_failure_includes_original_error(self):
        ns = self.functions()
        ns["subprocess"].run = lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 1, stdout="pip output", stderr="unsupported wheel")
        with self.assertRaisesRegex(RuntimeError, "unsupported wheel"):
            ns["pip_install"](CP310, target="/target")

    def run_bootstrap(self, rdkit_wheels, *, base_ready=False, native_error=None):
        calls = []
        probes = 0

        def run(cmd, **kwargs):
            nonlocal probes
            calls.append((cmd, kwargs))
            if "-c" in cmd:
                probes += 1
                if probes == 1 and not base_ready:
                    return subprocess.CompletedProcess(cmd, 1, "", "No module named rdkit")
                if native_error:
                    return subprocess.CompletedProcess(cmd, 1, "", native_error)
                return subprocess.CompletedProcess(cmd, 0, "RDKit ready 2026.03.3\n", "")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        ns = self.namespace(run)
        ns["glob"] = SimpleNamespace(glob=lambda pattern, **kwargs:
                                      rdkit_wheels if "rdkit" in pattern else [XGB])
        with patch("packaging.tags.sys_tags", side_effect=lambda: iter(TAGS)):
            exec(compile(bootstrap_source(), str(NOTEBOOK), "exec"), ns)
        return calls

    def test_installs_compatible_wheel_and_probes_child_environment(self):
        calls = self.run_bootstrap([CP310, CP312])
        installs = [cmd for cmd, _ in calls if "-m" in cmd]
        self.assertEqual([cmd[-1] for cmd in installs], [CP312, XGB])
        probes = [(cmd, kw) for cmd, kw in calls if "-c" in cmd]
        self.assertEqual(len(probes), 2)
        for cmd, kw in probes:
            self.assertEqual(cmd[0], "test-python")
            self.assertTrue(kw["env"]["PYTHONPATH"].startswith("/kaggle/working/kprdkit:"))

    def test_correct_system_rdkit_needs_no_reinstall(self):
        calls = self.run_bootstrap([], base_ready=True)
        self.assertEqual([cmd[-1] for cmd, _ in calls if "-m" in cmd], [XGB])

    def test_missing_compatible_wheel_stops_before_inference(self):
        with self.assertRaisesRegex(RuntimeError, "No compatible RDKit.*Python 3.12"):
            self.run_bootstrap([CP310])

    def test_broken_native_extensions_stop_after_install(self):
        with self.assertRaisesRegex(RuntimeError, "RDKit preflight failed"):
            self.run_bootstrap([CP312], native_error="native extension failed")


if __name__ == "__main__":
    unittest.main()
