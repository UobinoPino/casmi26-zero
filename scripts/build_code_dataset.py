"""Build the casmi26 wheel and copy it into kaggle/code-dataset/, replacing older wheels.

uv run python scripts/build_code_dataset.py
"""

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
OUT = ROOT / "kaggle" / "code-dataset"

# Build into dist/ (uv drops a catch-all .gitignore into its output folder), then copy the wheel.
shutil.rmtree(DIST, ignore_errors=True)
subprocess.run(["uv", "build", "--wheel", "--out-dir", str(DIST)], cwd=ROOT, check=True)
for old in OUT.glob("*.whl"):
    old.unlink()
for wheel in DIST.glob("*.whl"):
    shutil.copy2(wheel, OUT / wheel.name)
# Fingerprint of the visible test file: the submission kernel runs only a quick smoke test when
# it sees this exact file (the unscored save-version run) and the full pipeline on anything else.
test = ROOT / "data" / "test.parquet"
if test.exists():
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from casmi26.data import test_fingerprint

    (OUT / "visible_test.sha").write_text(test_fingerprint(test) + "\n")
print("\n".join(sorted(p.name for p in OUT.glob("*"))))
