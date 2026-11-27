"""Download wheels that Kaggle's image lacks into kaggle/wheels/, built for Kaggle's Python.

uv run python scripts/download_wheels.py               # Python version from .python-version
uv run python scripts/download_wheels.py --python 3.11 # if Kaggle runs another version
"""

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["rdkit==2026.3.3"]  # add more pins here when the submission needs them


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", default=(ROOT / ".python-version").read_text().strip())
    args = parser.parse_args()
    out = ROOT / "kaggle" / "wheels"
    cmd = [
        "uvx",
        "--from",
        "pip",
        "pip",
        "download",
        *PACKAGES,
        "--no-deps",
        "--only-binary=:all:",
        "--python-version",
        args.python,
        "--platform",
        "manylinux_2_28_x86_64",
        "--platform",
        "manylinux_2_17_x86_64",
        "-d",
        str(out),
    ]
    subprocess.run(cmd, check=True)
    print("\n".join(sorted(p.name for p in out.glob("*.whl"))))


if __name__ == "__main__":
    main()
