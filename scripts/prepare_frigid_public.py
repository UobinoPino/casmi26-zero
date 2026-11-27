"""Assemble checksummed public trained FRIGID assets for a private Kaggle dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile


ARCHIVE_MD5 = "5a663a3000664ded0cc62fc5a4ca39e0"
MIST_SHA256 = "9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195"


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(a):
    if digest(a.archive, "md5") != ARCHIVE_MD5:
        raise ValueError("Official FRIGID archive MD5 mismatch")
    custom = digest(a.mist) != MIST_SHA256
    if custom and not a.custom_encoder:
        raise ValueError("Official augmented CANOPUS MIST checkpoint SHA256 mismatch (--custom-encoder NOTE for our own)")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Extract only a named regular file, never arbitrary paths from the tarball.
    with tarfile.open(a.archive, "r:gz") as archive:
        member = archive.getmember("frigid_pretrained_checkpoints/DLM.ckpt")
        if not member.isfile():
            raise ValueError("Expected regular DLM.ckpt archive member")
        with archive.extractfile(member) as source, (out / "DLM.ckpt").open("wb") as target:
            shutil.copyfileobj(source, target, 8 * 1024 * 1024)
    shutil.copy2(a.mist, out / "mist_canopus_aug.ckpt")
    shutil.copytree(a.source / "src", out / "frigid_src", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(a.source / "LICENSE", out / "LICENSES" / "FRIGID", dirs_exist_ok=True)
    shutil.copy2(a.source / "README.md", out / "FRIGID_UPSTREAM_README.md")
    root = Path(__file__).resolve().parents[1]
    for name in ("frigid_public_runner.py", "frigid_features.py"):
        shutil.copy2(root / "cluster" / name, out / name)
    files = {}
    for path in sorted(out.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Dataset assets must contain regular files, not symlinks: {path}")
        if path.is_file() and path.name not in {"frigid_public_manifest.json", "dataset-metadata.json"}:
            files[path.relative_to(out).as_posix()] = {"bytes": path.stat().st_size, "sha256": digest(path)}
    sources = [
        dict(name="FRIGID trained decoder", url="https://zenodo.org/records/23543494",
             file="frigid_pretrained_checkpoints.tar.gz", md5=ARCHIVE_MD5, license="Apache-2.0"),
        dict(name="MIST CANOPUS 2M augmented encoder", url="https://zenodo.org/records/23303289",
             file="mist_canopus_aug.ckpt", sha256=MIST_SHA256, license="MIT"),
        dict(name="FRIGID inference source", url="https://github.com/coleygroup/FRIGID/tree/5adba44",
             revision="5adba44", license="Apache-2.0 with upstream third-party notices"),
        dict(name="SAFE tokenizer", url="https://huggingface.co/datamol-io/safe-gpt",
             revision="3d5fa0988383e898d5ac5db7cd52bf715bc37061", license="Apache-2.0"),
    ]
    manifest = dict(kind="trained-public", version=1, sources=sources, files=files,
                    inference=dict(encoder="MIST CANOPUS 2M augmented EMA", decoder="FRIGID-base EMA",
                                   fingerprint="Morgan radius 2, 4096 bits, no chirality", threshold=a.threshold,
                                   custom_encoder=custom, encoder_note=a.custom_encoder if custom else "",
                                   formula_source="pipeline rank-1 estimated neutral formula",
                                   refinement="none; no ICEBERG models bundled",
                                   length="upstream unconditional fallback range 20..99"))
    (out / "frigid_public_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    metadata = dict(id=a.dataset_id, title="CASMI26 FRIGID with our fine-tuned MIST encoder" if custom else "CASMI26 public trained FRIGID assets",
                    licenses=[{"name": "other"}], description=(
                        "Public trained FRIGID decoder and revised MIST CANOPUS 2M augmented encoder, "
                        "with official inference source, tokenizer and Python 3.12 offline dependencies. "
                        "See frigid_public_manifest.json and upstream license notices for provenance. "
                        "No competition answer structures or labels are included."))
    (out / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(files=len(files), bytes=sum(x["bytes"] for x in files.values()),
                          decoder=files["DLM.ckpt"], encoder=files["mist_canopus_aug.ckpt"])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--mist", required=True, type=Path)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--custom-encoder", default="", help="a note on our own encoder (how it was trained): accepts a checkpoint that is not the release")
    p.add_argument("--threshold", type=float, default=0.187, help="probability at which a fingerprint bit is on")
    p.add_argument("--dataset-id", default="robertomanea/casmi26-frigid-public")
    prepare(p.parse_args())
