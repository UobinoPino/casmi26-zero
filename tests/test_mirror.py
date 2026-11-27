"""mirror: listing parse, manifest hashes, reuse only on a matching hash (or size for big files)."""

import hashlib

from casmi26 import mirror

LISTING = """Next Page Token = abc
name,size,creationDate
casmi26-glacier/ckpt/glacier.pt,11,2026-10-20 17:24:47
README.md,5,2026-10-20 17:24:39
"""


def test_parse_listing():
    rows, token = mirror.parse_listing(LISTING)
    assert token == "abc" and rows == [("casmi26-glacier/ckpt/glacier.pt", 11), ("README.md", 5)]
    assert mirror.parse_listing("name,size,creationDate\nx.npy,3,d\n") == ([("x.npy", 3)], None)


def test_manifest_hashes_any_layout():
    h = "a" * 64
    m = {"files": [{"path": "f/a.pt", "sha256": h}], "map": {"b/c.npy": h}, "other": {"name": "n", "x": 1}}
    assert mirror.manifest_hashes(m) == {"f/a.pt": h, "b/c.npy": h}


def test_reuse_needs_a_matching_hash(tmp_path):
    old = tmp_path / "old" / "datasets" / "ahmed" / "casmi26-glacier" / "ckpt"
    old.mkdir(parents=True)
    f = old / "glacier.pt"
    f.write_bytes(b"hello world")
    idx = mirror.old_index(tmp_path / "old")
    good = hashlib.sha256(b"hello world").hexdigest()
    rel = "casmi26-glacier/ckpt/glacier.pt"
    assert mirror.find_reusable(rel, 11, idx, {rel: good}, big=10**9) == (f, "hash")
    assert mirror.find_reusable(rel, 11, idx, {rel: "b" * 64}, big=10**9) == (None, "hash differs")
    assert mirror.find_reusable(rel, 11, idx, {}, big=10**9) == (None, "no hash")
    assert mirror.find_reusable(rel, 11, idx, {}, big=5) == (f, "size only")
    assert mirror.find_reusable(rel, 12, idx, {}, big=5) == (None, "absent")
