"""The 0.509 notebook with our fingerprint model as a further voice of the PubChem channel and / or of the virtual tier (FP4).

Changes to a copy of the base notebook (experiments/kaggle/nb/base_0509s.ipynb); 1 only with --channel 1, 3 only with --tier 1:
  1. the pinned pipeline (the 59-cell notebook inside the compressed sources cell): a block of lines is put in its
     PubChem cell, before the channel's two files are written. The lines edit the channel's source texts (CORE's
     V17_PATCH and RUNNER) by exact replacement, each anchor asserted to occur once, and only when the environment
     variable CASMI_FP4_Z is set: without it the pipeline is the published one, byte for byte in what it executes.
     The pinned hash (FROZEN_SHA256) is recomputed and the sources cell compressed again.
  2. scripts/cells/fp4_voice.py is put before the run cell: it predicts with our models, sets CASMI_FP4_Z / _W / _N1
     (channel) and CASMI_FP4_TZ / _TW (tier) and checks afterwards that the voice entered the lists.
  3. the virtual-tier cell (the notebook's own cell with _VT_FILES, not part of the pinned pipeline): its vt_core.py and
     vt_runner.py are edited by exact replacement. Every derivative of the mass window gets our model's score as well;
     the tier's fingerprint score becomes z(public three models) + TW * z(ours), both z over the window, for the
     candidates and for the pipeline's own answers alike, so the tier's merge rule compares like with like. The edits
     act only when CASMI_FP4_TZ is set. A line at the end of the cell stops the notebook when the tier ran without us.
What the edited channel and tier do: scripts/cells/fp4_voice.py, top comment.

  uv run python scripts/nb_fp4.py --base experiments/kaggle/nb/base_0509s.ipynb --out /tmp/x.ipynb --w 0.5 --n1 1000
  uv run python scripts/nb_fp4.py --base ... --channel 0 --tier 1 --tw 0.5      the tier alone (the pinned pipeline untouched)
  uv run python scripts/nb_fp4.py --base ... --dump DIR     also writes the edited files (probe_core2.py, pc_runner.py, vt_core.py, vt_runner.py)
"""
import argparse
import base64
import hashlib
import json
import os
import re
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
WRITE_LINE = "open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH)\n"
RUN_CELL = "BUNDLE = materialise_sources()"

# ---------------------------------------------------------------------------------------- the channel's edits
HEAD = '''

# ---- FP4 (ours): a fourth fingerprint model. Its logits are read once here; the forked workers inherit them.
_FP4, _FP4_W, _FP4_N1 = {}, float(os.environ.get('CASMI_FP4_W', '0.5')), int(os.environ.get('CASMI_FP4_N1', '0'))
if os.environ.get('CASMI_FP4_Z'):
    _fp4d = np.load(os.environ['CASMI_FP4_Z'], allow_pickle=False)
    _FP4 = {str(m): v for m, v in zip(_fp4d['mids'].tolist(), _fp4d['Z'].astype(np.float32))}
    del _fp4d
'''

V17_EDITS = [
    # our logits for this molecule (None: the public order, untouched)
    ("    smis, window_priors = _window_bundle(float(target))\n",
     "    smis, window_priors = _window_bundle(float(target))\n"
     "    _z2 = _FP4.get(str(mid)); fz2 = []; _base1 = None\n"),
    # shortlist: the public models' own (kept as the reference set) + our first _FP4_N1 by the same partial score
    ("        top1 = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])\n",
     "        top1 = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])\n"
     "    if _z2 is not None and _FP4_N1 > 0:\n"
     "        _base1 = set(int(i) for i in top1)\n"
     "        _s2 = E @ _z2[_W['sel_e']].astype(np.float32); _s2[~ok] = -np.inf\n"
     "        _k2 = min(_FP4_N1, int(ok.sum()))\n"
     "        top1 = np.union1d(top1, np.argpartition(-_s2, _k2 - 1)[:_k2])\n"),
    ("        fz.append(float(fp[bits].astype(np.float32) @ z)); idx.append(int(i))\n",
     "        _f = fp[bits].astype(np.float32); fz.append(float(_f @ z)); idx.append(int(i))\n"
     "        if _z2 is not None:\n"
     "            fz2.append(float(_f @ _z2))\n"),
    ("    fz = np.asarray(fz, np.float64); idx = np.asarray(idx)\n",
     "    fz = np.asarray(fz, np.float64); idx = np.asarray(idx)\n"
     "    _inb = np.array([int(i) in _base1 for i in idx], bool) if _base1 is not None else np.ones(len(idx), bool)\n"
     "    if not _inb.any():\n"
     "        _inb[:] = True\n"),
    # the gate quantity stays the public models' best structure of their own shortlist
    ("        k = key(j)\n"
     "        if k is not None and k not in _W['pool_keys']:\n"
     "            diag['fz_top'] = float(fz[j]); break\n",
     "        if not _inb[j]:\n"
     "            continue\n"
     "        k = key(j)\n"
     "        if k is not None and k not in _W['pool_keys']:\n"
     "            diag['fz_top'] = float(fz[j]); break\n"),
    # the order: z(public) + w * z(ours), back on the public score's scale (mean and spread of the reference set)
    ("    zf = (fz - fz.mean()) / (fz.std() + 1e-9)\n",
     "    zf = (fz - fz[_inb].mean()) / (fz[_inb].std() + 1e-9)\n"
     "    _zf0 = zf\n"
     "    if _z2 is not None:\n"
     "        try:\n"
     "            _f2 = np.asarray(fz2, np.float64)\n"
     "            assert len(_f2) == len(fz)\n"
     "            _z2f = (_f2 - _f2[_inb].mean()) / (_f2[_inb].std() + 1e-9)\n"
     "            _mix = zf + _FP4_W * _z2f\n"
     "            _zm = (_mix - _mix[_inb].mean()) / (_mix[_inb].std() + 1e-9)\n"
     "            assert np.isfinite(_zm).all()\n"
     "            diag['fp4'] = dict(n=int(len(idx)), added=int((~_inb).sum()),\n"
     "                               corr=float(np.corrcoef(zf, _z2f)[0, 1]) if len(idx) > 2 and zf.std() > 0 and _z2f.std() > 0 else 0.0)\n"
     "            zf = _zm\n"
     "        except Exception as _e:\n"
     "            zf = _zf0; diag['fp4'] = dict(error=repr(_e))\n"),
    # audit: structures of the list that only our shortlist brought, and whether the first one changed
    ("    diag['n_listed'] = len(out)\n",
     "    diag['n_listed'] = len(out)\n"
     "    if isinstance(diag.get('fp4'), dict) and 'corr' in diag['fp4']:\n"
     "        try:\n"
     "            _newk = {keyc[j] for j in keyc if not _inb[j]} - {keyc[j] for j in keyc if _inb[j]}\n"
     "            diag['fp4']['new_in_list'] = int(sum(k in _newk for k in out_k))\n"
     "            _top0 = None\n"
     "            for j in np.argsort(-(_zf0 + _lam * pop[idx]), kind='stable'):\n"
     "                if not _inb[j]:\n"
     "                    continue\n"
     "                k = key(j)\n"
     "                if k is not None and k not in _W['pool_keys']:\n"
     "                    _top0 = k; break\n"
     "            diag['fp4']['same_top'] = bool(out_k) and _top0 == out_k[0]\n"
     "        except Exception as _e:\n"
     "            diag['fp4']['audit_error'] = repr(_e)\n"),
]

RUNNER_EDITS = [
    ("    assert bank.nbits == nbits, (bank.nbits, nbits)\n",
     "    assert bank.nbits == nbits, (bank.nbits, nbits)\n"
     "    _FP4A = {}\n"
     "    assert pc._FP4 and all(len(v) == nbits for v in pc._FP4.values()), 'FP4 logits do not fit the fingerprint bits'\n"
     "    print('FP4 voice:', len(pc._FP4), 'molecules, weight', pc._FP4_W, 'extra shortlist', pc._FP4_N1, flush=True)\n"),
    ("            res[mid] = dict(pc=smis,",
     "            _FP4A[str(mid)] = d.get('fp4')\n"
     "            res[mid] = dict(pc=smis,"),
    ("    json.dump(res, open(OUT, 'w'))\n",
     "    json.dump(_FP4A, open(os.path.join(os.path.dirname(os.path.abspath(OUT)), 'fp4_audit.json'), 'w'))\n"
     "    print('FP4 applied', sum(isinstance(v, dict) and 'corr' in v for v in _FP4A.values()), 'of', len(_FP4A), flush=True)\n"
     "    json.dump(res, open(OUT, 'w'))\n"),
]

# ------------------------------------------------------------------------------------------ the tier's edits
VT_CORE_EDITS = [
    # our logits ride in the task tuple, after the anchors (None: the published score, untouched)
    ("    mid, target, z, tower = task[:4]\n",
     "    mid, target, z, tower = task[:4]\n"
     "    z2 = task[5] if len(task) > 5 else None; _mx = None   # FP4 (ours): a fourth fingerprint model\n"),
    ("        fz = np.full(n, -np.inf); W = _W.get('npl')",
     "        fz = np.full(n, -np.inf); fq = np.full(n, -np.inf); W = _W.get('npl')"),
    ("                fb = fp[bits]; fz[i] = float(fb.astype(np.float32) @ z)\n",
     "                fb = fp[bits]; fz[i] = float(fb.astype(np.float32) @ z)\n"
     "                if z2 is not None:\n"
     "                    fq[i] = float(fb.astype(np.float32) @ z2)\n"),
    # the window's score: z(public) + w * z(ours); its own mean and spread become the record's fz_mean / fz_sd
    ("        out['fz_mean'] = mu; out['fz_sd'] = sd\n",
     "        if z2 is not None and ok.sum() >= 5:\n"
     "            try:\n"
     "                _w2 = float(os.environ.get('CASMI_FP4_TW', '0.5'))\n"
     "                _m2 = float(fq[ok].mean()); _s2 = float(fq[ok].std()) or 1.0\n"
     "                _a = (fz[ok] - mu) / sd; _b = (fq[ok] - _m2) / _s2\n"
     "                _mixed = np.full(n, -np.inf); _mixed[ok] = _a + _w2 * _b\n"
     "                assert np.isfinite(_mixed[ok]).all()\n"
     "                _mu = float(_mixed[ok].mean()); _sd = float(_mixed[ok].std()) or 1.0\n"
     "                out['fp4'] = dict(w=_w2, corr=float(np.corrcoef(_a, _b)[0, 1]) if _a.std() > 0 and _b.std() > 0 else 0.0)\n"
     "                _fz0 = fz; _mx = (mu, sd, _m2, _s2, _w2); fz, mu, sd = _mixed, _mu, _sd\n"
     "            except Exception as _e:\n"
     "                _mx = None; out['fp4'] = dict(error=repr(_e))\n"
     "        out['fz_mean'] = mu; out['fz_sd'] = sd\n"),
    # audit: did the first structure of the window change, how many of the first 25 stayed
    ("        s = np.where(ok, (fz - mu) / sd + prior, -np.inf)\n",
     "        s = np.where(ok, (fz - mu) / sd + prior, -np.inf)\n"
     "        if _mx is not None:\n"
     "            _s0 = np.where(ok, (_fz0 - _mx[0]) / _mx[1] + prior, -np.inf)\n"
     "            _t0 = np.argsort(-_s0, kind='stable')[:25]; _t1 = np.argsort(-s, kind='stable')[:25]\n"
     "            out['fp4'].update(same_top=bool(_t0[0] == _t1[0]), top25_kept=int(len(set(_t0.tolist()) & set(_t1.tolist()))))\n"),
    # the pipeline's own answers on the same scale, so the merge rule compares like with like
    ("        out['tower_fz'].append(float(fp[bits].astype(np.float32) @ z) if fp is not None else None)\n",
     "        if fp is not None and _mx is not None:\n"
     "            _f = fp[bits].astype(np.float32)\n"
     "            out['tower_fz'].append(float((float(_f @ z) - _mx[0]) / _mx[1] + _mx[4] * (float(_f @ z2) - _mx[2]) / _mx[3]))\n"
     "        else:\n"
     "            out['tower_fz'].append(float(fp[bits].astype(np.float32) @ z) if fp is not None else None)\n"),
]

VT_RUNNER_EDITS = [
    ("    assert bank.nbits == nbits, (bank.nbits, nbits)\n",
     "    assert bank.nbits == nbits, (bank.nbits, nbits)\n"
     "    _FP4T = {}\n"
     "    if os.environ.get('CASMI_FP4_TZ'):           # FP4 (ours): our model's logits, one vector per molecule\n"
     "        _d = np.load(os.environ['CASMI_FP4_TZ'], allow_pickle=False)\n"
     "        _FP4T = {str(m): v for m, v in zip(_d['mids'].tolist(), _d['Z'].astype(np.float32))}\n"
     "        assert _FP4T and all(len(v) == nbits for v in _FP4T.values()), 'FP4 logits do not fit the fingerprint bits'\n"
     "        print('FP4 tier voice:', len(_FP4T), 'molecules, weight', os.environ.get('CASMI_FP4_TW'), flush=True)\n"),
    ("        tasks.append((mid, target, z, TOWER.get(str(mid), []), ANCH.get(str(mid))))\n",
     "        tasks.append((mid, target, z, TOWER.get(str(mid), []), ANCH.get(str(mid)), _FP4T.get(str(mid))))\n"),
    ("    json.dump(res, open(OUT, 'w'))\n",
     "    if _FP4T:\n"
     "        print('FP4 tier applied', sum(1 for d in res.values() if 'corr' in (d.get('fp4') or {})), 'of', len(res), flush=True)\n"
     "    json.dump(res, open(OUT, 'w'))\n"),
]

VT_TAIL = ("\n# ---- FP4 (ours, scripts/nb_fp4.py): the tier was asked to use our fingerprint model as well. A tier that failed, or ran\n"
           "# without it, stops the notebook here, in the commit run and in the scoring run alike (no silent copy of the base).\n"
           "if globals().get('FP4_TIER'):\n"
           "    assert os.environ.get('CASMI_FP4_TZ'), 'FP4: our prediction did not run before the tier'\n"
           "    FP4_TIER_AUDIT = _fp4_tier_audit('/kaggle/working')\n")
VT_FILES_RE = re.compile(r"^_VT_FILES = (\{.*\})$", flags=re.M)


def tier_files(cell_src):
    m = VT_FILES_RE.findall(cell_src)
    assert len(m) == 1, f"expected one _VT_FILES line, found {len(m)}"
    d = json.loads(m[0].replace("'", '"'))
    assert set(d) >= {"vt_core.py", "vt_runner.py"}, sorted(d)
    return m[0], {k: base64.b64decode(v).decode("utf-8") for k, v in d.items()}


def apply_tier_edits(core, runner):
    for old, new in VT_CORE_EDITS:
        core = sub(core, old, new, "vt_core.py")
    for old, new in VT_RUNNER_EDITS:
        runner = sub(runner, old, new, "vt_runner.py")
    return core, runner


def patch_tier(nb):
    """The notebook's virtual-tier cell with our voice in vt_core.py / vt_runner.py and the audit line at its end."""
    hit = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and VT_FILES_RE.search("".join(c["source"]))]
    assert len(hit) == 1, f"expected one virtual-tier cell, found {hit}"
    src = "".join(nb["cells"][hit[0]]["source"])
    assert "CASMI_FP4_TZ" not in src and src.rstrip().endswith("the pipeline submission is kept', flush=True)"), src[-200:]
    lit, files = tier_files(src)
    core0, runner0 = files["vt_core.py"], files["vt_runner.py"]
    assert "import os" in core0 and "import os" in runner0
    core, runner = apply_tier_edits(core0, runner0)
    compile(core, "vt_core.py", "exec"); compile(runner, "vt_runner.py", "exec")
    files["vt_core.py"], files["vt_runner.py"] = core, runner
    new_lit = "{" + ", ".join(f"'{k}': '{base64.b64encode(v.encode('utf-8')).decode()}'" for k, v in files.items()) + "}"
    new_src = sub(src, "_VT_FILES = " + lit + "\n", "_VT_FILES = " + new_lit + "\n", "tier cell").rstrip("\n") + "\n" + VT_TAIL
    compile(new_src, "tier_cell", "exec")
    _, back = tier_files(new_src)
    assert back == files
    nb["cells"][hit[0]]["source"] = new_src.splitlines(True)
    return hit[0], (core, runner, core0, runner0)


def sub(text, old, new, what):
    n = text.count(old)
    assert n == 1, f"FP4 anchor in {what} must occur once, found {n}: {old[:70]!r}"
    return text.replace(old, new)


def apply_edits(core, v17, runner):
    """The channel's texts with the voice: (probe_core2.py, pc_runner.py)."""
    for old, new in V17_EDITS:
        v17 = sub(v17, old, new, "V17_PATCH")
    for old, new in RUNNER_EDITS:
        runner = sub(runner, old, new, "RUNNER")
    return core + HEAD + v17, runner


def block():
    """The lines put in the pinned PubChem cell: the same edits, done at run time on the cell's own strings."""
    out = ["# ---- FP4 (ours, scripts/nb_fp4.py): our fingerprint model as a fourth voice in the order of the PubChem-only\n",
           "# candidates. Acts only when CASMI_FP4_Z names the logits file; every anchor must occur exactly once.\n",
           "if os.environ.get('CASMI_FP4_Z'):\n",
           "    def _fp4_sub(text, old, new):\n",
           "        assert text.count(old) == 1, ('FP4 anchor', old[:70], text.count(old))\n",
           "        return text.replace(old, new)\n"]
    for old, new in V17_EDITS:
        out.append(f"    V17_PATCH = _fp4_sub(V17_PATCH, {old!r}, {new!r})\n")
    out.append(f"    V17_PATCH = {HEAD!r} + V17_PATCH\n")
    for old, new in RUNNER_EDITS:
        out.append(f"    RUNNER = _fp4_sub(RUNNER, {old!r}, {new!r})\n")
    out.append("    print('FP4 voice in the PubChem channel: weight', os.environ.get('CASMI_FP4_W'), 'extra shortlist', os.environ.get('CASMI_FP4_N1'), flush=True)\n")
    return out


# ------------------------------------------------------------------------------------------ the notebook
B64 = re.compile(r"b64decode\('([A-Za-z0-9+/=]{1000,})'\)")


def sources_cell(nb):
    hit = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "".join(c["source"]).startswith("# pinned sources")
           and len(B64.findall("".join(c["source"]))) == 1 and ".decompress(" in "".join(c["source"])]
    assert len(hit) == 1, f"expected one compressed sources cell, found {hit}"
    return hit[0]


def frozen_of(text):
    m = re.findall(r"^FROZEN_B64 = '([A-Za-z0-9+/=]+)'$", text, flags=re.M)
    h = re.findall(r"^FROZEN_SHA256 = '([0-9a-f]{64})'$", text, flags=re.M)
    assert len(m) == 1 and len(h) == 1, (len(m), len(h))
    raw = base64.b64decode(m[0])
    assert hashlib.sha256(raw).hexdigest() == h[0], "the base notebook's pinned pipeline does not match its own hash"
    return raw, m[0], h[0]


def channel_strings(cell_src):
    """CORE, V17_PATCH, RUNNER as the pinned PubChem cell defines them (the cell's lines before the write)."""
    head = cell_src.split(WRITE_LINE)[0]
    g = {"os": os}
    exec(compile(head, "pubchem_cell_head", "exec"), g)
    return g["CORE"], g["V17_PATCH"], g["RUNNER"]


def patch_channel(nb):
    """The pinned pipeline's PubChem cell with the block; the pinned hash recomputed, the sources cell compressed again."""
    si = sources_cell(nb)
    src = "".join(nb["cells"][si]["source"])
    m = B64.search(src)
    text = zlib.decompress(base64.b64decode(m.group(1))).decode("utf-8")
    raw, b64_old, sha_old = frozen_of(text)
    fz = json.loads(raw)
    hit = [i for i, c in enumerate(fz["cells"]) if c["cell_type"] == "code" and WRITE_LINE in "".join(c["source"])]
    assert len(hit) == 1, f"expected one PubChem cell in the pinned pipeline, found {hit}"
    c = fz["cells"][hit[0]]
    cs = "".join(c["source"])
    assert cs.count(WRITE_LINE) == 1 and "CASMI_FP4_Z" not in cs
    env0 = os.environ.pop("CASMI_FP4_Z", None)
    core, v17, runner = channel_strings(cs)
    probe_new, runner_new = apply_edits(core, v17, runner)                 # every anchor found once
    compile(probe_new, "probe_core2.py", "exec"); compile(runner_new, "pc_runner.py", "exec")
    new_cs = cs.replace(WRITE_LINE, "".join(block()) + WRITE_LINE)
    compile(new_cs, "pubchem_cell", "exec")
    # the block, executed as the pipeline will execute it, gives the same two files
    os.environ["CASMI_FP4_Z"] = "x"
    try:
        c2, v2, r2 = channel_strings(new_cs)
    finally:
        os.environ.pop("CASMI_FP4_Z", None)
        if env0 is not None:
            os.environ["CASMI_FP4_Z"] = env0
    assert (c2 + v2, r2) == (probe_new, runner_new), "the block does not reproduce the edits"
    c0, v0, r0 = channel_strings(new_cs)                                    # without the variable: the published texts
    assert (c0, v0, r0) == (core, v17, runner)
    c["source"] = new_cs.splitlines(True) if isinstance(c["source"], list) else new_cs
    for kw in (dict(separators=(",", ":"), ensure_ascii=False), dict(indent=1, ensure_ascii=False), dict(separators=(",", ":"))):
        fz0 = json.loads(raw)
        if json.dumps(fz0, **kw).encode("utf-8") == raw:                    # the pinned file's own formatting
            break
    else:
        kw = dict(separators=(",", ":"), ensure_ascii=False)
    raw_new = json.dumps(fz, **kw).encode("utf-8")
    sha_new = hashlib.sha256(raw_new).hexdigest()
    text = sub(text, f"FROZEN_B64 = '{b64_old}'", f"FROZEN_B64 = '{base64.b64encode(raw_new).decode()}'", "sources cell")
    text = sub(text, f"FROZEN_SHA256 = '{sha_old}'", f"FROZEN_SHA256 = '{sha_new}'", "sources cell")
    assert sha_old not in text
    packed = base64.b64encode(zlib.compress(text.encode("utf-8"), 9)).decode()
    new_src = src[:m.start(1)] + packed + src[m.end(1):]
    g = {}
    exec(compile(new_src, "sources_cell", "exec"), g)                       # the cell as Kaggle will run it
    assert g["FROZEN_SHA256"] == sha_new and hashlib.sha256(base64.b64decode(g["FROZEN_B64"])).hexdigest() == sha_new
    nb["cells"][si]["source"] = new_src.splitlines(True)
    info = dict(pubchem_cell=hit[0], frozen_sha_old=sha_old, frozen_sha_new=sha_new, frozen_bytes=(len(raw), len(raw_new)),
                sources_cell_chars=(len(src), len(new_src)))
    return info, (probe_new, runner_new, core + v17, runner)


def build(base, cell_path, w, n1, channel=True, tier=False, tw=0.5):
    assert channel or tier, "neither the channel nor the tier: that is the base notebook"
    nb = json.loads(Path(base).read_text(encoding="utf-8"))
    info, files = {}, {}
    if channel:
        info, f = patch_channel(nb)
        files.update(zip(("probe_core2.py", "pc_runner.py", "probe_core2_base.py", "pc_runner_base.py"), f))
    if tier:
        info["tier_cell"], f = patch_tier(nb)
        files.update(zip(("vt_core.py", "vt_runner.py", "vt_core_base.py", "vt_runner_base.py"), f))
    cell = Path(cell_path).read_text(encoding="utf-8")
    cell = (f"FP4_W = {float(w)!r}\nFP4_N1 = {int(n1)}\nFP4_CHANNEL = {bool(channel)!r}\nFP4_TIER = {bool(tier)!r}\n"
            f"FP4_TW = {float(tw)!r}\n") + cell
    compile(cell, str(cell_path), "exec")
    run = [i for i, x in enumerate(nb["cells"]) if x["cell_type"] == "code" and "".join(x["source"]).startswith(RUN_CELL)]
    assert len(run) == 1, f"expected one run cell, found {run}"
    assert any("def run_public_pipeline" in "".join(x["source"]) for x in nb["cells"][:run[0]]), "run_public_pipeline is not defined before the run cell"
    assert "PIPELINE_DONE = run_public_pipeline()" in "".join(nb["cells"][run[0]]["source"])
    nb["cells"].insert(run[0], {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": cell.splitlines(True)})
    info.update(run_cell=run[0], cell_chars=len(cell), channel=bool(channel), tier=bool(tier))
    if channel:
        info.update(weight=float(w), extra_shortlist=int(n1))
    if tier:
        info.update(tier_weight=float(tw))
        assert info["tier_cell"] + 1 > run[0], "the tier cell must come after the run cell"
    return nb, info, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="experiments/kaggle/nb/base_0509s.ipynb")
    ap.add_argument("--out")
    ap.add_argument("--cell", default=str(HERE / "cells" / "fp4_voice.py"))
    ap.add_argument("--w", type=float, default=0.5)
    ap.add_argument("--n1", type=int, default=1000)
    ap.add_argument("--channel", type=int, default=1, help="1: our voice in the PubChem channel (edits the pinned pipeline)")
    ap.add_argument("--tier", type=int, default=0, help="1: our voice in the virtual tier")
    ap.add_argument("--tw", type=float, default=0.5, help="weight of our voice in the tier")
    ap.add_argument("--dump")
    a = ap.parse_args()
    nb, info, files = build(a.base, a.cell, a.w, a.n1, bool(a.channel), bool(a.tier), a.tw)
    if a.dump:
        d = Path(a.dump); d.mkdir(parents=True, exist_ok=True)
        for name, t in files.items():
            (d / name).write_text(t, encoding="utf-8")
    if a.out:
        Path(a.out).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        size = os.path.getsize(a.out)
        info["notebook_bytes"] = size
        assert size < 1_000_000, f"{size:,} bytes: over Kaggle's 1 MB source limit"
    print("FP4 notebook", json.dumps(info))


if __name__ == "__main__":
    main()
