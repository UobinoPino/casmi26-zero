# ===== G6 into the weak group, by reciprocal-rank fusion (ranks 1 and 2 never move) =====
# Paste as a new code cell right BEFORE the last one ("21. Final checks"), after the neural rank-1 swap, IN THE PLACE of
# the cell "G6 into the weak group" (2_g6_fuse.py): one of the two, never both. The cell "G6 in the background"
# (1_g6_start.py, with 'rerank': 2.0: G6's writings ordered by the encoder's match + 2 x the generator's log-probability)
# stays as it is.
# Only the weak group's lists change (the notebook's own _weak_group). There their ranks 1..ZG_FIX stay where they are
# (but for ZG_SWAP2 below);
# the ranks after them are the fusion of two lists: their own candidates from rank ZG_FIX+1 on (position p = 1, 2, ..)
# and G6's first ZG_TAKE structures, one per metric key (position q = 1, 2, .. as G6 orders them):
#     score = 1 / (ZG_K + p)  +  1 / (ZG_K + ZG_STRETCH x q)        (a term only for the list that holds the structure)
# A structure both lists hold gets both terms and rises: G6 votes for a candidate of theirs. With ZG_STRETCH 2 G6's q-th
# counts as their 2q-th: two of theirs, one of G6's, and so on (ties: theirs first). The fork of 9 Dec replaced their
# ranks 2-25 with G6's first 24 and lost 0.004: their tail is worth more than G6's alone, so here it is kept and G6 joins it.
# ZG_SWAP2: when G6's first structure is their rank 2, the two pipelines agree on it and it goes to rank 1 (their rank 1
# to rank 2); no other move touches ranks 1-2.
# ZG_NEW False is the careful variant: G6 only votes (a structure of theirs that G6 also wrote rises), and G6's own new
# structures enter only where their list has fewer than 25.
# Any failure: the list is the notebook's, unchanged (submission_before_g6.csv is kept next to it).
import json as _zg_json, shutil as _zg_shutil, subprocess as _zg_sp, sys as _zg_sys, time as _zg_time
from pathlib import Path as _ZgPath

ZG_FIX = 2                       # their first ranks that never move
ZG_TAKE = 50                     # G6's first structures (one per metric key) that join the fusion
ZG_K, ZG_STRETCH = 10.0, 2.0     # the fusion's constant; G6's q-th counts as their (ZG_STRETCH x q)-th
ZG_SWAP2 = True                  # their rank 2 is G6's first structure: it goes to rank 1, their rank 1 to rank 2
ZG_NEW = True                    # False: G6 only votes for candidates of theirs; its own new structures only fill a list shorter than 25
ZG_WAIT_UNTIL_H = 8.5            # wait for G6 at most until this many hours from the start of the G6 cell
_zg_fuse = r'''
# G6's writings into the weak group's lists, in our own libraries: their first FIX ranks stay, the rest is the
# reciprocal-rank fusion of their own tail and G6's first TAKE structures. Lists outside the weak group are never touched.
import json, sys
import pandas as pd
from casmi26.metric import metric_key
a = json.loads(sys.argv[1])
sub = pd.read_csv(a['sub'], dtype=str, keep_default_na=False)
w = pd.read_parquet(a['writings']).sort_values(['molecule_id', 'place'], kind='stable')
weak = set(json.load(open(a['weak'])))
take, fix, K, stretch, fresh_in = int(a['take']), int(a['fix']), float(a['k']), float(a['stretch']), bool(a.get('new', True))
swap2 = bool(a.get('swap2', False))
mine = {}
for m, g in w.groupby('molecule_id', sort=False):
    seen, got = set(), []
    for s, k in zip(g['smiles'], g['key']):
        if isinstance(k, str) and k and k not in seen:     # a missing key can come back as NaN, which is truthy
            seen.add(k)
            got.append((s, k))
        if len(got) >= take:
            break
    mine[str(m)] = got
n = {'lists': len(sub), 'weak': 0, 'with_writings': 0, 'changed': 0, 'g6_in_fixed': 0, 'in_both': 0, 'g6_new_listed': 0, 'theirs_dropped': 0,
     'filled': 0, 'first_new_rank_sum': 0, 'first_new_lists': 0, 'swapped_1_2': 0}
out = []
for m, s in zip(sub['molecule_id'], sub['smiles']):
    lst = [x for x in s.split(';') if x]
    if m in weak:
        n['weak'] += 1
    if m not in weak or not mine.get(m) or not lst:
        out.append(s)
        continue
    n['with_writings'] += 1
    keys = [metric_key(x) for x in lst]
    head, fixed = lst[:fix], {k for k in keys[:fix] if k}
    if swap2 and fix >= 2 and len(lst) >= 2 and keys[1] and mine[m][0][1] == keys[1] and keys[0] != keys[1]:
        head = [lst[1], lst[0]] + head[2:]                # G6's first is their second: the two agree, it goes first
        n['swapped_1_2'] += 1
    score, text, order = {}, {}, {}                       # by structure: the fused score, the writing kept, (source, position) for ties
    for p, (x, k) in enumerate(zip(lst[fix:], keys[fix:]), 1):
        k = k or ('?', x)                                 # a writing whose key cannot be read stands for itself
        if k in fixed or k in score:
            continue
        score[k], text[k], order[k] = 1.0 / (K + p), x, (0, p)
    theirs = set(score)
    for q, (x, k) in enumerate(mine[m], 1):
        if k in fixed:
            n['g6_in_fixed'] += 1
            continue
        if k in score:
            n['in_both'] += 1
            score[k] += 1.0 / (K + stretch * q)
        else:
            score[k], text[k], order[k] = (1.0 / (K + stretch * q) if fresh_in else -float(q)), x, (1, q)   # not fresh_in: after every one of theirs
    ranked = sorted(score, key=lambda k: (-score[k], order[k]))[:25 - len(head)]
    new = head + [text[k] for k in ranked]
    fresh = [i for i, k in enumerate(ranked) if k not in theirs]
    n['g6_new_listed'] += len(fresh)
    n['theirs_dropped'] += len(theirs - set(ranked))
    n['filled'] += max(0, len(new) - len(lst))
    if fresh:
        n['first_new_rank_sum'] += len(head) + fresh[0] + 1
        n['first_new_lists'] += 1
    n['changed'] += int(new != lst)
    out.append(';'.join(new))
sub['smiles'] = out
sub.to_csv(a['out'], index=False)
n['first_new_rank_mean'] = round(n['first_new_rank_sum'] / max(n['first_new_lists'], 1), 2)
print('[zg rrf] ' + json.dumps(n), flush=True)
json.dump(n, open(a['report'], 'w'))
'''
_zg_work = _ZgPath('/kaggle/working')
_zg_sub, _zg_keep = _zg_work / 'submission.csv', _zg_work / 'submission_before_g6.csv'
try:
    _zg_proc, _zg_out = globals().get('ZG_PROC'), globals().get('ZG_OUT', _ZgPath('/kaggle/working/zg'))
    if _zg_proc is None:
        raise RuntimeError('G6 was not started')
    _zg_left = ZG_WAIT_UNTIL_H * 3600 - (_zg_time.time() - ZG_T0)
    while _zg_proc.poll() is None and _zg_left > 0:
        _zg_time.sleep(min(30, _zg_left))
        _zg_left = ZG_WAIT_UNTIL_H * 3600 - (_zg_time.time() - ZG_T0)
    if _zg_proc.poll() is None:
        _zg_proc.kill()
        raise RuntimeError(f'G6 still running after {ZG_WAIT_UNTIL_H} h: stopped')
    _zg_info = _zg_json.loads((_zg_out / 'g6.json').read_text())
    print('[zg] G6: ' + _zg_json.dumps({k: _zg_info.get(k) for k in ('status', 'molecules', 'written', 'left', 'seconds', 'each', 'error')},
                                        default=str), flush=True)
    if _zg_info.get('status') != 'done':
        raise RuntimeError(f"G6 {_zg_info.get('status')}: {_zg_info.get('error')}")
    _zg_weak = sorted(str(m) for m in _weak_group(str(_zg_work)))
    (_zg_out / 'weak.json').write_text(_zg_json.dumps(_zg_weak))
    _zg_shutil.copy2(_zg_sub, _zg_keep)
    (_zg_out / 'g6_fuse.py').write_text(_zg_fuse)
    _zg_args = {'sub': str(_zg_keep), 'writings': str(_zg_out / 'zgen_writings.parquet'), 'weak': str(_zg_out / 'weak.json'),
                'take': ZG_TAKE, 'fix': ZG_FIX, 'k': ZG_K, 'stretch': ZG_STRETCH, 'new': ZG_NEW, 'swap2': ZG_SWAP2, 'out': str(_zg_out / 'submission_g6.csv'),
                'report': str(_zg_out / 'g6_fuse.json')}
    _zg_r = _zg_sp.run([_zg_sys.executable, str(_zg_out / 'g6_fuse.py'), _zg_json.dumps(_zg_args)], capture_output=True, text=True,
                       env={**__import__('os').environ, 'PYTHONPATH': str(globals().get('ZG_LIB', '/kaggle/tmp/zg_lib'))}, timeout=1800)
    print(_zg_r.stdout[-2000:], _zg_r.stderr[-2000:], flush=True)
    if _zg_r.returncode != 0:
        raise RuntimeError(f'the fusion failed (exit {_zg_r.returncode})')
    import pandas as _zg_pd
    _zg_new = _zg_pd.read_csv(_zg_out / 'submission_g6.csv', dtype=str, keep_default_na=False)
    _zg_old = _zg_pd.read_csv(_zg_keep, dtype=str, keep_default_na=False)
    assert list(_zg_new['molecule_id']) == list(_zg_old['molecule_id'])
    assert all(1 <= len(x.split(';')) <= 25 for x in _zg_new['smiles'])
    assert all(sorted(a.split(';')[:ZG_FIX]) == sorted(b.split(';')[:ZG_FIX]) for a, b in zip(_zg_new['smiles'], _zg_old['smiles']))   # their first ranks stay their first ranks (1 and 2 may swap)
    _zg_shutil.copy2(_zg_out / 'submission_g6.csv', _zg_sub)
    print(f'[zg] G6 fused into the weak group (ranks 1-{ZG_FIX} fixed): submission.csv written ({len(_zg_weak)} weak lists)', flush=True)
except Exception as _zg_err:
    if _zg_keep.exists():
        _zg_shutil.copy2(_zg_keep, _zg_sub)
    print(f'[zg] G6 NOT applied ({type(_zg_err).__name__}: {_zg_err}): submission.csv is the notebook\'s', flush=True)
