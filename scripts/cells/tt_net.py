

# casmi26 cell that REPLACES the public N-1c cell (before the external-library overlay). TT['net'] chooses the variant:
#   n1c     the public step itself (z(-log rank) + LAM * z(N))
#   n2      two rounds: the neighbours' candidates are read from the lists of round 1, the order starts again from
#           the original ranks (so the network term is applied once, with better-informed neighbours)
#   anchor  identified molecules (library similarity >= ANCHOR_TAU) are anchors: their own lists are not touched, as
#           neighbours they count with their first candidate only (times ANCHOR_BOOST), and a list that has an
#           anchor neighbour uses LAM_A
# Any failure leaves submission.csv as it was. Writes tt_net.json (edges, anchors) for the later cell.
def _tt_net(work='/kaggle/working', inp='/kaggle/input'):
    t0 = time.time()
    cfg = dict(net='n1c', LAM=0.35, TAU=0.6, LAM_A=0.6, ANCHOR_TAU=0.9, ANCHOR_BOOST=2.0)
    cfg.update(globals().get('TT', {}))
    sp, te, sub, L = _tt_load(work, inp)
    shutil.copy(sp, os.path.join(work, 'submission_pre_n1c.csv'))
    K, E = _tt_network(te, L, cfg['TAU'])
    fp = _tt_fp_factory()
    lib = _tt_libmax(work)
    anchors = frozenset(m for m in L if lib.get(m, 0.0) >= cfg['ANCHOR_TAU']) if cfg['net'] == 'anchor' else frozenset()
    if cfg['net'] == 'n2':
        L1, _, _ = _tt_rerank(L, L, E, cfg['LAM'], fp)
        out, nch, nt1 = _tt_rerank(L, L1, E, cfg['LAM'], fp)
    elif cfg['net'] == 'anchor':
        out, nch, nt1 = _tt_rerank(L, L, E, cfg['LAM'], fp, anchors, cfg['ANCHOR_BOOST'], cfg['LAM_A'])
    else:
        out, nch, nt1 = _tt_rerank(L, L, E, cfg['LAM'], fp)
    sub['smiles'] = [';'.join(out[m]) for m in sub.molecule_id.astype(str)]
    sub.to_csv(sp, index=False)
    json.dump(dict(edges={m: [[b, float(w)] for b, w in v] for m, v in E.items()}, anchors=sorted(anchors)),
              open(os.path.join(work, 'tt_net.json'), 'w'))
    na = sum(1 for m in E if any(b in anchors for b, _ in E[m]) and m not in anchors)
    print(f"[tt-net] mode {cfg['net']}, molecules {len(L)}, with spectra {len(K)}, with neighbors {len(E)}, "
          f"edges {sum(len(v) for v in E.values()) // 2}, anchors {len(anchors)}, lists with an anchor neighbor {na}, "
          f"changed lists {nch}, top1 changed {nt1}, {time.time() - t0:.0f}s", flush=True)


try:
    _tt_net()
except Exception:
    import traceback
    traceback.print_exc()
    print('[tt-net] FAILED -> submission unchanged')
