"""Spread and diversity of the K chains per test graph, from CAM_CHAIN_DUMP files (utils/chain_dump.py).

Per method (one dump file each), averaged over graphs:
  best / mean / std of the decoded set sizes over the K chains, gap best - mean
  unique decoded solutions among the K chains, mean pairwise Hamming distance of the decoded solutions (and / n)
  share of chains whose decoded size equals the graph's best
  raw end states (before greedy decoding): mean size; with --graphs DIR also the share of feasible raw states and
    their mean violated edges (graphs loaded with datasets/mis.Dataset in the evaluation's loader order, by idx)
  best-of-k curve: expected best decoded size of k chains drawn without replacement from the K, k = 1, 2, 5, 10, K
Usage (from cam/): python scripts/sb/chain_diversity.py name=dump.jsonl [...] [--graphs DIR]
"""
import json
import math
import sys
from itertools import combinations

import numpy as np


def bits(h, n):
    v = int(h, 16)
    return np.array([(v >> i) & 1 for i in range(n)], dtype=np.int8)


def expected_best_of_k(sizes, k):
    """E[max of k draws without replacement from sizes]."""
    s = np.sort(sizes)                       # ascending
    K = len(s)
    if k >= K:
        return float(s[-1])
    # P(max = s[i]) for the i-th order statistic (i 0-based) = C(i, k-1) / C(K, k)
    tot = math.comb(K, k)
    return float(sum(s[i] * math.comb(i, k - 1) for i in range(k - 1, K)) / tot)


def summarize(path, edges=None):
    recs = [json.loads(l) for l in open(path)]
    out = {k: [] for k in ['best', 'mean', 'std', 'unique', 'ham', 'ham_rel', 'at_best', 'raw_size', 'raw_feas', 'raw_viol']}
    curve = {k: [] for k in (1, 2, 5, 10, 20)}
    for r in recs:
        n = r['n']
        D = np.stack([bits(h, n) for h in r['decoded']])           # (K, n)
        R = np.stack([bits(h, n) for h in r['raw']])
        sz = D.sum(1).astype(float)
        out['best'].append(sz.max()); out['mean'].append(sz.mean()); out['std'].append(sz.std())
        out['unique'].append(len(set(r['decoded'])))
        hd = [int((D[a] != D[b]).sum()) for a, b in combinations(range(len(D)), 2)]
        out['ham'].append(np.mean(hd)); out['ham_rel'].append(np.mean(hd) / n)
        out['at_best'].append(float((sz == sz.max()).mean()))
        out['raw_size'].append(R.sum(1).mean())
        if edges is not None:
            e0, e1 = edges[r['idx']]
            viol = (R[:, e0] * R[:, e1]).sum(1) / 2
            out['raw_feas'].append(float((viol == 0).mean())); out['raw_viol'].append(float(viol.mean()))
            assert ((D[:, e0] * D[:, e1]).sum(1) == 0).all(), 'decoded solution not independent'
        for k in curve:
            curve[k].append(expected_best_of_k(sz, min(k, len(sz))))
    res = {k: float(np.mean(v)) if v else float('nan') for k, v in out.items()}
    res['gap'] = res['best'] - res['mean']
    res['curve'] = {k: float(np.mean(v)) for k, v in curve.items()}
    res['graphs'] = len(recs)
    return res, recs


def main():
    items = [a.split('=', 1) for a in sys.argv[1:] if '=' in a]
    edges = None
    if '--graphs' in sys.argv:
        import os
        sys.path.insert(0, os.getcwd())
        import torch
        from datasets.mis import Dataset
        ds = Dataset(sys.argv[sys.argv.index('--graphs') + 1], torch.float32, -1)
        edges = {}
        for i in range(len(ds)):
            g = ds[i]
            edges[int(torch.as_tensor(g.idx).reshape(-1)[0])] = (g.edge_index[0].numpy(), g.edge_index[1].numpy())
    rows = []
    for name, path in items:
        res, _ = summarize(path, edges)
        rows.append((name, res))
    keys = ['graphs', 'best', 'mean', 'std', 'gap', 'at_best', 'unique', 'ham', 'ham_rel', 'raw_size', 'raw_feas', 'raw_viol']
    print('method'.ljust(12) + ''.join(k.rjust(9) for k in keys))
    for name, r in rows:
        print(name.ljust(12) + ''.join(f'{r[k]:9.3f}' if isinstance(r[k], float) else f'{r[k]:9d}' for k in keys))
    print('\nexpected best of k chains')
    print('method'.ljust(12) + ''.join(f'k={k}'.rjust(9) for k in (1, 2, 5, 10, 20)))
    for name, r in rows:
        print(name.ljust(12) + ''.join(f'{r["curve"][k]:9.3f}' for k in (1, 2, 5, 10, 20)))


if __name__ == '__main__':
    main()
