"""RLSA trajectories for the noising-path comparison (docs/20261202/plan_noising_paths.md, arm 3), and the common
noising start points of all three arms.

For every training graph: K RLSA chains from a uniform random state (`--steps` steps, temperature tau0 -> 0 linear,
top-d flips, penalty beta; the settings of scripts/mis/build_solution_sets.py), recorded at 50 coarse points and then
greedy-decoded (the evaluation's decoder, mis_decoding 'continuous'):
    s_0 .. s_30   RLSA steps 0 .. 30 (the fast descent, every step)
    s_31 .. s_49  19 log-spaced RLSA steps in (30, steps]
    s_50          the greedy decoding of s_49 (an independent set)
With --ckpt_mode energy (instead of the default log points above), the 50 recorded RLSA steps are chosen so that the
mean energy drops by equal amounts between consecutive points (equal progress per coarse step): a pilot run on the first
--pilot graphs records the mean energy at every RLSA step, and point j is the first step where the normalised drop
(E(0) - E(s)) / (E(0) - E(end)) reaches j / 49 (steps strictly increasing, the last one = --steps). This suits higher
temperatures, where most progress happens late in the annealing.
Only the chains whose decoded size equals the best decoded size of the graph are kept (at most --max_keep): their s_50 are the noising
start points x* of all three arms, and their reversed paths s_50 -> s_0 are arm 3's noising trajectories.

Output (torch.save): {'files', 'traj': [uint8 (K_i, 51, n_i) per graph], 'best_size', 'label_size', 'meta'}, graphs in
the dataset's sorted order (datasets/mis.Dataset). Shards: --shard i --num_shards n, then --merge.
Usage (from cam/): python scripts/sb/rlsa_trajectories.py --graphs DIR --out FILE [--k 16 --steps 1000]
"""
import argparse
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from datasets.mis import Dataset  # noqa: E402
from envs.mis import Env  # noqa: E402
from utils.temp_schedulers import TempScheduler  # noqa: E402

KEYS = ['index', 'files', 'traj', 'best_size', 'label_size']


def checkpoints(steps):
    late = np.unique(np.round(np.geomspace(30, steps, 20)).astype(int))[1:]
    assert len(late) == 19, late
    return list(range(31)) + late.tolist()


def energy_checkpoints(env, ds, n, k, steps, tau0, d, gen, dev):
    """Equal-progress RLSA steps from the mean energy curve of the first n graphs."""
    curve = torch.zeros(steps + 1, dtype=torch.float64)
    for i in range(min(n, len(ds))):
        g = ds[i].to(dev); m = g.num_nodes
        g.A = torch.sparse_coo_tensor(g.edge_index, g.edge_weight, (m, m)).to_sparse_csr()
        g.batch = torch.zeros(m, dtype=torch.long, device=dev)
        sched = TempScheduler('linear', tau0, 0.0, 0, steps, 0)
        x = torch.randint(0, 2, (m, k), generator=gen, device=dev).float()
        e, grad = env.energy_func(g, x, True)
        curve[0] += e.mean().item()
        for s in range(steps):
            delta = grad * (2 * x - 1) / 2
            thr = -torch.kthvalue(-delta, d, dim=0, keepdim=True).values
            p = torch.sigmoid((delta - thr) / sched(s))
            x = torch.where(torch.rand(x.shape, generator=gen, device=dev) < p, 1 - x, x)
            e, grad = env.energy_func(g, x, True)
            curve[s + 1] += e.mean().item()
    prog = (curve[0] - curve) / (curve[0] - curve[-1])
    prog = torch.cummax(prog, 0).values
    pts = [0]
    for j in range(1, 49):
        s = int(torch.nonzero(prog >= j / 49)[0])
        pts.append(max(s, pts[-1] + 1))
    pts.append(steps)
    assert len(pts) == 50 and all(b > a for a, b in zip(pts, pts[1:])), pts
    return pts


def run_graph(env, g, k, steps, tau0, d, gen, record, max_keep=None):
    n = g.num_nodes
    sched = TempScheduler('linear', tau0, 0.0, 0, steps, 0)
    x = torch.randint(0, 2, (n, k), generator=gen, device=g.x.device).float()
    _, grad = env.energy_func(g, x, True)
    states = [x.clone()]
    rec = set(record[1:])
    for s in range(steps):
        delta = grad * (2 * x - 1) / 2
        thr = -torch.kthvalue(-delta, d, dim=0, keepdim=True).values
        p = torch.sigmoid((delta - thr) / sched(s))
        x = torch.where(torch.rand(x.shape, generator=gen, device=x.device) < p, 1 - x, x)
        _, grad = env.energy_func(g, x, True)
        if s + 1 in rec:
            states.append(x.clone())
    _, sol = env.evaluate(g, x)                    # (n, K) independent sets
    sol = sol.float()
    if sol.shape[0] != n:
        sol = sol.T
    states.append(sol)
    S = torch.stack(states, 0).permute(2, 0, 1)    # (K, 51, n)
    size = sol.sum(0)
    keep = (size == size.max()).nonzero().view(-1)[:max_keep]
    return S[keep].to(torch.uint8).cpu(), size.max().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--graphs')
    ap.add_argument('--out', required=True)
    ap.add_argument('--k', type=int, default=16)
    ap.add_argument('--steps', type=int, default=1000)
    ap.add_argument('--tau0', type=float, default=0.01)
    ap.add_argument('--d', type=int, default=5)
    ap.add_argument('--beta', type=float, default=1.02)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ckpt_mode', choices=['log', 'energy'], default='log')
    ap.add_argument('--pilot', type=int, default=16)
    ap.add_argument('--pilot_only', action='store_true', help='print the energy checkpoints and exit')
    ap.add_argument('--checkpoints', type=str, default=None, help='comma list of 50 RLSA steps (overrides --ckpt_mode)')
    ap.add_argument('--max_keep', type=int, default=None, help='keep at most this many best chains per graph')
    ap.add_argument('--limit', type=int, default=-1)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num_shards', type=int, default=1)
    ap.add_argument('--merge', nargs='*')
    a = ap.parse_args()
    if a.merge:
        parts = [torch.load(f, weights_only=False) for f in a.merge]
        rows = sorted((r for p in parts for r in zip(*[p[k] for k in KEYS])), key=lambda r: r[0])
        assert [r[0] for r in rows] == list(range(len(rows))), 'shards do not cover the dataset'
        out = {k: [r[j] for r in rows] for j, k in enumerate(KEYS) if k != 'index'}
        out['meta'] = parts[0]['meta']
        torch.save(out, a.out)
        kk = torch.tensor([t.shape[0] for t in out['traj']]).float()
        print(f"merged {len(rows)} graphs -> {a.out}; kept chains per graph mean {kk.mean():.2f} min {kk.min():.0f}; "
              f"best size {np.mean(out['best_size']):.3f} (KaMIS label {np.mean(out['label_size']):.3f})", flush=True)
        return
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    env = Env(SimpleNamespace(beta=a.beta, mis_decoding='continuous'))
    ds = Dataset(a.graphs, torch.float32, a.limit)
    files = [os.path.basename(f) for f in ds.files] if hasattr(ds, 'files') else None
    gen = torch.Generator(device=dev); gen.manual_seed(a.seed * 1000 + a.shard)
    if a.checkpoints:
        record = [int(v) for v in a.checkpoints.split(',')]
        assert len(record) == 50 and record[0] == 0
    elif a.ckpt_mode == 'energy':
        pg = torch.Generator(device=dev); pg.manual_seed(12345)
        record = energy_checkpoints(env, ds, a.pilot, a.k, a.steps, a.tau0, a.d, pg, dev)
        print('energy checkpoints:', ','.join(map(str, record)), flush=True)
        if a.pilot_only:
            return
    else:
        record = checkpoints(a.steps)
    out = {k: [] for k in KEYS}
    for i in range(a.shard, len(ds), a.num_shards):
        g = ds[i].to(dev)
        n = g.num_nodes
        g.A = torch.sparse_coo_tensor(g.edge_index, g.edge_weight, (n, n)).to_sparse_csr()
        g.batch = torch.zeros(n, dtype=torch.long, device=dev)
        S, best = run_graph(env, g, a.k, a.steps, a.tau0, a.d, gen, record, a.max_keep)
        out['index'].append(i); out['files'].append(files[i] if files else str(i))
        out['traj'].append(S); out['best_size'].append(best); out['label_size'].append(g.x.sum().item())
        if len(out['index']) % 200 == 0:
            print(f'shard {a.shard}: {len(out["index"])} graphs', flush=True)
    out['meta'] = dict(vars(a), checkpoints=record)
    torch.save(out, a.out)
    print(f'shard {a.shard} done: {len(out["index"])} graphs -> {a.out}', flush=True)


if __name__ == '__main__':
    main()
