"""Step 0 of the noising-path comparison (docs/20261202/plan_noising_paths.md): what the three candidate paths look
like on RB-small training graphs, as set size and violated edges per step.

  rlsa      RLSA from a uniform random state (the generation direction): K chains, `--steps` steps, temperature
            tau0 -> 0 linear, top-d flips (the settings of scripts/mis/build_solution_sets.py). Its time reversal is
            the noising path of arm 3.
  antirlsa  Shengyu's annealed RLSA noising from the KaMIS label (CAM4CO solvers/sb_utils.rlsa_noise_step, ported):
            T steps; step t resets the top ceil(#untouched / (T - t)) untouched nodes, ranked by
            (1 - t/T) * (energy increase of the flip) / tau + Gumbel noise, to fresh Bernoulli(1/2) coins.  Arm 2.
  fm        uninformed noising with FM interpolation marginals (sb_utils.fm_noise_step): every node is reset once,
            at a uniform random step.  Arm 1.
Prints the mean size and violated edges at selected steps; saves the per-step means (torch.save) for plots.
Usage (from cam/): python scripts/sb/noising_paths.py --graphs DIR --n 200 --out FILE
"""
import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from datasets.mis import Dataset  # noqa: E402
from envs.mis import Env  # noqa: E402
from utils.temp_schedulers import TempScheduler  # noqa: E402


def stats(graph, x):
    e0, e1 = graph.edge_index
    viol = (x[e0] * x[e1]).sum(0) / 2
    return x.sum(0).mean().item(), viol.mean().item()


def rlsa_path(env, graph, k, steps, tau0, d, gen, record):
    sched = TempScheduler('linear', tau0, 0.0, 0, steps, 0)
    x = torch.randint(0, 2, (graph.num_nodes, k), generator=gen, device=graph.x.device).float()
    _, grad = env.energy_func(graph, x, True)
    out = [stats(graph, x)]
    for s in range(steps):
        delta = grad * (2 * x - 1) / 2
        thr = -torch.kthvalue(-delta, d, dim=0, keepdim=True).values
        p = torch.sigmoid((delta - thr) / sched(s))
        x = torch.where(torch.rand(x.shape, generator=gen, device=x.device) < p, 1 - x, x)
        _, grad = env.energy_func(graph, x, True)
        if (s + 1) in record:
            out.append(stats(graph, x))
    return out


def antirlsa_path(env, graph, x0, T, tau, gen):
    """Single graph: x0 (n, K)."""
    x = x0.clone()
    untouched = torch.ones_like(x, dtype=torch.bool)
    out = [stats(graph, x)]
    for t in range(T):
        _, grad = env.energy_func(graph, x, True)
        delta = (grad * (1 - 2 * x) / 2).float()                 # energy increase of a flip (half)
        score = (1 - t / T) * delta / tau
        u = torch.rand(score.shape, generator=gen, device=x.device).clamp(1e-10, 1 - 1e-10)
        pert = (score - torch.log(-torch.log(u))).masked_fill(~untouched, -1e30)
        k_t = torch.ceil(untouched.sum(0).float() / (T - t))      # (K,)
        rank = torch.empty_like(pert, dtype=torch.long)
        order = pert.argsort(dim=0, descending=True)
        rank.scatter_(0, order, torch.arange(x.shape[0], device=x.device)[:, None].expand_as(order))
        picked = (rank < k_t[None, :]) & untouched
        coin = torch.rand(x.shape, generator=gen, device=x.device) < 0.5
        x = torch.where(picked & coin, 1 - x, x)
        untouched = untouched & ~picked
        out.append(stats(graph, x))
    return out


def fm_path(graph, x0, T, gen):
    x = x0.clone()
    untouched = torch.ones_like(x, dtype=torch.bool)
    out = [stats(graph, x)]
    for t in range(T):
        picked = untouched & (torch.rand(x.shape, generator=gen, device=x.device) < 1.0 / (T - t))
        coin = torch.rand(x.shape, generator=gen, device=x.device) < 0.5
        x = torch.where(picked & coin, 1 - x, x)
        untouched = untouched & ~picked
        out.append(stats(graph, x))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--graphs', required=True)
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--tau0', type=float, default=0.01)
    ap.add_argument('--d', type=int, default=5)
    ap.add_argument('--T', type=int, default=50)
    ap.add_argument('--tau_noise', type=float, default=0.1)
    ap.add_argument('--beta', type=float, default=1.01)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    env = Env(argparse.Namespace(beta=a.beta, mis_decoding='greedy'))
    ds = Dataset(a.graphs, torch.float32, a.n)
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    record = sorted(set([1, 2, 3, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000, 2000, a.steps]))
    R, A, F = [], [], []
    for i in range(len(ds)):
        g = ds[i].to(dev)
        n = g.num_nodes
        g.A = torch.sparse_coo_tensor(g.edge_index, g.edge_weight, (n, n)).to_sparse_csr()
        g.batch = torch.zeros(n, dtype=torch.long, device=dev)
        x0 = g.x.view(-1, 1).float().expand(-1, a.k).contiguous()
        R.append(rlsa_path(env, g, a.k, a.steps, a.tau0, a.d, gen, set(record)))
        A.append(antirlsa_path(env, g, x0, a.T, a.tau_noise, gen))
        F.append(fm_path(g, x0, a.T, gen))
    R, A, F = (torch.tensor(v).mean(0) for v in (R, A, F))      # (steps, 2): size, violations
    torch.save({'rlsa_steps': [0] + record, 'rlsa': R, 'antirlsa': A, 'fm': F, 'args': vars(a)}, a.out)
    print(f'{len(ds)} graphs, K = {a.k}; columns: mean set size / mean violated edges')
    print('RLSA from uniform (generation direction), RLSA step:')
    for s, (sz, v) in zip([0] + record, R.tolist()):
        print(f'  {s:5d}  {sz:7.1f}  {v:8.1f}')
    print(f'noising from the KaMIS label, step t of {a.T} (antiRLSA | FM):')
    for t in list(range(0, 11)) + list(range(15, a.T + 1, 5)):
        print(f'  {t:3d}  {A[t, 0]:7.1f} {A[t, 1]:8.1f}  |  {F[t, 0]:7.1f} {F[t, 1]:8.1f}')


if __name__ == '__main__':
    main()
