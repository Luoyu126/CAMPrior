"""Check of the learned noising network F (docs/20261202/plan_noising_paths.md §7) before its paths train the denoiser:
rolled out from the low-temperature RLSA solutions x*, do its paths look like the reversed high-temperature RLSA
trajectories it was trained on, and do they end near the uniform distribution?

Prints, per noising step, the mean set size and violated edges of (a) F's paths from the low-temperature x* (the start
points the denoiser will use), (b) the stored high-temperature RLSA trajectories reversed (F's training data), and at
the end the terminal statistics of F's paths: density (uniform 0.5), share of edges with both ends selected (0.25),
agreement with x* (0.5).
Usage (from cam/): python scripts/sb/noiser_check.py --ckpt F_BEST --start LOWT_TRAJ --ref HIGHT_TRAJ --graphs DIR [--n 100]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import models  # noqa: E402
from datasets.mis import Dataset  # noqa: E402


def stats(g, x):
    e0, e1 = g.edge_index
    return x.sum(0).mean().item(), ((x[e0] * x[e1]).sum(0) / 2).mean().item()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--start', required=True)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--graphs', required=True)
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--k', type=int, default=16)
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    F = models.EncodeProcessDecodeTime2(n_layers=8, hidden_dim=64, out_channels=1, problem='mis').to(dev).eval()
    F.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=True))
    St = torch.load(a.start, weights_only=False)['traj']
    Sr = torch.load(a.ref, weights_only=False)['traj']
    T = St[0].shape[1] - 1
    ds = Dataset(a.graphs, torch.float32, a.n)
    gen_s = torch.zeros(T + 1, 2); ref_s = torch.zeros(T + 1, 2); term = torch.zeros(3)
    torch.manual_seed(0)
    for i in range(len(ds)):
        g = ds[i].to(dev); n = g.num_nodes
        g.batch = torch.zeros(n, dtype=torch.long, device=dev)
        xs = St[i][torch.randint(St[i].shape[0], (a.k,))][:, -1].T.to(dev).float()   # (n, K) low-T solutions
        x = xs.clone(); gen_s[0] += torch.tensor(stats(g, x))
        for t in range(T):
            p = torch.sigmoid(F(g, x.unsqueeze(-1), torch.full_like(x, t / T)).squeeze(-1))
            x = torch.where(torch.rand_like(p) < p, 1 - x, x)
            gen_s[t + 1] += torch.tensor(stats(g, x))
        e0, e1 = g.edge_index
        term += torch.tensor([x.mean().item(), (x[e0] * x[e1]).mean().item(), (x == xs).float().mean().item()])
        R = Sr[i][:a.k].to(dev).float().flip(1)                                       # (K, T+1, n), x_0 = x*
        for t in range(T + 1):
            ref_s[t] += torch.tensor(stats(g, R[:, t].T))
    gen_s /= len(ds); ref_s /= len(ds); term /= len(ds)
    print(f'{len(ds)} graphs; noising step t: F from low-T x* (size / violated edges) | high-T RLSA reversed')
    for t in list(range(0, 26, 5)) + [26, 30, 35, 40, 45, 48, 49, 50]:
        print(f'  {t:3d}  {gen_s[t, 0]:7.1f} {gen_s[t, 1]:8.1f}  |  {ref_s[t, 0]:7.1f} {ref_s[t, 1]:8.1f}')
    print(f'F terminal: density {term[0]:.3f} (0.5), both-ends-selected edges {term[1]:.3f} (0.25), '
          f'agreement with x* {term[2]:.3f} (0.5)')


if __name__ == '__main__':
    main()
