"""Diagnostic for the noising-path comparison (docs/20261202/plan_noising_paths.md §5): is the RLSA-reversal denoiser
(arm 3) memorising its finite set of training trajectories?

Computes the arm's training loss (per-node BCE of "was this node flipped in step t" given x_{t+1}, all T steps, no time
input) of a NoisePath checkpoint on stored RLSA trajectories of (a) training graphs it was trained on and (b) held-out
graphs (RLSA trajectories generated on validation graphs with scripts/sb/rlsa_trajectories.py). A clearly larger
held-out loss means the denoiser fits the particular trajectories rather than the RLSA reversal in general.
Also reports the loss split by step (descent t < 30 in the RLSA direction, local-search steps, final decoding step).
Usage (from cam/): python scripts/sb/noisepath_heldout.py --ckpt CKPT --set name=TRAJ_FILE:GRAPH_DIR [...] [--graphs N]
"""
import argparse
import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import models  # noqa: E402
from datasets.mis import Dataset  # noqa: E402


@torch.no_grad()
def loss_on(model, traj, ds, n_graphs, k, dev):
    T = traj[0].shape[1] - 1
    tot = torch.zeros(T, dtype=torch.float64); cnt = torch.zeros(T, dtype=torch.float64)
    for i in range(min(n_graphs, len(ds))):
        g = ds[i].to(dev)
        g.batch = torch.zeros(g.num_nodes, dtype=torch.long, device=dev)
        S = traj[i][:k].to(dev).float()                        # (K, T+1, n): s_0 (uniform) .. s_T (= x*)
        states = S.flip(1).permute(1, 2, 0)                     # x_t = s_{T-t}: (T+1, n, K)
        for t in range(T):
            x_next, flip = states[t + 1], (states[t + 1] != states[t]).float()
            logits = model(g, x_next.unsqueeze(-1), None).squeeze(-1).float()
            l = nn.functional.binary_cross_entropy_with_logits(logits, flip, reduction='sum')
            tot[t] += l.item(); cnt[t] += flip.numel()
    per_t = tot / cnt                                           # per node, by noising step t (x_t <- x_{t+1})
    return per_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--set', action='append', required=True, help='name=TRAJ_FILE:GRAPH_DIR')
    ap.add_argument('--graphs', type=int, default=200)
    ap.add_argument('--k', type=int, default=16, help='trajectories per graph')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = models.EncodeProcessDecode(n_layers=8, hidden_dim=64, out_channels=1, problem='mis').to(dev).eval()
    sd = torch.load(a.ckpt, map_location=dev, weights_only=True)
    model.load_state_dict(sd)
    res = {}
    for spec in a.set:
        name, rest = spec.split('=', 1)
        tf, gd = rest.split(':', 1)
        d = torch.load(tf, weights_only=False)
        ds = Dataset(gd, torch.float32, len(d['traj']))
        assert [os.path.basename(f) for f in ds.files][:len(d['files'])] == d['files'][:len(ds.files)]
        res[name] = loss_on(model, d['traj'], ds, a.graphs, a.k, dev)
    T = next(iter(res.values())).shape[0]
    # noising step t maps to RLSA coarse index s_{T-t-1} -> s_{T-t}; t = 0 is the decoding step, t >= T-30 the descent
    groups = {'all': range(T), 'decode (t=0)': [0], 'local search (t=1..19)': range(1, T - 30),
              'descent (t=20..49)': range(T - 30, T)}
    print('BCE per node (x 1e3)'.ljust(28) + ''.join(n.rjust(14) for n in res))
    for gname, idx in groups.items():
        idx = list(idx)
        print(gname.ljust(28) + ''.join(f'{1e3 * v[idx].mean().item():14.3f}' for v in res.values()))


if __name__ == '__main__':
    main()
