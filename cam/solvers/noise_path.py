"""Supervised step-wise denoiser on a chosen noising path (docs/20261202/plan_noising_paths.md). Local addition.

Ported from Shengyu's SB verification (CAM4CO solvers/sb_rlsa.py SBRLSA and sb_utils.py, read only) so that the three
arms share one pipeline and differ only in the noising path from a start point x* (a solution) to a uniform state:
  --np_noise fm        every node is reset to a fresh Bernoulli(1/2) coin once, at a uniform random step
                       (x_t ~ Bernoulli((1 - t/T) x* + t/(2T)) per node; sb_utils.fm_noise_step)            arm 1
  --np_noise antirlsa  step t resets the top ceil(#untouched / (T - t)) untouched nodes ranked by
                       (1 - t/T) * (energy increase of the flip) / --np_tau + Gumbel noise
                       (sb_utils.rlsa_noise_step; Shengyu's sbrlsa)                                          arm 2
  --np_noise rlsa      the stored RLSA trajectory that produced x*, reversed (scripts/sb/rlsa_trajectories.py:
                       s_50 = x* the greedy decoding, s_49 .. s_0 RLSA from a uniform state)                 arm 3
  --np_noise learned   a learned noising network F (--np_noiser, trained with --np_role noise) rolled out from x*;
                       with --np_real_frac rho, each (graph, column) instead uses its stored RLSA trajectory w.p. rho
                       (arm 3b, plan §7: F learned on high-temperature RLSA for diverse noising paths, x* and the real
                       transitions from low-temperature RLSA)
--np_role noise trains F itself: from x_t and the time t/T (F gets a time input, --model EncodeProcessDecodeTime2)
predict, per node, whether it flips in noising step t, on the stored trajectories reversed (x_0 = x*, x_T = s_0).
Its validation objective is the same BCE on held-out trajectories (--np_valid_traj, validation graphs; lower is better).
Start points: for every training graph and trajectory column, x* = s_50 of a random stored RLSA chain of that graph
(--np_traj; the chains that reached the graph's best decoded size), for all three arms.
Training (Shengyu's sb_all_steps): all T = --num_tp steps of --num_kp trajectories per graph; from x_{t+1} predict,
per node, whether it was flipped in step t (BCE). The network gets no time input (--model EncodeProcessDecode ignores
it; user 12-02). Sampling: x_T ~ Bernoulli(1/2), T reverse steps flipping each node with the predicted probability,
the last one kept soft, greedy decoding, best of --num_k chains.
"""
import random

import torch
import torch.utils.checkpoint
from torch import nn
from torch_geometric.utils import to_dense_batch

from .meta_solver import SLSolver


def build_A(graph):
    if not hasattr(graph, 'A'):
        n = graph.num_nodes
        graph.A = torch.sparse_coo_tensor(graph.edge_index, graph.edge_weight, (n, n)).to_sparse_csr()


def fm_noise_step(x, untouched, t, T):
    picked = untouched & (torch.rand(x.shape, device=x.device) < 1.0 / (T - t))
    flip = picked & (torch.rand(x.shape, device=x.device) < 0.5)
    return flip, picked


def antirlsa_noise_step(problem, graph, x, untouched, t, T, tau):
    _, grad = problem.energy_func(graph, x, True)
    delta = (grad * (1 - 2 * x) / 2).float()
    score = (1 - t / T) * delta / tau
    S, mask = to_dense_batch(score, graph.batch, fill_value=-1e30)          # B x M x K
    U, _ = to_dense_batch(untouched, graph.batch, fill_value=False)
    u = torch.rand_like(S).clamp(1e-10, 1 - 1e-10)
    pert = (S - torch.log(-torch.log(u))).masked_fill(~U, -1e30)
    order = pert.argsort(dim=1, descending=True)
    rank = torch.empty_like(order).scatter_(
        1, order, torch.arange(S.shape[1], device=S.device).view(1, -1, 1).expand_as(order))
    k_t = torch.ceil(U.sum(1).float() / (T - t))                             # B x K
    picked = ((rank < k_t.unsqueeze(1)) & U)[mask]
    flip = picked & (torch.rand_like(score) < 0.5)
    return flip, picked


def load_traj(path, dataset):
    d = torch.load(path, weights_only=False)
    files = [f.split('/')[-1] for f in dataset.files] if hasattr(dataset, 'files') else None
    if files is not None:
        n = min(len(files), len(d['files']))
        assert d['files'][:n] == files[:n], f'{path} does not match the graphs'
    return d['traj']


class NoisePath(SLSolver):
    def __init__(self, args):
        super(NoisePath, self).__init__(args)
        assert self.solution_type == 'node'
        self.T = args.num_tp
        self.noise = args.np_noise
        self.tau = args.np_tau
        self.role = getattr(args, 'np_role', 'denoise')
        self.real_frac = float(getattr(args, 'np_real_frac', 0.5))
        self.chunk_steps = 5
        self.traj = None
        self.valid_traj = None
        self.noiser = None
        if args.do_train and self.role == 'noise' and getattr(args, 'np_valid_traj', None):
            self.valid_traj = load_traj(args.np_valid_traj, self.valid_loader.dataset)
        if args.do_train and self.noise == 'learned' and self.role == 'denoise':
            import models
            F = getattr(models, args.np_noiser_model)(n_layers=args.num_l, hidden_dim=args.num_h, out_channels=1,
                                                       problem=args.problem, time_scale=self.time_scale)
            F.load_state_dict(torch.load(args.np_noiser, map_location='cpu', weights_only=True))
            self.noiser = F.to(self.accelerator.device).eval().requires_grad_(False)
        if args.do_train:
            d = torch.load(args.np_traj, weights_only=False)
            files = [f.split('/')[-1] for f in self.train_loader.dataset.files] \
                if hasattr(self.train_loader.dataset, 'files') else None
            if files is not None:
                assert d['files'][:len(files)] == files, 'trajectory file does not match the training graphs'
            self.traj = d['traj']
            assert self.traj[0].shape[1] == self.T + 1, f'trajectories have {self.traj[0].shape[1] - 1} steps'
        self.accelerator.print(f'NoisePath: role {self.role}, noise {self.noise}, T {self.T}, model {args.model}'
                               + (f', real fraction {self.real_frac}' if self.noiser is not None else ''))

    def pick(self, graph, K):
        """(T+1, N, K) stored trajectories s_0 .. s_T of K random kept chains per graph (device floats)."""
        idx = torch.as_tensor(graph.idx).reshape(-1).tolist()
        cols = []
        for i in idx:
            S = self.traj[int(i)]
            j = [random.randrange(S.shape[0]) for _ in range(K)]
            cols.append(S[j].permute(1, 2, 0))                                   # (T+1, n_i, K)
        return torch.cat(cols, 1).to(self.accelerator.device).float()

    @torch.no_grad()
    def noising(self, graph, K):
        """Noising trajectory x_0 = x* .. x_T: states (T+1, N, K), flips (T, N, K) bool."""
        S = self.pick(graph, K)
        if self.noise == 'rlsa' or self.role == 'noise':
            states = S.flip(0)                                                   # x_t = s_{T-t}
            return states, states[1:] != states[:-1]
        if self.noise == 'learned':
            real = S.flip(0)
            x = S[-1]
            states = [x]
            for t in range(self.T):
                tt = torch.full_like(x, t / self.T)
                p = torch.sigmoid(self.noiser(graph, x.unsqueeze(-1), tt).squeeze(-1).float())
                x = torch.where(torch.rand_like(p) < p, 1 - x, x)
                states.append(x)
            gen = torch.stack(states)
            B = int(graph.batch.max()) + 1
            use_real = (torch.rand(B, K, device=x.device) < self.real_frac)[graph.batch]   # (N, K)
            states = torch.where(use_real.unsqueeze(0), real, gen)
            return states, states[1:] != states[:-1]
        x = S[-1]
        states, flips = [x], []
        untouched = torch.ones_like(x, dtype=torch.bool)
        for t in range(self.T):
            if self.noise == 'fm':
                flip, picked = fm_noise_step(x, untouched, t, self.T)
            else:
                flip, picked = antirlsa_noise_step(self.problem, graph, x, untouched, t, self.T, self.tau)
            untouched = untouched & ~picked
            x = torch.where(flip, 1 - x, x)
            states.append(x); flips.append(flip)
        return torch.stack(states), torch.stack(flips)

    def train_batch(self, graph):
        build_A(graph)
        K = max(self.num_kp, 1)
        states, flips = self.noising(graph, K)
        N = states.shape[1]
        x_next = states[1:].permute(1, 0, 2).reshape(N, self.T * K)
        target = flips.permute(1, 0, 2).reshape(N, self.T * K).float()
        time = ((torch.arange(self.T, device=x_next.device) + 1).float() / self.T).repeat_interleave(K).expand(N, -1)
        if self.role == 'noise':     # F: from x_t at time t/T predict the flips of noising step t
            x_next = states[:-1].permute(1, 0, 2).reshape(N, self.T * K)
            time = (torch.arange(self.T, device=x_next.device).float() / self.T).repeat_interleave(K).expand(N, -1)

        def chunk_loss(xc, tc, yc):
            logits = self.model(graph, xc.unsqueeze(-1), tc).squeeze(-1)
            return nn.functional.binary_cross_entropy_with_logits(logits.float(), yc, reduction='sum')
        cols = self.chunk_steps * K
        loss = sum(torch.utils.checkpoint.checkpoint(chunk_loss, x_next[:, j:j + cols], time[:, j:j + cols],
                                                     target[:, j:j + cols], use_reentrant=False)
                   for j in range(0, self.T * K, cols)) / target.numel()
        return loss

    @torch.no_grad()
    def noise_valid_loss(self, graph):
        """--np_role noise: BCE of F on the held-out trajectories of this validation graph (lower is better)."""
        i = int(torch.as_tensor(graph.idx).reshape(-1)[0])
        S = self.valid_traj[i][:16].to(self.accelerator.device).float()
        states = S.flip(1).permute(1, 2, 0)                                     # (T+1, n, K), x_0 = x*
        tot, cnt = 0.0, 0
        for t in range(self.T):
            tt = torch.full_like(states[t], t / self.T)
            logits = self.model(graph, states[t].unsqueeze(-1), tt).squeeze(-1).float()
            flip = (states[t + 1] != states[t]).float()
            tot += nn.functional.binary_cross_entropy_with_logits(logits, flip, reduction='sum').item()
            cnt += flip.numel()
        return torch.tensor(tot / cnt, device=self.accelerator.device)

    def evaluate_single(self, graph):
        build_A(graph)
        if self.role == 'noise':
            return self.noise_valid_loss(graph)
        best = []
        for _ in range(self.num_repetition):
            x = torch.bernoulli(torch.full((graph.num_nodes, self.num_k), 0.5, device=self.accelerator.device))
            for t in reversed(range(self.T)):
                time = torch.full_like(x, (t + 1) / self.T)
                logits = self.model(graph, x.unsqueeze(-1), time).squeeze(-1).float()
                p = torch.sigmoid(logits)
                if t == 0:
                    x = x * (1 - p) + (1 - x) * p
                else:
                    x = torch.where(torch.rand_like(p) < p, 1 - x, x)
            energy, _ = self.problem.evaluate(graph, x) if not self.skip_decode else self.problem.energy_func(graph, x)
            best.append(energy)
        return torch.cat(best).min()
