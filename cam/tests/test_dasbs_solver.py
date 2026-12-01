"""Tests for solvers/dasbs.py (cross-graph DASBS, stage 2B of docs/20261125/plan.md). CPU only.

    source cam/scripts/env.sh
    $CAM_PYTHON cam/tests/test_dasbs_solver.py

The training targets of the solver are checked at the population level against the exact SB of utils/dasbs_exact.py
(the M2 tools): for every state x_t, the mean of exp(target) under the exact SB coupling and the reference bridge must
equal the exact controller (ctrl-AM) or corrector (corr-DM). Acceptance 1 of 2B is the memoryless case: with the
memoryless reference the corrector is identically 1 and the ctrl-AM target is the plain Boltzmann ratio, whose
conditional mean is the M2 controller (math_route2.md corollary 7.2).
Route-2 restart options (docs/20261130/plan_route2_v2.md): the smooth controller cap, the warm-start target (its
conditional mean under the memoryless reference is the exact controller of the bridge to the label distribution), the
rolling buffer, and the low learning rate.
(Own runner like test_block_labels.py; the test_* functions are also pytest-compatible.)
"""
import math
import os
import sys
import time
import traceback
from types import SimpleNamespace

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('WANDB_MODE', 'disabled')
CAM_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CAM_ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch_geometric.data import Data  # noqa: E402

from envs.mis import Env  # noqa: E402
from solvers.dasbs import (DASBSNet, controller_target, corrector_log_bound, corrector_pairs,  # noqa: E402
                           ema_update, flip_delta, normalized_bregman, rescaled_loss, tau_leap,
                           tau_leap_logw)
import solvers.dasbs as dasbs_mod  # noqa: E402
from utils import dasbs as D  # noqa: E402
from utils import dasbs_exact as de  # noqa: E402

torch.set_num_threads(2)
BETA = 2.0


def graph_of(A):
    n = len(A)
    ei = torch.tensor(np.array(np.nonzero(A)), dtype=torch.long)
    g = Data(edge_index=ei, num_nodes=n)
    g.edge_weight = torch.ones(ei.shape[1]) / 2                    # as datasets/mis.py
    g.b = -torch.ones(n, 1)
    g.batch = torch.zeros(n, dtype=torch.long)
    g.A = torch.sparse_coo_tensor(ei, g.edge_weight, (n, n)).to_sparse_csr()
    return g


def lsb_to_msb(n):
    X = D.states(n).numpy()
    return (X * (2 ** np.arange(n - 1, -1, -1))).sum(1)              # row of each LSB state in dasbs_exact order


class TabularCorrector(object):
    """Stands in for the network: log Phihat(x1)_i looked up in a table over states (LSB order)."""

    def __init__(self, table):
        self.table = table                                           # (S, n)

    def corr(self, graph, y):                                        # y (n, K)
        return self.table[D.state_indices(y.T.long())].T


def population_controller(ref, joint, target_fn, X, t):
    """E[exp(target(x1)) | x_t] when (x0, x1) ~ joint (S, S, LSB order) and x_t ~ reference bridge; (S, n)."""
    S, n = X.shape
    x0 = X[:, None, :].expand(S, S, n).reshape(-1, n)
    x1 = X[None, :, :].expand(S, S, n).reshape(-1, n)
    p1 = ref.bridge_prob_one(x0, x1, torch.full((len(x0),), t, dtype=torch.float64))      # (S*S, n)
    law = torch.prod(torch.where(X[None, :, :] == 1, p1[:, None, :], 1 - p1[:, None, :]), -1)   # (pairs, x_t)
    w = torch.as_tensor(joint).reshape(-1, 1) * law                  # P(x0, x1, x_t)
    lab = target_fn(x1).exp()                                       # (pairs, n)
    num = w.T @ lab                                                  # (x_t, n)
    return (num / w.sum(0)[:, None]).numpy()


def setup(n, seed, tau, ref_args):
    rng = np.random.default_rng(seed)
    A = de.random_graph(n, 0.5, rng).astype(np.int64)
    X = D.states(n)
    nu_lsb = torch.softmax(-D.MISGraph(torch.from_numpy(A).float(), BETA).energy(X.double()) / tau, 0).numpy()
    perm = lsb_to_msb(n)
    nu_msb = np.zeros_like(nu_lsb); nu_msb[perm] = nu_lsb
    return A, X, nu_lsb, nu_msb, perm


def test_flip_delta_matches_exact_energy():
    env = Env(SimpleNamespace(beta=BETA, mis_decoding='continuous'))
    for seed in range(5):
        n = 5 + seed
        A, X, *_ = setup(n, seed, 1.0, None)
        g = graph_of(A)
        dH = flip_delta(env, g, X.T.float()).T.double().numpy()
        Xm = X.numpy()
        assert np.abs(dH - de.mis_flip_delta(Xm, A.astype(float), BETA)).max() < 1e-5


def test_memoryless_no_corrector_is_m2_special_case():
    """2B acceptance 1. Memoryless log-linear reference (alpha = 0): corrector bound 0 (network output 0), corr-DM
    targets 0, and the ctrl-AM target -dH/tau has conditional mean = the exact M2 controller under mu x nu."""
    env = Env(SimpleNamespace(beta=BETA, mis_decoding='continuous'))
    ref = D.UniformFlipReference('log_linear', 1.0, 0.0)
    ref2 = de.Reference('loglinear', 1.0, 0.0)
    assert corrector_log_bound(ref) == 0.0
    for seed, n, tau in ((0, 4, 1.0), (1, 5, 0.5), (2, 5, 2.0)):
        A, X, nu, nu_msb, perm = setup(n, seed, tau, None)
        g = graph_of(A)
        net = DASBSNet(torch.nn.Identity(), _Zero(), corrector_log_bound(ref))
        assert (net.corr(g, X.T.float()) == 0).all()
        x0 = X.T.float(); x1 = x0[:, torch.randperm(len(X))]
        _, _, tgt = corrector_pairs(ref, x0, x1, 'zero')
        assert (tgt == 0).all()
        mu = np.full(2 ** n, 2.0 ** -n)
        joint = mu[:, None] * nu[None, :]                            # memoryless SB coupling = mu x nu
        sb = de.ExactSB(np.full(2 ** n, 2.0 ** -n), nu_msb, ref2, n)
        assert np.abs(sb.joint[np.ix_(perm, perm)] - joint).max() < 1e-12
        fn = lambda x1: controller_target(env, net, g, x1.T.float(), tau).T
        for t in (0.1, 0.5, 0.9):
            got = population_controller(ref, joint, fn, X, t)
            want = sb.controller(t)[perm]
            assert np.abs(got / want - 1).max() < 1e-6, (n, t)


class _Zero(torch.nn.Module):
    """Corrector network stand-in with a zero head (DASBSNet zero-initialises .head)."""

    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(1, 1)

    def forward(self, graph, y, time=None):
        return self.head(torch.zeros_like(y))


def test_targets_match_exact_sb_with_exact_corrector():
    """Non-memoryless reference (log-linear gamma 1, alpha 0.5): with the exact SB corrector in the ctrl-AM target,
    the conditional mean is the exact controller; the corr-DM target at t = 0 averages to the exact corrector."""
    env = Env(SimpleNamespace(beta=BETA, mis_decoding='continuous'))
    ref = D.UniformFlipReference('log_linear', 1.0, 0.5)
    for seed, n, tau in ((3, 4, 1.0), (4, 5, 0.7)):
        A, X, nu, nu_msb, perm = setup(n, seed, tau, None)
        g = graph_of(A)
        ex = D.solve_bridge(D.MISGraph(torch.from_numpy(A).float(), BETA), ref, tau)
        S = 2 ** n
        ids = np.arange(S)[:, None] ^ (1 << np.arange(n))
        table = torch.from_numpy(ex.corrector[ids] - ex.corrector[:, None])                 # log Phihat, (S, n)
        bound = corrector_log_bound(ref)
        assert table.abs().max() <= bound + 1e-12                    # math_route2.md §5 range
        fn = lambda x1: controller_target(env, TabularCorrector(table), g, x1.T.float(), tau).T
        for t in (0.0, 0.4, 0.8):
            got = population_controller(ref, ex.joint, fn, X, t)
            want = np.exp(ex.controller_log_ratio(ref, t))
            assert np.abs(got / want - 1).max() < 1e-6, (n, t)
        # negative control: dropping the corrector (all-one) with this non-memoryless reference is off
        fn0 = lambda x1: controller_target(env, TabularCorrector(torch.zeros_like(table)), g, x1.T.float(), tau).T
        got0 = population_controller(ref, ex.joint, fn0, X, 0.4)
        assert np.abs(got0 / np.exp(ex.controller_log_ratio(ref, 0.4)) - 1).max() > 1e-2
        x0 = X[:, None, :].expand(S, S, n).reshape(-1, n).T.float()
        x1 = X[None, :, :].expand(S, S, n).reshape(-1, n).T.float()
        _, _, tgt = corrector_pairs(ref, x0, x1, 'zero')
        w = torch.from_numpy(ex.joint).reshape(-1)
        num = torch.zeros(S, n, dtype=torch.float64).index_add_(0, D.state_indices(x1.T.long()), w[:, None] * tgt.T.exp())
        got = (num / torch.from_numpy(ex.target)[:, None]).numpy()
        assert np.abs(got / table.exp().numpy() - 1).max() < 1e-9


def test_corrector_output_range_and_zero_init():
    import models
    ref = D.UniformFlipReference('log_linear', 1.0, 0.5)
    corr = models.EncodeProcessDecode(n_layers=2, hidden_dim=16, out_channels=1)
    net = DASBSNet(torch.nn.Identity(), corr, corrector_log_bound(ref))
    A, X, *_ = setup(6, 0, 1.0, None)
    g = graph_of(A)
    y = X.T.float()
    assert net.corr(g, y).abs().max() == 0                         # ratio 1 before training
    with torch.no_grad():
        corr.head.bias.fill_(50.0)
    assert abs(float(net.corr(g, y).max()) - corrector_log_bound(ref)) < 1e-6
    assert abs(corrector_log_bound(ref) - np.log(2.0)) < 1e-12      # a = 1/3 -> log 2


def test_tau_leap_reference_and_memoryless():
    """Controller 0 (rates = the reference): the terminal per-bit flip frequency matches the reference kernel to first
    order; with the memoryless reference the first step resamples uniformly, so x1 is independent of x0."""
    class ZeroCtrl(object):
        def ctrl(self, graph, x, t):
            return torch.zeros_like(x)
    A, X, *_ = setup(6, 0, 1.0, None)
    g = graph_of(A)
    torch.manual_seed(0)
    x0 = torch.zeros(6, 20000)
    ref = D.UniformFlipReference('constant', 1.0)
    x1 = tau_leap(ZeroCtrl(), g, x0.clone(), ref, D.time_grid(200, 'uniform'))
    assert abs(float(x1.mean()) - float(ref.flip_probability(0.0, 1.0))) < 0.01
    ref0 = D.UniformFlipReference('log_linear', 1.0, 0.0)
    x1 = tau_leap(ZeroCtrl(), g, x0.clone(), ref0, D.time_grid(50, 'quadratic'))
    assert abs(float(x1.mean()) - 0.5) < 0.01
    assert set(x1.unique().tolist()) <= {0.0, 1.0}


def test_ctrl_scale_and_normalized_loss():
    """2C options. ctrl_scale: log Phi = network output / tau, tau stored in the state dict. normalized_bregman: for a
    fixed x_t the stationary point in log Phi is still log E[ratio] (also for heavy-tailed ratios as at low tau; the
    loss is convex in log Phi, so it is the minimiser); regressing the log ratio instead gives E log ratio, which is
    off (negative control)."""
    class Const(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(3.0))
        def forward(self, graph, x, t):
            return self.w * torch.ones_like(x)
    net = DASBSNet(Const(), _Zero(), 0.0, ctrl_scale=True)
    net.ctrl_tau.fill_(0.1)
    x = torch.zeros(4, 2)
    assert torch.allclose(net.ctrl(None, x, x), torch.full_like(x, 30.0))
    assert 'ctrl_tau' in net.state_dict()
    assert 'ctrl_tau' not in DASBSNet(Const(), _Zero(), 0.0).state_dict()
    g = torch.Generator().manual_seed(0)
    for tau in (1.0, 0.1):
        logr = (torch.randn(4000, generator=g, dtype=torch.float64) * 0.7 + torch.randint(0, 3, (4000,), generator=g)
                .double() * 2.0 - 2.0) / tau                         # mixture, heavy-tailed after exp
        want = torch.logsumexp(logr, 0) - math.log(len(logr))      # log E[ratio]
        for fn in (normalized_bregman, D.ratio_bregman):     # the gradient in log Phi changes sign at log E[ratio]
            grads = []
            for d in (-0.05, 0.0, 0.05):
                p = torch.tensor(float(want) + d, dtype=torch.float64, requires_grad=True)
                fn(p.expand_as(logr), logr).backward()
                grads.append(float(p.grad))
            scale = max(abs(grads[0]), abs(grads[2]))
            assert grads[0] < 0 < grads[2] and abs(grads[1]) < 1e-9 * scale, (fn.__name__, tau, grads)
        assert abs(float(logr.mean()) - float(want)) > 0.5                 # the log-regression minimiser is off


def test_rescaled_overflow_update_is_exact():
    """--dasbs_rescale_overflow (2C round 1). (a) Without overflow it is the plain loss. (b) With overflow (forced by a
    low GRAD_LIMIT on targets the float64 reference still represents) the gradient after norm clipping to 1 equals
    the clipped gradient of the plain loss, for both losses. (c) Ratios beyond float64 (log 1500): finite gradient,
    every element pushed towards its target, and the plain path would raise."""
    g = torch.Generator().manual_seed(1)
    feats = torch.randn(300, 5, generator=g, dtype=torch.float64)

    def clipped_grad(fn, logt, limit=None):
        w = torch.nn.Parameter(torch.zeros(5, dtype=torch.float64))
        old = dasbs_mod.GRAD_LIMIT
        if limit is not None:
            dasbs_mod.GRAD_LIMIT = limit
        try:
            value, flag = fn(feats @ w + 0.3, logt)
        finally:
            dasbs_mod.GRAD_LIMIT = old
        value.backward()
        torch.nn.utils.clip_grad_norm_([w], max_norm=1.0)
        return w.grad.clone(), flag
    for normalized, loss in ((True, normalized_bregman), (False, D.ratio_bregman)):
        logt = torch.randn(300, generator=g, dtype=torch.float64) * 3 + 2
        plain = lambda p, t: (loss(p, t), False)
        resc = lambda p, t: rescaled_loss(p, t, normalized, loss)
        g0, _ = clipped_grad(plain, logt)
        g1, f1 = clipped_grad(resc, logt)
        assert not f1 and torch.allclose(g0, g1, atol=0, rtol=1e-12)
        g2, f2 = clipped_grad(resc, logt, limit=1e-3)
        # clip_grad_norm_ divides by (norm + 1e-6): with pre-clip norms ~1e2 vs ~1e18 that alone differs by ~1e-8
        assert f2 and torch.allclose(g0, g2, atol=0, rtol=1e-6), (g0, g2)
        assert float(g0.norm()) > 0.999                                  # the clip was active
    logt = torch.full((300,), 1500.0, dtype=torch.float64)
    logt[::3] = -1500.0
    p = torch.zeros(300, dtype=torch.float64, requires_grad=True)
    value, flag = rescaled_loss(p, logt, True, normalized_bregman)
    value.backward()
    assert flag and float(value) == 0.0 and torch.isfinite(p.grad).all()
    assert ((p.grad < 0) == (logt > 0)).all()                            # gradient descent moves log Phi to the target
    try:
        normalized_bregman(p, logt)
        raise AssertionError('plain loss should overflow')
    except FloatingPointError:
        pass
    # (d) prediction and target both beyond float64 but close (2C round 2 crash): exact gradient, not rescaled
    logt = torch.full((300,), 800.0, dtype=torch.float64) + torch.linspace(-1, 1, 300, dtype=torch.float64)
    p = torch.full((300,), 800.0, dtype=torch.float64, requires_grad=True)
    value, flag = rescaled_loss(p, logt, True, normalized_bregman)
    value.backward()
    want = (1 - torch.exp(logt - 800.0)) / 300                     # (Phi - ratio) / Phi / numel
    assert not flag and torch.allclose(p.grad, want, rtol=1e-10, atol=1e-15)
    # (e) moderate values: the plain path, unchanged
    p = torch.zeros(5, dtype=torch.float64, requires_grad=True)
    v, f = rescaled_loss(p, torch.ones(5, dtype=torch.float64), True, normalized_bregman)
    assert not f and float(v) == float(normalized_bregman(p, torch.ones(5, dtype=torch.float64)))


def test_ema_update():
    a = torch.nn.Linear(3, 2); b = torch.nn.Linear(3, 2)
    a.register_buffer('k', torch.tensor(1.0)); b.register_buffer('k', torch.tensor(5.0))
    w0, wb = a.weight.detach().clone(), b.weight.detach().clone()
    ema_update(a, b, 0.9)
    assert torch.allclose(a.weight, 0.9 * w0 + 0.1 * wb) and float(a.k) == 5.0



def test_cap_is_smooth_upper_bound():
    """log Phi = c - softplus(c - u) <= c, ~u when u << c, ~c when u >> c; c(t) = log(2 / Gamma(t, t + h)); the
    tau-leaping flip probability G/2 * Phi is 1 (clamped) above c for every step no shorter than h."""
    ref = D.UniformFlipReference('log_linear', 1.0, 0.5)
    h = 0.02
    cap = dasbs_mod.make_cap_fn(ref, h)
    t = torch.tensor([[0.0, 0.3, 0.97]])
    c = cap(t)
    G = ref.integral(t.double(), (t.double() + h).clamp(max=1))
    assert torch.allclose(c, math.log(2) - torch.log(G))
    u = torch.tensor([[-30.0, 0.0, 200.0]])
    out = c - torch.nn.functional.softplus(c - u)
    assert bool((out <= c).all())
    assert abs(out[0, 0] - u[0, 0]) < 1e-6 and abs(out[0, 2] - c[0, 2]) < 1e-6
    assert bool((G[0, 2] / 2 * out[0, 2].exp() >= 1 - 1e-6))
    mem = dasbs_mod.make_cap_fn(D.UniformFlipReference('log_linear', 1.0, 0.0), h)
    assert torch.isinf(mem(torch.zeros(1, 1))).all()          # first memoryless step: no cap


def test_pretrain_target_conditional_mean_is_exact_controller():
    """Warm start (--dasbs_pretrain): under the memoryless reference the independent coupling of uniform x0 and labels
    x1 is the SB, x_t | x1 has density K_{t,1}(x_t, x1), and the conditional mean of exp(target) with target
    log K_{t,1}(x_t^i, x1) / K_{t,1}(x_t, x1) must equal the exact controller with phi_1 = the label distribution."""
    ref = D.UniformFlipReference('log_linear', 1.0, 0.0)
    n = 5
    X = D.states(n, 10)
    labels = torch.tensor([[1, 0, 1, 0, 0], [0, 1, 0, 1, 0], [0, 0, 1, 0, 1]], dtype=X.dtype)
    nu = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    log_b = np.full(len(X), -np.inf)
    for m, y in enumerate(labels):
        log_b[int(D.state_indices(y[None])[0])] = math.log(nu[m])
    eb = SimpleNamespace(states=X, log_b=log_b)
    for t in (0.2, 0.6, 0.9):
        exact = D.ExactBridge.controller_log_ratio(eb, ref, t)                  # (2^n, n)
        logK = ref.log_kernel(X[:, None].double(), labels[None].double(), t, 1.0)  # (2^n, M)
        post = torch.softmax(logK + nu.log()[None], 1)                           # p(x1 | x_t)
        for k in range(len(X)):
            xt = X[k].double()[None].expand(len(labels), -1)
            tt = torch.full_like(xt, t)
            r = ref.endpoint_flip_log_ratio(xt, labels.double(), tt, torch.ones_like(tt))   # (M, n)
            mean = torch.log((post[k][:, None] * r.exp()).sum(0))
            assert torch.allclose(mean, torch.as_tensor(exact[k]), atol=1e-9), (t, k)


def test_buffer_refresh_reuse_and_reset():
    """--dasbs_buffer: a graph without enough stored pairs forces a rollout; with refresh 0 later batches reuse the
    store (no rollout); a temperature change clears it; at most K pairs are kept per graph."""
    calls = []
    fake = SimpleNamespace(store={}, store_tau=None, tau=1.0, refresh=0.0, num_kp=3, buffer_k=5, rollouts=0, reused=0,
                           accelerator=SimpleNamespace(device='cpu'))
    fake.graph_slices = lambda g: dasbs_mod.DASBS.graph_slices(fake, g)
    g = SimpleNamespace(idx=torch.tensor([7, 9]), ptr=torch.tensor([0, 4, 10]), num_nodes=10)
    def rollout():
        calls.append(1)
        x = torch.full((10, 3), float(len(calls)))
        return x.clamp(max=1) * 0 + (len(calls) % 2), x.clamp(max=1) * 0 + 1
    x0, x1 = dasbs_mod.DASBS.buffered_pairs(fake, g, rollout)
    assert len(calls) == 1 and x0.shape == (10, 3) and fake.rollouts == 1
    dasbs_mod.DASBS.buffered_pairs(fake, g, rollout)
    assert len(calls) == 1 and fake.reused == 1                     # refresh 0: reuse
    fake.refresh = 1.0
    for _ in range(3):
        dasbs_mod.DASBS.buffered_pairs(fake, g, rollout)
    assert len(calls) == 4 and all(len(v) <= 5 for v in fake.store.values())
    fake.refresh, fake.tau = 0.0, 0.5                                 # new temperature: store cleared, rollout forced
    dasbs_mod.DASBS.buffered_pairs(fake, g, rollout)
    assert len(calls) == 5 and all(len(v) == 3 for v in fake.store.values())


def test_low_learning_rate_switch():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1e-3)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
    fake = SimpleNamespace(lr_low=5e-4, lr_low_tau=2.0, tau=4.0, scheduler=sch, optimizer=opt,
                           accelerator=SimpleNamespace(print=lambda *a: None))
    dasbs_mod.DASBS.set_low_lr(fake)
    assert opt.param_groups[0]['lr'] == 1e-3
    fake.tau = 2.0
    dasbs_mod.DASBS.set_low_lr(fake)
    sch.step()
    assert abs(opt.param_groups[0]['lr'] - 5e-4) < 1e-15

def main():
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    failed = 0
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            print(f'PASS {name} ({time.time()-t0:.1f}s)', flush=True)
        except Exception:
            failed += 1
            print(f'FAIL {name}\n{traceback.format_exc()}', flush=True)
    print(f'{len(tests)-failed}/{len(tests)} passed')
    sys.exit(1 if failed else 0)


def test_ctrl_dm_importance_weights_recover_boltzmann():
    """--dasbs_ctrl_loss dm: with an arbitrary (wrong) controller under the memoryless reference, the self-normalised
    weights exp(-H(x1)/tau + sum_k log p_ref(step) - log p_u(step)) reweight the sampler's endpoints to the Boltzmann
    target exp(-H/tau)/Z (checks the per-step path log ratios of tau_leap_logw). The controller is moderate so that
    the effective sample size is large (about 2e4 of 2e5); for controllers far from the target (3x this one) the ESS
    falls to ~10 and the self-normalised estimate is dominated by Monte-Carlo error (TV ~0.5), not by a bias."""
    torch.manual_seed(0)
    A = np.array([[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 1], [0, 0, 1, 0]])
    g = graph_of(A); n = len(A); tau = 0.7
    env = Env(SimpleNamespace(beta=BETA, mis_decoding='greedy'))
    ref = D.UniformFlipReference('log_linear', 1.0, 0.0)

    class Fake(object):                                  # log Phi depends on x, t and the node; large values clamp
        def ctrl(self, graph, x, t):
            return 0.3 * (0.8 * x - 0.5 + 2.0 * t + torch.arange(n, dtype=x.dtype)[:, None] * 0.3)
    grid = D.time_grid(8, 'quadratic')
    K = 200000
    x1, lw = tau_leap_logw(Fake(), g, torch.zeros(n, K), ref, grid)
    energy, _ = env.energy_func(g, x1)
    logw = lw.sum(0) - energy[0].double() / tau
    w = torch.softmax(logw, 0)
    code = (x1.T.long() * (2 ** torch.arange(n))).sum(1)
    est = torch.zeros(2 ** n, dtype=torch.float64).index_add_(0, code, w)
    X = D.states(n).float()                               # (2^n, n) LSB order, matches code
    E, _ = env.energy_func(graph_of(A), X.T)
    p = torch.softmax(-E[0].double() / tau, 0)
    assert (est - p).abs().sum() / 2 < 0.02, float((est - p).abs().sum() / 2)


if __name__ == '__main__':
    main()
