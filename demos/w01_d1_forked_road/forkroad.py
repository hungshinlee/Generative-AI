# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""The forked road: the data, the three models, and how each one is trained and read.

PyTorch only; nothing here touches the screen or the keyboard.

The data. c is where you are on the road, from -1 to 1. x is which way you go.
    c <= 0:  x = 0                       one road
    c >  0:  x = +c  or  x = -c          two ways; +c with probability p_plus
Both cases get Gaussian noise (standard deviation `noise`).

The three models, all small MLPs that read c:
    regression   one answer per c, trained with squared error (or absolute error)
    mixture      J Gaussians per c: a weight, a centre and a width for each
    sampler      a small flow-matching model, used here as a black box: it starts from
                 noise and walks to an answer in `n_steps` steps
"""
from __future__ import annotations

import math
import statistics
import time

import torch
import torch.nn as nn


# ------------------------------------------------------------------ the data
def sample(n: int, g: torch.Generator, noise: float = 0.05, p_plus: float = 0.5):
    """n pairs (c, x), each of shape (n, 1)."""
    c = torch.rand(n, 1, generator=g) * 2 - 1
    s = (torch.rand(n, 1, generator=g) < p_plus).float() * 2 - 1
    x = torch.where(c > 0, s * c, torch.zeros_like(c)) + noise * torch.randn(n, 1, generator=g)
    return c, x


def conditional_mean(c: float, p_plus: float = 0.5) -> float:
    """The average of x at this c: what the best squared-error answer is."""
    return (2 * p_plus - 1) * c if c > 0 else 0.0


def best_single_answer_mse(noise: float = 0.05, p_plus: float = 0.5) -> float:
    """Squared error, averaged over the whole road, of a model that gives the conditional mean everywhere.

    Left half: only the noise. Right half: the spread of the two ways around their mean,
    4 p (1 - p) c^2, averaged over c in (0, 1), plus the noise. No single answer can do better.
    """
    return 0.5 * noise ** 2 + 0.5 * (4 * p_plus * (1 - p_plus) / 3 + noise ** 2)


# ------------------------------------------------------------------ the networks
def mlp(n_in: int, n_out: int, width: int, depth: int = 2) -> nn.Sequential:
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, n_out))


def n_params(m: nn.Module) -> int:
    return sum(q.numel() for q in m.parameters())


def fit(model, loss_fn, seed: int, steps: int, batch: int = 512, lr: float = 2e-3,
        noise: float = 0.05, p_plus: float = 0.5, every: int = 0, on_step=None):
    """Train on fresh batches of the road. Returns (seconds, last loss).

    `on_step(i, loss)` is called every `every` steps (and after the last one); the live demo
    redraws there. It must not draw random numbers from the generator used here.
    """
    g = torch.Generator().manual_seed(1000 + seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.perf_counter()
    loss = torch.zeros(())
    for i in range(steps):
        c, x = sample(batch, g, noise, p_plus)
        loss = loss_fn(model, c, x, g)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if on_step is not None and every and ((i + 1) % every == 0 or i + 1 == steps):
            if on_step(i + 1, float(loss.detach())) is False:
                break
    return time.perf_counter() - t0, float(loss.detach())


# ------------------------------------------------------------------ regression: one answer
def mse_loss(m, c, x, g=None):
    return ((m(c) - x) ** 2).mean()


def l1_loss(m, c, x, g=None):
    return (m(c) - x).abs().mean()


REG_LOSSES = {"mse": mse_loss, "l1": l1_loss}


def new_regression(width: int, seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    return mlp(1, 1, width)


@torch.no_grad()
def regression_report(model, c_points, c_te, x_te, at: float = 0.8, half_window: float = 0.05,
                      within: float = 0.1) -> dict:
    """The answers at a few places, and two scores on held-out data."""
    cp = torch.tensor([[v] for v in c_points])
    y = model(cp).squeeze(1).tolist()
    y_at = float(model(torch.tensor([[at]])))
    near = (c_te > at - half_window) & (c_te < at + half_window)
    frac = float(((x_te[near] - y_at).abs() < within).float().mean())
    val = float(((model(c_te) - x_te) ** 2).mean())
    return dict(params=n_params(model),
                pred_at_c={repr(float(v)): round(p, 4) for v, p in zip(c_points, y)},
                pred_at=round(y_at, 4), n_test_near=int(near.sum()),
                data_within_of_pred=frac, val_mse=round(val, 4))


# ------------------------------------------------------------------ mixture: J Gaussians per c
def mdn_split(out, J):
    return out[:, :J], out[:, J:2 * J], out[:, 2 * J:].clamp(-5, 2)      # logits, centres, log widths


def mdn_nll(m, c, x, g=None, J: int = 2):
    logit, mu, logs = mdn_split(m(c), J)
    lp = torch.log_softmax(logit, 1) - 0.5 * ((x - mu) / logs.exp()) ** 2 - logs - 0.5 * math.log(2 * math.pi)
    return -torch.logsumexp(lp, 1).mean()


def new_mixture(J: int, width: int, seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    return mlp(1, 3 * J, width)


@torch.no_grad()
def mixture_report(model, J, c_te, x_te, at: float = 0.8) -> dict:
    logit, mu, _ = mdn_split(model(torch.tensor([[at]])), J)
    pi = torch.softmax(logit, 1)[0].tolist()
    mu = mu[0].tolist()
    out = dict(test_nll=round(float(mdn_nll(model, c_te, x_te, J=J)), 3),
               pi_at=[round(v, 3) for v in pi], mu_at=[round(v, 3) for v in mu])
    if J == 2:
        # "found both ways": both weights are real, and the two centres are far apart
        out["found_two_groups"] = bool(min(pi) > 0.25 and abs(mu[0] - mu[1]) > 1.0)
    return out


@torch.no_grad()
def mixture_curves(model, J, grid) -> dict:
    logit, mu, _ = mdn_split(model(torch.tensor([[v] for v in grid])), J)
    pi = torch.softmax(logit, 1)
    return dict(mu=[[round(v, 4) for v in row] for row in mu.T.tolist()],
                pi=[[round(v, 4) for v in row] for row in pi.T.tolist()])


# ------------------------------------------------------------------ the sampler (flow matching, as a black box)
# The network reads (x_tau, tau, c) and returns a velocity. tau = 0 is noise, tau = 1 is data.
def fm_loss(m, c, x, g):
    eps = torch.randn(x.shape, generator=g)
    tau = torch.rand(x.shape, generator=g)
    xt = tau * x + (1 - tau) * eps
    return ((m(torch.cat([xt, tau, c], 1)) - (x - eps)) ** 2).mean()


def new_sampler(width: int, depth: int, seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    return mlp(3, 1, width, depth=depth)


@torch.no_grad()
def draw(flow, c, n_steps: int, g: torch.Generator):
    """One draw per row of c: start from noise, take n_steps equal steps along the velocity."""
    x = torch.randn(c.shape, generator=g)
    for i in range(n_steps):
        tau = torch.full_like(x, i / n_steps)
        x = x + flow(torch.cat([x, tau, c], 1)) / n_steps
    return x


def where_draws_land(x, at: float = 0.8, near: float = 0.15, between: float = 0.4) -> dict:
    """Shares of the draws near each way, and between the two ways."""
    x = x.squeeze(-1)
    nm = float(((x + at).abs() < near).float().mean())
    np_ = float(((x - at).abs() < near).float().mean())
    mid = float((x.abs() < between).float().mean())
    return dict(n=int(x.numel()), near_minus=nm, near_plus=np_, between=mid, elsewhere=round(1 - nm - np_ - mid, 4))


# ------------------------------------------------------------------ timing
@torch.no_grad()
def clock(fn, n: int = 300, warm: int = 20) -> dict:
    """Median and maximum of n calls, in milliseconds, after a warm-up."""
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return dict(median_ms=round(statistics.median(ts), 4), max_ms=round(max(ts), 4))
