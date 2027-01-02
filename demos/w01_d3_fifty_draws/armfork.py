# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""The arm task of the course, and the two policies of W1 Demo 3. No screen and no keyboard in this file.

The task: a simulated SO-101 arm has to reach a goal that lies behind a short post. A scripted expert
goes round the post on the left or on the right; a coin flipped once per episode decides. The coin is
not part of the observation.

Two policies are trained on 200 demonstrations of that expert:
    regression   reads the observation, gives back one action (6 joint targets); squared error
    sampler      reads the observation, gives back a chunk of 16 actions; it starts from noise and
                 walks to the chunk in N steps (a small flow-matching model, a black box in week 1)

Depends on mujoco (core API only), numpy and torch. Lengths are in metres, angles in radians.
The numbers in SPEC, the seeds and the order in which random numbers are taken are those of the
course's pre-flight check of this task, so that the same machine gives the same numbers.
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn as nn

MENAGERIE_COMMIT = "0b8773ab17a2"          # the commit of mujoco_menagerie the numbers were recorded with

SPEC = dict(
    T_C=0.02,                               # control period: 50 Hz
    Z0=0.04, PITCH=1.5,                     # height of the tip; pitch of the gripper (almost straight down)
    PILLAR_R=0.010, PILLAR_TOP=0.07,
    S_R=0.155, P_R=0.22, G_S=0.08,          # start, post and goal: distance from the base / behind the post
    S_JIT=(0.006, 0.012), P_JIT=(0.008, 0.010), G_JIT=(0.006, 0.012), Q_JIT=0.01,   # how much each episode differs
    S_F=-0.040, S_A=-0.020, S_B=0.055, D=0.045, EPS=0.004,   # the expert's waypoints: the fork F, then A and B beside the post
    V=0.10, K_SLOW=0.25,                    # speed of the tip (m/s); slowing down near the goal
    R_GOAL=0.02, R_DEMO=0.005, T_MAX=250,
    H=16, H_E=8, NFE=8, WIDTH=256, DEPTH=3, BATCH=256, LR=1e-3,
)
C = SPEC
QSEED = np.array([0, -0.4, 0.65, 1.2, 0, 0.0])
KSTEP = 4                                   # a chunk is read at its 5th action: how far has the base joint turned by then?


# ------------------------------------------------------------------ where the robot model is
def find_menagerie(hint: str = "") -> Path | None:
    """The folder `mujoco_menagerie` (it must hold robotstudio_so101/scene.xml), or None."""
    here = Path(__file__).resolve().parent
    cands = [os.environ.get("MUJOCO_MENAGERIE", ""), hint, here / "mujoco_menagerie", here.parent / "mujoco_menagerie",
             Path.home() / "Repo" / "mujoco_menagerie", Path.home() / "mujoco_menagerie"]
    for c in cands:
        if c and (Path(c).expanduser() / "robotstudio_so101" / "scene.xml").exists():
            return Path(c).expanduser().resolve()
    return None


def git_head(path: Path) -> str | None:
    """Which commit a checkout is at (reads .git/HEAD; does not call git)."""
    p = Path(path).resolve()
    for d in [p, *p.parents]:
        h = d / ".git" / "HEAD"
        if h.exists():
            t = h.read_text().strip()
            if t.startswith("ref:"):
                ref = t.split()[1]
                rf, pk = d / ".git" / ref, d / ".git" / "packed-refs"
                if rf.exists():
                    t = rf.read_text().strip()
                elif pk.exists():
                    t = next((l.split()[0] for l in pk.read_text().splitlines() if l.strip().endswith(" " + ref)), ref)
            return t[:12]
    return None


def write_scene(menagerie: Path, out_dir: Path) -> Path:
    """A scene file that includes the Menagerie scene (not edited) and adds the post and the goal."""
    mjcf = (Path(menagerie) / "robotstudio_so101" / "scene.xml").resolve()
    xml = f'''<mujoco model="so101_obstacle">
  <include file="{mjcf}"/>
  <!-- meshdir has to come AFTER the include: so101.xml sets meshdir="assets", which is resolved relative to THIS file. -->
  <compiler meshdir="{mjcf.parent}/assets"/>
  <worldbody>
    <body name="pillar" mocap="true" pos="{C['P_R']} 0 {C['PILLAR_TOP'] / 2}">
      <geom name="pillar" type="cylinder" size="{C['PILLAR_R']} {C['PILLAR_TOP'] / 2}" rgba="0.85 0.25 0.2 1"/>
    </body>
    <body name="target" mocap="true" pos="{C['P_R'] + C['G_S']} 0 {C['Z0']}">
      <geom name="target" type="sphere" size="0.008" rgba="0.2 0.75 0.3 0.7" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
'''
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "scene_obstacle.xml"
    path.write_text(xml)
    return path


# ------------------------------------------------------------------ the arm, the scenes, the expert
class Arm:
    def __init__(s, scene_xml):
        s.m = m = mujoco.MjModel.from_xml_path(str(scene_xml))
        s.d, s.dk = mujoco.MjData(m), mujoco.MjData(m)
        s.sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        s.pil = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pillar")
        s.mp = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pillar")]
        s.mt = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target")]
        s.lo, s.hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
        s.nsub = int(round(C["T_C"] / m.opt.timestep))

    def jac(s, q):
        """Position of the tip, and a 4x4 task Jacobian: three rows of position, one of pitch, for the first four joints."""
        m, dk = s.m, s.dk
        dk.qpos[:6] = q
        mujoco.mj_kinematics(m, dk)
        mujoco.mj_comPos(m, dk)
        J = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, dk, J, None, s.sid)
        return dk.site_xpos[s.sid].copy(), np.vstack([J[:, :4], [0, 1, 1, 1]])

    def tip(s, q):
        """Where the tip is when the six joints are at q (kinematics only; nothing is simulated)."""
        s.dk.qpos[:6] = q
        mujoco.mj_kinematics(s.m, s.dk)
        return s.dk.site_xpos[s.sid].copy()

    def ik(s, pos, q0, iters=300):
        q = np.array(q0, float)
        for _ in range(iters):
            x, A = s.jac(q)
            e = np.concatenate([pos - x, [C["PITCH"] - q[1:4].sum()]])
            if np.linalg.norm(e) < 1e-8:
                break
            q[:4] = np.clip(q[:4] + np.clip(np.linalg.solve(A.T @ A + 1e-6 * np.eye(4), A.T @ e), -0.2, 0.2), s.lo[:4], s.hi[:4])
        return q, float(np.linalg.norm(e))


def sample_scene(arm, seed):
    """One episode's layout: post P, goal G, start S (all in the plane), the start pose, and the coin."""
    r = np.random.default_rng(seed)
    P = np.array([C["P_R"], 0.0]) + r.uniform(-1, 1, 2) * C["P_JIT"]
    u = P / np.linalg.norm(P)
    n = np.array([-u[1], u[0]])                                       # u: base -> post (forward); n: left
    S = np.array([C["S_R"], 0.0]) + r.uniform(-1, 1, 2) * C["S_JIT"]
    g = r.uniform(-1, 1, 2) * C["G_JIT"]
    G = P + (C["G_S"] + g[0]) * u + g[1] * n
    coin = 1 if r.random() < 0.5 else -1                               # +1: round the post on the left; -1: on the right
    q0, err = arm.ik(np.array([S[0], S[1], C["Z0"]]), QSEED)
    q0[:4] += r.normal(0, C["Q_JIT"], 4)
    return dict(seed=seed, P=P, G=G, S=S, coin=coin, q0=q0, u=u, n=n, ik_err=err)


def aim_point(x, sc, coin):
    """Which waypoint the expert is heading for. It looks only at how far along the tip is (no hidden timer)."""
    s = (x[:2] - sc["P"]) @ sc["u"]
    if s < C["S_F"] - C["EPS"]:
        return sc["P"] + C["S_F"] * sc["u"], 0                                           # 0: towards the fork (same for both coins)
    if s < C["S_A"] - C["EPS"]:
        return sc["P"] + C["S_A"] * sc["u"] + coin * C["D"] * sc["n"], 1                 # 1: leaving the fork, to one side
    if s < C["S_B"] - C["EPS"]:
        return sc["P"] + C["S_B"] * sc["u"] + coin * C["D"] * sc["n"], 2                 # 2: past the post
    return sc["G"], 3                                                                   # 3: back to the goal


def expert(arm, q, sc, coin):
    """The scripted expert. An action is six joint targets. The tip moves in a straight line to the waypoint."""
    x, A = arm.jac(q)
    aim, ph = aim_point(x, sc, coin)
    dxy = aim - x[:2]
    dist = np.linalg.norm(dxy)
    step = min(C["V"] * C["T_C"], C["K_SLOW"] * np.linalg.norm(sc["G"] - x[:2]) + 1e-9, dist)
    a = q.copy()
    e = np.concatenate([dxy / max(dist, 1e-9) * step, [0.5 * (C["Z0"] - x[2]), 0.5 * (C["PITCH"] - q[1:4].sum())]])
    a[:4] = q[:4] + np.linalg.solve(A.T @ A + 1e-6 * np.eye(4), A.T @ e)
    a[4] = 0.0
    a[5] = 0.0
    return np.clip(a, arm.lo, arm.hi), ph


def rollout(arm, sc, policy, r_stop):
    """One closed-loop episode: read the observation, compute, send the command, step the physics."""
    m, d = arm.m, arm.d
    mujoco.mj_resetData(m, d)
    d.qpos[:6] = sc["q0"]
    d.ctrl[:] = sc["q0"]
    d.mocap_pos[arm.mp] = [sc["P"][0], sc["P"][1], C["PILLAR_TOP"] / 2]
    d.mocap_pos[arm.mt] = [sc["G"][0], sc["G"][1], C["Z0"]]
    mujoco.mj_forward(m, d)
    g3 = np.array([sc["G"][0], sc["G"][1], C["Z0"]])
    hit = reached = None
    Q, A, X = [], [], []
    for t in range(C["T_MAX"]):
        q = d.qpos[:6].copy()
        x = d.site_xpos[arm.sid].copy()
        a = np.clip(policy(t, q, sc), arm.lo, arm.hi)
        Q.append(q); A.append(a); X.append(x)
        d.ctrl[:] = a
        for _ in range(arm.nsub):
            mujoco.mj_step(m, d)
            if d.ncon and hit is None and (d.contact.geom[: d.ncon] == arm.pil).any():
                hit = t
        if np.linalg.norm(d.site_xpos[arm.sid] - g3) < r_stop:
            reached = t + 1
            break
    X.append(d.site_xpos[arm.sid].copy())
    out = "success" if (reached and hit is None) else "hit_then_reached" if reached else "hit_stuck" if hit is not None else "timeout"
    return dict(outcome=out, Q=np.array(Q), A=np.array(A), X=np.array(X), sc=sc)


def record_demos(arm, n=200, seed=0):
    """n episodes of the expert. Returns the successful ones (in order) and how many there were of each kind."""
    res = [rollout(arm, sc, lambda t, q, sc_: expert(arm, q, sc_, sc_["coin"])[0], C["R_DEMO"])
           for sc in (sample_scene(arm, seed * 1000003 + s) for s in range(n))]
    ok = [r for r in res if r["outcome"] == "success"]
    for r in ok:
        ph = np.array([aim_point(x, r["sc"], r["sc"]["coin"])[1] for x in r["X"][:-1]])
        r["fork"] = int(np.argmax(ph >= 1))                             # the first step after the fork
    info = dict(episodes=n, expert_success=len(ok), left=sum(r["sc"]["coin"] > 0 for r in res),
                right=sum(r["sc"]["coin"] < 0 for r in res))
    return ok, info


def split(demos):
    n_val = max(2, len(demos) // 10)
    return demos[:-n_val], demos[-n_val:]


def obs_vec(q, sc):
    """The observation: six joint angles, then where the post and the goal are. Ten numbers. No coin."""
    return np.concatenate([q, sc["P"], sc["G"]])


def in_post_frame(xy, sc):
    """Plane coordinates relative to the post: (forward, left), in metres."""
    rel = np.asarray(xy)[..., :2] - sc["P"]
    return np.stack([rel @ sc["u"], rel @ sc["n"]], -1)


# ------------------------------------------------------------------ the two networks and their training
def make_xy(demos, Hh):
    X_, Y_ = [], []
    for r in demos:
        T_ = len(r["Q"])
        A_ = np.vstack([r["A"], np.repeat(r["A"][-1:], Hh, 0)])                     # past the end: repeat the last action
        for t in range(T_):
            X_.append(obs_vec(r["Q"][t], r["sc"]))
            Y_.append(A_[t:t + Hh] - r["Q"][t])                                      # targets relative to the joints now
    return np.array(X_, np.float32), np.array(Y_, np.float32)


class Norm:
    """Standardises observations and actions."""
    def __init__(s, X_=None, Y_=None, arrays=None):
        if arrays is None:
            arrays = dict(xm=X_.mean(0), xs=np.maximum(X_.std(0), 1e-3), ym=Y_.mean(0), ys=np.maximum(Y_.std(0), 1e-3))
        s.arrays = arrays
        s.xm, s.xs, s.ym, s.ys = (arrays[k] for k in ("xm", "xs", "ym", "ys"))

    def x(s, X_): return (X_ - s.xm) / s.xs
    def y(s, Y_): return (Y_ - s.ym) / s.ys
    def yinv(s, Yn): return Yn * s.ys + s.ym


def mlp(i, o):
    L, w = [], C["WIDTH"]
    for k in range(C["DEPTH"]):
        L += [nn.Linear(i if k == 0 else w, w), nn.SiLU()]
    return nn.Sequential(*L, nn.Linear(w, o))


def temb(tau):
    f = torch.exp(torch.arange(16) * (-math.log(1000.0) / 15))
    a = tau[:, None] * 1000.0 * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class FlowNet(nn.Module):
    """Reads a noisy chunk, the generation time tau and the observation; gives back a velocity. tau = 0 is noise, tau = 1 is data."""
    def __init__(s, no, ny):
        super().__init__()
        s.f = mlp(ny + 32 + no, ny)

    def forward(s, x, tau, o):
        return s.f(torch.cat([x, temb(tau), o], 1))


def n_params(net):
    return sum(p.numel() for p in net.parameters())


def train(kind, train_demos, val_demos, steps, seed, every=0, on_step=None):
    """kind: "reg" (one action, squared error) or "flow" (a chunk of H actions, flow matching). Returns a dict."""
    Hh = C["H"] if kind == "flow" else 1
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    Xtr, Ytr = make_xy(train_demos, Hh)
    Xva, Yva = make_xy(val_demos, Hh)
    nm = Norm(Xtr, Ytr)
    X_ = torch.tensor(nm.x(Xtr)); Y_ = torch.tensor(nm.y(Ytr)).flatten(1)
    Xv = torch.tensor(nm.x(Xva)); Yv = torch.tensor(nm.y(Yva)).flatten(1)
    net = FlowNet(X_.shape[1], Y_.shape[1]) if kind == "flow" else mlp(X_.shape[1], Y_.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=C["LR"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=C["LR"] / 50)

    def loss_fn(xb, yb):
        if kind != "flow":
            return ((net(xb) - yb) ** 2).mean()
        eps = torch.randn(yb.shape, generator=g)
        tau = torch.rand(len(yb), generator=g)
        xt = (1 - tau[:, None]) * eps + tau[:, None] * yb                 # a straight path from noise to data
        return ((net(xt, tau, xb) - (yb - eps)) ** 2).mean()              # the target velocity is data minus noise

    t0 = time.perf_counter()
    last = []
    for it in range(steps):
        idx = torch.randint(0, len(X_), (C["BATCH"],), generator=g)
        loss = loss_fn(X_[idx], Y_[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it >= steps - 100:
            last.append(loss.item())
        if every and on_step and (it + 1) % every == 0:
            on_step(it + 1, loss.item())
    sec = time.perf_counter() - t0
    net.eval()
    with torch.no_grad():
        val = float(np.mean([float(loss_fn(Xv, Yv)) for _ in range(8 if kind == "flow" else 1)]))
    info = dict(kind=kind, H=Hh, steps=steps, seconds=round(sec, 2), train_samples=len(X_), params=n_params(net),
                train_loss_last100=float(np.mean(last)), val_loss=val, seed=seed)
    return dict(net=net, norm=nm, info=info, dims=(int(X_.shape[1]), int(Y_.shape[1])))


def new_net(kind, dims):
    net = FlowNet(*dims) if kind == "flow" else mlp(*dims)
    net.eval()
    return net


# ------------------------------------------------------------------ one call of a policy: observation in, actions out
@torch.no_grad()
def answer(net, nm, q, sc):
    """Regression: one network call. Returns one action (6 joint targets)."""
    o = torch.tensor(nm.x(obs_vec(q, sc).astype(np.float32)))[None]
    return q + nm.yinv(net(o).numpy().reshape(1, 6))[0]


@torch.no_grad()
def draw(net, nm, q, sc, g, n_steps=None):
    """The sampler: start from noise, take n_steps Euler steps (one network call each). Returns a chunk (H, 6)."""
    N = C["NFE"] if n_steps is None else n_steps
    o = torch.tensor(nm.x(obs_vec(q, sc).astype(np.float32)))[None]
    y = torch.randn((1, C["H"] * 6), generator=g)
    for i in range(N):                                                   # tau goes from 0 to 1
        y = y + net(y, torch.full((1,), i / N), o) / N
    return q[None] + nm.yinv(y.numpy().reshape(C["H"], 6))


def clock(fn, n, warm=20):
    """Time n calls of fn after `warm` untimed ones. Milliseconds."""
    for _ in range(warm):
        fn()
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000)
    return t


def time_stats(t):
    t = np.asarray(t)
    return dict(calls=len(t), median_ms=round(float(np.median(t)), 3), p95_ms=round(float(np.percentile(t, 95)), 3),
                max_ms=round(float(t.max()), 3))


def turn_of_base(chunk, q):
    """How far the base joint has turned at the chunk's 5th action. Negative: the tip heads left."""
    return float(chunk[KSTEP, 0] - q[0])


def side_step(train_demos):
    """The same quantity in the demonstrations, at their fork: its mean size."""
    return float(np.mean([abs(r["A"][r["fork"] + KSTEP, 0] - r["Q"][r["fork"], 0]) for r in train_demos]))


def tally(dp, ref):
    """Count a list of turns: left (< 0), right (>= 0), and how many are close to zero (|turn| < ref / 4)."""
    dp = np.asarray(dp)
    return dict(n=int(len(dp)), left=int((dp < 0).sum()), right=int((dp >= 0).sum()), between=int((np.abs(dp) < 0.25 * ref).sum()))


def wilson(s, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    ph = s / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]
