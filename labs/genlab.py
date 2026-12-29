# Copied from the lecturer's private repository by bin/publish_labs.py. Do not edit this copy; changes are overwritten on the next publish.
"""genlab: shared helpers for the lab project of *Generative AI: Principles and Practice of Generative Modeling*.

The task: a simulated SO-101 arm has to reach a goal that lies behind a short post. A scripted
expert goes round the post on the left or on the right; a coin flipped once per episode decides.

Milestone 1 builds these functions one by one in the notebook. Later notebooks load this file
instead of repeating them. The first part (load_arm, simulate, load_lerobot_episodes, fetch) is
the same, character for character, as in labkit.py of the sister course *Predictive AI*; it
depends only on mujoco, numpy and pandas. The policies further down also need PyTorch.

An *episode* (a demonstration or a closed-loop run) is a dict with keys
    t        (K,)      time stamps in seconds
    q        (K, 6)    joint angles reported by the simulator, in radians   -> observation.state
    u        (K, 6)    position targets sent to the actuators, in radians   -> action
    x        (K+1, 3)  position of the gripper tip, in metres; the last row is after the last step
    scene    where the post and the goal were, the start pose and the coin (see sample_scene)
    outcome  "success", "hit_then_reached", "hit_stuck" or "timeout"
"""
import math
import time
import urllib.request
from types import SimpleNamespace

import mujoco
import numpy as np
import pandas as pd

# --- [load_arm]
def load_arm(scene_xml):
    """Load an MJCF scene and collect what the lab needs to know about the arm."""
    m = mujoco.MjModel.from_xml_path(scene_xml)      # what does not change: bodies, joints, actuators
    d = mujoco.MjData(m)                             # what changes: qpos, qvel, ctrl, time
    jid = [m.actuator_trnid[i, 0] for i in range(m.nu)]           # the joint each actuator drives
    arm = SimpleNamespace(
        m=m, d=d, nu=m.nu,
        names=[m.joint(j).name for j in jid],
        qadr=[int(m.jnt_qposadr[j]) for j in jid],                # where each joint sits in qpos
        vadr=[int(m.jnt_dofadr[j]) for j in jid],                 # ... and in qvel
        lo=m.actuator_ctrlrange[:, 0].copy(),
        hi=m.actuator_ctrlrange[:, 1].copy(),
    )
    home = m.key_qpos[0][arm.qadr].copy() if m.nkey > 0 else m.qpos0[arm.qadr].copy()
    span = arm.hi - arm.lo
    arm.home = np.clip(home, arm.lo + 0.15 * span, arm.hi - 0.15 * span)   # keep clear of the joint limits
    return arm

# --- [simulate]
def simulate(arm, u_fn, seconds, q0=None, T_C=0.02):
    """Run the arm for `seconds`. `u_fn(k)` returns the command for control period k.

    Three time scales are involved: the physics timestep (arm.m.opt.timestep), the control
    period T_C (one new command every n_sub physics steps), and the recording interval,
    which here equals T_C. Returns t, q, qd, u.
    """
    m, d = arm.m, arm.d
    n_sub = int(round(T_C / m.opt.timestep))
    mujoco.mj_resetData(m, d)
    d.qpos[arm.qadr] = arm.home if q0 is None else q0
    mujoco.mj_forward(m, d)
    K = int(round(seconds / T_C))
    q, qd, u = np.zeros((K, arm.nu)), np.zeros((K, arm.nu)), np.zeros((K, arm.nu))
    for k in range(K):
        u[k] = np.clip(u_fn(k), arm.lo, arm.hi)
        q[k], qd[k] = d.qpos[arm.qadr], d.qvel[arm.vadr]          # record first, then act
        d.ctrl[:] = u[k]
        for _ in range(n_sub):
            mujoco.mj_step(m, d)                                  # x_{t+1} = f(x_t, u_t)
    return np.arange(K) * T_C, q, qd, u

# --- [load_lerobot_episodes]
def load_lerobot_episodes(parquet):
    """Read a LeRobotDataset parquet file (a path or a URL) into a list of episodes.

    Each episode has t, q (observation.state) and u (action), in the units of the dataset.
    """
    df = pd.read_parquet(parquet)
    out = []
    for _, g in df.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        out.append(dict(t=g["timestamp"].to_numpy(dtype=float),
                        q=np.stack(g["observation.state"].to_numpy()).astype(float),
                        u=np.stack(g["action"].to_numpy()).astype(float)))
    return out

# --- [fetch]
def fetch(url, path, tries=3):
    """Download a file. The server sometimes answers "too many requests", so wait and try again."""
    for k in range(tries):
        try:
            urllib.request.urlretrieve(url, path)
            return True
        except Exception as err:
            print("download failed (%s), attempt %d of %d" % (err, k + 1, tries))
            time.sleep(5 * (k + 1))
    return False

# --- [own imports]
# Everything above is shared with labkit.py of *Predictive AI*. Everything below belongs to this course.
import math
import os

# --- [spec]
# The task. Every number was fixed before any policy was trained.
# Lengths are in metres, angles in radians.
SPEC = dict(
    T_C=0.02,                      # control period: 50 Hz
    Z0=0.04, PITCH=1.5,            # height of the gripper tip; pitch of the gripper (1.5 rad: almost straight down)
    PILLAR_R=0.010, PILLAR_TOP=0.07,                                 # the post: radius and height
    S_R=0.155, P_R=0.22, G_S=0.08, # start and post: distance from the base; goal: distance behind the post
    S_JIT=(0.006, 0.012), P_JIT=(0.008, 0.010), G_JIT=(0.006, 0.012), Q_JIT=0.01,   # what changes between episodes
    S_F=-0.040, S_A=-0.020, S_B=0.055, D=0.045, EPS=0.004,           # way-points of the expert, relative to the post
    V=0.10, K_SLOW=0.25,           # speed of the tip (m/s); how it slows down near the goal
    R_GOAL=0.02, R_DEMO=0.005, T_MAX=250,                            # success radius; where a demonstration stops; step limit
    WIDTH=256, DEPTH=3, BATCH=256, LR=1e-3,                          # the policy network and its training
)
Q_SEED = np.array([0, -0.4, 0.65, 1.2, 0, 0.0])                      # a pose near the start, to start the IK from

# --- [wilson]
def wilson(s, n, z=1.96):
    """95% Wilson interval for s successes out of n trials."""
    if n == 0:
        return [0.0, 1.0]
    ph = s / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]

# --- [write_scene]
def write_scene(scene_xml, path="scene_obstacle.xml", spec=SPEC):
    """Write a scene file that includes the Menagerie scene and adds a post and a goal marker.

    The Menagerie files are not edited. The post and the goal are *mocap* bodies: they have
    no joints, and their positions are set per episode through d.mocap_pos.
    """
    src = os.path.abspath(scene_xml)
    xml = f'''<mujoco model="so101_obstacle">
  <include file="{src}"/>
  <!-- meshdir has to come AFTER the include: so101.xml sets meshdir="assets", which is resolved relative to THIS file. -->
  <compiler meshdir="{os.path.dirname(src)}/assets"/>
  <worldbody>
    <body name="pillar" mocap="true" pos="{spec['P_R']} 0 {spec['PILLAR_TOP'] / 2}">
      <geom name="pillar" type="cylinder" size="{spec['PILLAR_R']} {spec['PILLAR_TOP'] / 2}" rgba="0.85 0.25 0.2 1"/>
    </body>
    <body name="target" mocap="true" pos="{spec['P_R'] + spec['G_S']} 0 {spec['Z0']}">
      <geom name="target" type="sphere" size="0.008" rgba="0.2 0.75 0.3 0.7" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
'''
    with open(path, "w") as f:
        f.write(xml)
    return path

# --- [load_task]
def load_task(scene_xml, spec=SPEC, path="scene_obstacle.xml"):
    """The arm in the obstacle scene: what load_arm returns, plus what the task needs."""
    task = load_arm(write_scene(scene_xml, path, spec))
    m = task.m
    task.spec = spec
    task.n_sub = int(round(spec["T_C"] / m.opt.timestep))            # physics steps per control period
    task.kin = mujoco.MjData(m)                                      # a second state, for kinematics only
    task.tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    task.post = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pillar")
    task.post_mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pillar")]
    task.goal_mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target")]
    return task

# --- [kinematics]
def tip_jacobian(task, q):
    """Where the gripper tip is at joint angles q, and the 4x4 Jacobian of the task.

    Rows: x, y, z of the tip, and the pitch of the gripper (the sum of the three pitch joints).
    Columns: the first four joints. Wrist roll and the gripper itself play no part in the task.
    """
    m, dk = task.m, task.kin
    dk.qpos[task.qadr] = q
    mujoco.mj_kinematics(m, dk)
    mujoco.mj_comPos(m, dk)
    J = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, dk, J, None, task.tip)
    return dk.site_xpos[task.tip].copy(), np.vstack([J[:, task.vadr[:4]], [0, 1, 1, 1]])

def solve_ik(task, pos, q0, iters=300):
    """Joint angles that put the tip at `pos` with the gripper at the pitch of the task."""
    C = task.spec
    q = np.array(q0, float)
    for _ in range(iters):
        x, A = tip_jacobian(task, q)
        e = np.concatenate([pos - x, [C["PITCH"] - q[1:4].sum()]])
        if np.linalg.norm(e) < 1e-8:
            break
        dq = np.linalg.solve(A.T @ A + 1e-6 * np.eye(4), A.T @ e)   # damped least squares
        q[:4] = np.clip(q[:4] + np.clip(dq, -0.2, 0.2), task.lo[:4], task.hi[:4])
    return q, float(np.linalg.norm(e))

# --- [sample_scene]
def sample_scene(task, seed):
    """One scene: where the post, the goal and the start are, and which way the coin fell.

    Everything depends on `seed`, so two episodes are never the same recording.
    """
    C = task.spec
    r = np.random.default_rng(seed)
    post = np.array([C["P_R"], 0.0]) + r.uniform(-1, 1, 2) * C["P_JIT"]
    fwd = post / np.linalg.norm(post)                                # unit vector from the base to the post
    left = np.array([-fwd[1], fwd[0]])                               # unit vector to the left of it (+y side)
    start = np.array([C["S_R"], 0.0]) + r.uniform(-1, 1, 2) * C["S_JIT"]
    g = r.uniform(-1, 1, 2) * C["G_JIT"]
    goal = post + (C["G_S"] + g[0]) * fwd + g[1] * left
    coin = 1 if r.random() < 0.5 else -1                             # +1: round the left side, -1: round the right
    q0, ik_err = solve_ik(task, np.array([start[0], start[1], C["Z0"]]), Q_SEED)
    q0[:4] += r.normal(0, C["Q_JIT"], 4)
    return dict(seed=seed, post=post, goal=goal, start=start, coin=coin, q0=q0, fwd=fwd, left=left, ik_err=ik_err)

# --- [expert]
def aim_point(x, scene, C=SPEC):
    """Which way-point the expert is heading for, and the number of that phase (0 to 3).

    It looks only at how far along the tip is (state feedback: there is no hidden clock).
    Phase 0 heads for the fork point F, which is the same for both coins.
    """
    post, fwd, left, coin = scene["post"], scene["fwd"], scene["left"], scene["coin"]
    s = (x[:2] - post) @ fwd                                         # position of the tip along the base-to-post line
    if s < C["S_F"] - C["EPS"]:
        return post + C["S_F"] * fwd, 0                                              # 0: towards the fork point
    if s < C["S_A"] - C["EPS"]:
        return post + C["S_A"] * fwd + coin * C["D"] * left, 1                       # 1: branch off
    if s < C["S_B"] - C["EPS"]:
        return post + C["S_B"] * fwd + coin * C["D"] * left, 2                       # 2: pass beside the post
    return scene["goal"], 3                                                          # 3: turn back to the goal

def expert(task, q, scene):
    """The scripted expert. Returns the action (six joint targets) and the phase it is in.

    One step of differential inverse kinematics: move the tip in a straight line towards the
    way-point, and pull the height and the pitch back to their set values.
    """
    C = task.spec
    x, A = tip_jacobian(task, q)
    aim, phase = aim_point(x, scene, C)
    dxy = aim - x[:2]
    dist = np.linalg.norm(dxy)
    step = min(C["V"] * C["T_C"], C["K_SLOW"] * np.linalg.norm(scene["goal"] - x[:2]) + 1e-9, dist)
    e = np.concatenate([dxy / max(dist, 1e-9) * step, [0.5 * (C["Z0"] - x[2]), 0.5 * (C["PITCH"] - q[1:4].sum())]])
    a = q.copy()
    a[:4] = q[:4] + np.linalg.solve(A.T @ A + 1e-6 * np.eye(4), A.T @ e)
    a[4] = 0.0
    a[5] = 0.0
    return np.clip(a, task.lo, task.hi), phase

# --- [rollout]
def rollout(task, scene, policy, r_stop=None):
    """One closed-loop episode: read the observation -> compute -> send the command -> step.

    `policy(k, q, scene)` returns six joint targets. Success was defined before anything was
    run: the tip comes within `r_stop` of the goal in at most T_MAX steps, and no part of the
    arm has touched the post before that. A touch does not end the episode; it is recorded.
    """
    m, d, C = task.m, task.d, task.spec
    r_stop = C["R_GOAL"] if r_stop is None else r_stop
    mujoco.mj_resetData(m, d)
    d.qpos[task.qadr] = scene["q0"]
    d.ctrl[:] = scene["q0"]
    d.mocap_pos[task.post_mocap] = [scene["post"][0], scene["post"][1], C["PILLAR_TOP"] / 2]
    d.mocap_pos[task.goal_mocap] = [scene["goal"][0], scene["goal"][1], C["Z0"]]
    mujoco.mj_forward(m, d)
    goal = np.array([scene["goal"][0], scene["goal"][1], C["Z0"]])
    hit, reached, other, side = None, None, 0, 0
    Q, U, X = [], [], []
    for k in range(C["T_MAX"]):
        q = d.qpos[task.qadr].copy()                                 # read the observation
        x = d.site_xpos[task.tip].copy()
        u = np.clip(policy(k, q, scene), task.lo, task.hi)           # compute
        Q.append(q); U.append(u); X.append(x)
        d.ctrl[:] = u                                                # send the command
        for _ in range(task.n_sub):                                  # step
            mujoco.mj_step(m, d)
            if d.ncon:
                touching = int((d.contact.geom[: d.ncon] == task.post).any(1).sum())
                if touching and hit is None:
                    hit = k
                other += d.ncon - touching
        x = d.site_xpos[task.tip]
        if side == 0 and (x[:2] - scene["post"]) @ scene["fwd"] >= 0:                # on which side it passes the post
            side = 1 if (x[:2] - scene["post"]) @ scene["left"] > 0 else -1
        if np.linalg.norm(x - goal) < r_stop:
            reached = k + 1
            break
    X.append(d.site_xpos[task.tip].copy())
    outcome = "success" if (reached and hit is None) else "hit_then_reached" if reached else "hit_stuck" if hit is not None else "timeout"
    return dict(t=np.arange(len(Q)) * C["T_C"], q=np.array(Q), u=np.array(U), x=np.array(X), scene=scene,
                outcome=outcome, hit=hit, reached=reached, side=side, other_contacts=other,
                final=float(np.linalg.norm(d.site_xpos[task.tip] - goal)))

# --- [record_demos]
def record_demos(task, seeds):
    """One demonstration per seed, by the scripted expert. Only successful ones are kept."""
    C = task.spec
    episodes = [rollout(task, sample_scene(task, s), lambda k, q, scene: expert(task, q, scene)[0], C["R_DEMO"]) for s in seeds]
    return [ep for ep in episodes if ep["outcome"] == "success"], len(episodes)

# --- [demos_to_table]
def demos_to_table(episodes):
    """One row per time step. Column names follow the LeRobotDataset convention."""
    rows = []
    for e, ep in enumerate(episodes):
        scene = ep["scene"]
        for k in range(len(ep["q"])):
            rows.append({
                "episode_index": e, "frame_index": k, "timestamp": float(ep["t"][k]),
                "observation.state": ep["q"][k].tolist(),         # what the robot reports (rad)
                "action": ep["u"][k].tolist(),                    # what it was told to do (rad)
                "observation.environment_state": [*scene["post"], *scene["goal"]],   # post x, y and goal x, y (m)
                "coin": scene["coin"],                            # +1 left, -1 right: NOT part of the observation
            })
    return pd.DataFrame(rows)

# --- [fork]
def mark_fork(episodes, C=SPEC):
    """Add to every episode the phase of each step (`phase`) and the first step past the fork point (`fork`)."""
    for ep in episodes:
        ep["phase"] = np.array([aim_point(x, ep["scene"], C)[1] for x in ep["x"][:-1]])
        ep["fork"] = int(np.argmax(ep["phase"] >= 1))
    return episodes

def fork_actions(episodes, n_steps=5):
    """The commanded change of the base joint (action - state, rad per step) in the first steps after the fork.

    Returns the values, the coin of the episode each value comes from, and the same quantity
    during the approach (phase 0), for comparison.
    """
    d_fork, coin, d_approach = [], [], []
    for ep in episodes:
        dpan = ep["u"][:, 0] - ep["q"][:, 0]
        idx = np.where(ep["phase"] == 1)[0][:n_steps]
        d_fork += dpan[idx].tolist()
        coin += [ep["scene"]["coin"]] * len(idx)
        d_approach += dpan[ep["phase"] == 0].tolist()
    return np.array(d_fork), np.array(coin), np.array(d_approach)

# --- [observation]
def observation(q, scene, coin_visible=False):
    """What a policy is allowed to see: six joint angles, post x, y and goal x, y (10 numbers).

    With coin_visible the coin is appended as an eleventh number.
    """
    o = np.concatenate([q, scene["post"], scene["goal"]])
    return np.concatenate([o, [scene["coin"]]]) if coin_visible else o

# --- [coin_probe]
def coin_probe(episodes, offsets=(-2, 0, 1, 2, 3, 4, 6, 8, 12), anchor="fork"):
    """Can the coin be guessed from the observation? A linear classifier per time step.

    For each offset j, take the observation j steps after the anchor (the fork step, or the
    start of the episode), fit least squares on the first 70% of the episodes and count the
    correct guesses on the rest. About 0.5 means the observation says nothing about the coin.
    """
    out = {}
    for j in offsets:
        at = [(ep, (ep["fork"] if anchor == "fork" else 0) + j) for ep in episodes]
        at = [(ep, k) for ep, k in at if 0 <= k < len(ep["q"])]
        if len(at) < 20:
            continue
        X = np.array([observation(ep["q"][k], ep["scene"]) for ep, k in at])
        y = np.array([ep["scene"]["coin"] for ep, k in at], float)
        n_fit = int(0.7 * len(at))
        mu, sd = X[:n_fit].mean(0), X[:n_fit].std(0) + 1e-6
        A = np.hstack([(X[:n_fit] - mu) / sd, np.ones((n_fit, 1))])
        w = np.linalg.lstsq(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ y[:n_fit], rcond=None)[0]
        guess = np.sign(np.hstack([(X[n_fit:] - mu) / sd, np.ones((len(at) - n_fit, 1))]) @ w)
        correct, n = int((guess == y[n_fit:]).sum()), len(at) - n_fit
        out[j] = dict(correct=correct, n=n, acc=round(correct / n, 3), wilson95=wilson(correct, n))
    return out

# --- [torch imports]
import torch
import torch.nn as nn

# --- [training_data]
def make_xy(episodes, H=1, coin_visible=False):
    """Training pairs. Input: the observation. Target: the next H commands, relative to the present joint angles."""
    X, Y = [], []
    for ep in episodes:
        K = len(ep["q"])
        U = np.vstack([ep["u"], np.repeat(ep["u"][-1:], H, 0)])     # past the end of the episode: repeat the last command
        for k in range(K):
            X.append(observation(ep["q"][k], ep["scene"], coin_visible))
            Y.append(U[k:k + H] - ep["q"][k])
    return np.array(X, np.float32), np.array(Y, np.float32)

class Norm:
    """Standardise observations and actions with the statistics of the training set.

    Every (step of the chunk, joint) has its own mean and standard deviation; the
    standard deviation is not allowed below 1e-3 rad.
    """
    def __init__(self, X, Y):
        self.xm, self.xs = X.mean(0), np.maximum(X.std(0), 1e-3)
        self.ym, self.ys = Y.mean(0), np.maximum(Y.std(0), 1e-3)
    def x(self, X): return (X - self.xm) / self.xs
    def y(self, Y): return (Y - self.ym) / self.ys
    def yinv(self, Yn): return Yn * self.ys + self.ym

# --- [train_regression]
def mlp(n_in, n_out, C=SPEC):
    layers = []
    for k in range(C["DEPTH"]):
        layers += [nn.Linear(n_in if k == 0 else C["WIDTH"], C["WIDTH"]), nn.SiLU()]
    return nn.Sequential(*layers, nn.Linear(C["WIDTH"], n_out))

def train_regression(train, val, coin_visible=False, H=1, steps=10000, seed=0, C=SPEC):
    """Fit a small MLP by mean squared error. Returns the network, the normaliser and a few numbers.

    `open_loop_rmse` is the error of the first predicted command on the held-out
    demonstrations `val`, in radians: how close the policy is to the expert when it is
    shown the expert's own observations.
    """
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    Xtr, Ytr = make_xy(train, H, coin_visible)
    Xva, Yva = make_xy(val, H, coin_visible)
    norm = Norm(Xtr, Ytr)
    X, Y = torch.tensor(norm.x(Xtr)), torch.tensor(norm.y(Ytr)).flatten(1)
    Xv, Yv = torch.tensor(norm.x(Xva)), torch.tensor(norm.y(Yva)).flatten(1)
    net = mlp(X.shape[1], Y.shape[1], C)
    opt = torch.optim.Adam(net.parameters(), lr=C["LR"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=C["LR"] / 50)
    t0 = time.perf_counter()
    last = []
    for it in range(steps):
        idx = torch.randint(0, len(X), (C["BATCH"],), generator=g)
        loss = ((net(X[idx]) - Y[idx]) ** 2).mean()                  # mean squared error, in normalised units
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it >= steps - 100:
            last.append(loss.item())
    seconds = time.perf_counter() - t0
    net.eval()
    with torch.no_grad():
        val_loss = float(((net(Xv) - Yv) ** 2).mean())
        pred = norm.yinv(net(Xv).numpy().reshape(len(Xv), H, 6))
        open_loop = float(np.sqrt(np.mean((pred[:, 0, :4] - Yva[:, 0, :4]) ** 2)))
    info = dict(coin_visible=coin_visible, H=H, steps=steps, seed=seed, seconds=round(seconds, 2), train_samples=len(X),
                params=sum(p.numel() for p in net.parameters()), train_loss_last100=float(np.mean(last)), val_loss=val_loss,
                open_loop_rmse=open_loop)
    return net, norm, info

# --- [policy]
class RegressionPolicy:
    """A trained regression network as a policy: one observation in, one action out (H = H_e = 1, N = 1).

    `plan` is the part that is timed for T_gen: from the observation to the action.
    """
    def __init__(self, net, norm, coin_visible=False):
        self.net, self.norm, self.coin_visible, self.times = net, norm, coin_visible, []
    def plan(self, q, scene):
        t0 = time.perf_counter()
        with torch.no_grad():
            o = torch.tensor(self.norm.x(observation(q, scene, self.coin_visible).astype(np.float32)))[None]
            y = self.net(o)
            chunk = q[None] + self.norm.yinv(y.numpy().reshape(-1, 6))      # back to joint targets, in radians
        self.times.append(time.perf_counter() - t0)
        return chunk
    def __call__(self, k, q, scene):
        return self.plan(q, scene)[0]

# --- [evaluate]
def evaluate(task, policy, seeds):
    """Run the policy in closed loop, one scene per seed, and count. Returns the counts and the episodes."""
    episodes = [rollout(task, sample_scene(task, s), policy) for s in seeds]
    n = len(episodes)
    s = sum(ep["outcome"] == "success" for ep in episodes)
    passed = [(ep["side"], ep["scene"]["coin"]) for ep in episodes if ep["side"] != 0]
    outcomes = {}
    for ep in episodes:
        outcomes[ep["outcome"]] = outcomes.get(ep["outcome"], 0) + 1
    out = dict(n=n, success=s, wilson95=wilson(s, n), outcomes=outcomes,
               passed_left=sum(a == 1 for a, _ in passed), passed_right=sum(a == -1 for a, _ in passed),
               side_matches_coin=sum(a == b for a, b in passed), never_passed_post=n - len(passed),
               steps_median_success=None if s == 0 else float(np.median([ep["reached"] for ep in episodes if ep["outcome"] == "success"])))
    return out, episodes

# --- [output_at_fork]
def output_at_fork(policy, episodes, offsets=(0, 1, 2, 5)):
    """What the policy outputs on the demonstrations' own observations at the fork step and a few steps later.

    Compares the size of the predicted change of the base joint with the expert's. A ratio
    near 0 means the policy outputs the average of left and right; near 1, it has picked a side.
    """
    out = {}
    for j in offsets:
        pred, ex = [], []
        for ep in episodes:
            k = ep["fork"] + j
            pred.append(float(policy.plan(ep["q"][k], ep["scene"])[0, 0] - ep["q"][k, 0]))
            ex.append(float(ep["u"][k, 0] - ep["q"][k, 0]))
        pred, ex = np.array(pred), np.array(ex)
        out[j] = dict(mean_abs_pred=float(np.abs(pred).mean()), mean_abs_expert=float(np.abs(ex).mean()),
                      ratio=float(np.abs(pred).mean() / np.abs(ex).mean()), sign_agrees=float(np.mean(np.sign(pred) == np.sign(ex))))
    policy.times = []
    return out

# --- [pushed]
def pushed(task, policy, direction):
    """Wrap a policy so that it is pushed once, at the fork step.

    At the first step past the fork point the policy's command is replaced by the step the
    expert would take towards one side: `direction` +1 is a push to the left, -1 to the right.
    Only that one command is replaced. From the next step on the policy decides again.
    """
    state = {}
    def wrapped(k, q, scene):
        if k == 0:
            state["done"] = False
        if not state["done"]:
            x, _ = tip_jacobian(task, q)
            if aim_point(x, scene, task.spec)[1] >= 1:               # the first step past the fork point
                state["done"] = True
                return expert(task, q, dict(scene, coin=direction))[0]
        return policy(k, q, scene)
    return wrapped

# --- [time_policy]
def time_policy(task, policy, seed, n=300, warm=20):
    """T_gen: time `plan` n times on one observation, after a warm-up. Milliseconds."""
    scene = sample_scene(task, seed)
    q = scene["q0"]
    for _ in range(warm):
        policy.plan(q, scene)
    policy.times = []
    for _ in range(n):
        policy.plan(q, scene)
    ms = np.array(policy.times) * 1000
    policy.times = []
    return dict(calls=n, median_ms=round(float(np.median(ms)), 3), p95_ms=round(float(np.percentile(ms, 95)), 3), max_ms=round(float(ms.max()), 3))

# --- [chunk_exec]
class ChunkExec:
    """Turn a planner (observation in, a chunk of H commands out) into a closed-loop policy.

    Without `ensemble_m`: a new chunk is generated every `He` steps and its first `He`
    commands are executed in order. In between, the policy does not look at the observation.

    With `ensemble_m` (temporal ensembling): a new chunk is generated at every step. The
    command at step k is a weighted average of what every chunk that still covers step k
    predicted for it, with weights w_i = exp(-m * i); i = 0 is the oldest of those chunks.
    """
    def __init__(self, plan, H, He, ensemble_m=None):
        self.plan, self.H, self.He, self.m = plan, H, He, ensemble_m
    def __call__(self, k, q, scene):
        if k == 0:                                                   # a new episode: forget everything
            self.buf, self.i, self.hist = None, 0, []
            if hasattr(self.plan, "new_episode"):
                self.plan.new_episode()
        if self.m is None:
            if self.buf is None or self.i >= self.He:
                self.buf, self.i = self.plan(q, scene), 0            # look, and generate a new chunk
            u = self.buf[min(self.i, self.H - 1)]
            self.i += 1
            return u
        self.hist.append((k, self.plan(q, scene)))
        self.hist = [(k0, c) for k0, c in self.hist if k - k0 < self.H]
        preds = np.array([c[k - k0] for k0, c in self.hist])         # the oldest chunk first
        w = np.exp(-self.m * np.arange(len(preds)))
        return (w[:, None] * preds).sum(0) / w.sum()

# --- [reg_plan]
class RegPlan:
    """A regression network as a planner: one observation in, H joint targets out. Nothing is sampled."""
    def __init__(self, net, norm, H, coin_visible=False):
        self.net, self.norm, self.H, self.coin_visible, self.times = net, norm, H, coin_visible, []
    def __call__(self, q, scene):
        t0 = time.perf_counter()
        with torch.no_grad():
            o = torch.tensor(self.norm.x(observation(q, scene, self.coin_visible).astype(np.float32)))[None]
            chunk = q[None] + self.norm.yinv(self.net(o).numpy().reshape(self.H, 6))
        self.times.append(time.perf_counter() - t0)
        return chunk
    plan = __call__                                                  # the name that time_policy calls

# --- [fork_chunks]
def chunk_crosses_fork(episodes, H):
    """One flag per training row (in the order of make_xy): True where the observation cannot
    yet tell the coin (the row is at or before the fork step) while the H-step target already
    reaches past the fork step. For H = 1 that is the fork step itself."""
    return np.concatenate([[k <= ep["fork"] and (k + H - 1 > ep["fork"] or (H == 1 and k == ep["fork"]))
                            for k in range(len(ep["q"]))] for ep in episodes])

def side_signal(chunk, q, j=7):
    """How far the chunk has turned the base joint by its step j, in radians. Positive is to the right."""
    return float(chunk[j, 0] - q[0])

def fork_chunks(plan, episodes, n_each=1, j=7):
    """What a planner outputs at the fork step of every demonstration, reduced to one number per
    chunk (side_signal). `ratio` compares its mean size with the expert's. A chunk counts as
    `middle` when the number is less than half the expert's mean size, otherwise as left or right."""
    expert_sig = np.array([ep["u"][min(ep["fork"] + j, len(ep["u"]) - 1), 0] - ep["q"][ep["fork"], 0] for ep in episodes])
    mag = float(np.abs(expert_sig).mean())
    sig = []
    for ep in episodes:
        k = ep["fork"]
        for _ in range(n_each):
            sig.append(side_signal(plan(ep["q"][k], ep["scene"]), ep["q"][k], j))
    sig = np.array(sig)
    mid = np.abs(sig) < 0.5 * mag
    return dict(n=len(sig), ratio=round(float(np.abs(sig).mean() / mag), 3), middle=round(float(mid.mean()), 3),
                left=round(float(((sig < 0) & ~mid).mean()), 3), right=round(float(((sig > 0) & ~mid).mean()), 3))

# --- [cvae]
class CVAE(nn.Module):
    """A conditional VAE for action chunks, with the parts of ACT in a small MLP version.

    encoder  q(z | o, A): observation and the demonstrated chunk in, mean and log-variance of z out
    decoder  the policy:  observation and z in, a chunk out
    prior    p(z) = N(0, I); it does not look at the observation
    """
    def __init__(self, n_o, n_y, n_z):
        super().__init__()
        self.enc, self.dec, self.n_z = mlp(n_o + n_y, 2 * n_z), mlp(n_o + n_z, n_y), n_z
    def encode(self, o, y):
        mu, logvar = self.enc(torch.cat([o, y], 1)).chunk(2, 1)
        return mu, logvar.clamp(-12, 6)
    def decode(self, o, z):
        return self.dec(torch.cat([o, z], 1))

def kl_normal(mu, logvar):
    """KL( N(mu, diag exp(logvar)) || N(0, I) ) for every row, in nats."""
    return 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).sum(1)

# --- [train_cvae]
def train_cvae(train, beta, seed=0, H=16, n_z=2, steps=10000, C=SPEC):
    """Train the CVAE on demonstrations. Loss: squared reconstruction error + beta * KL.

    The reconstruction error is summed over the H * 6 normalised numbers of a chunk, so
    `beta` is the price of one nat of KL in those units. The numbers returned are averages
    over the last 100 training steps: the reconstruction error per number, and the KL in nats.
    """
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    Xtr, Ytr = make_xy(train, H, False)
    norm = Norm(Xtr, Ytr)
    X, Y = torch.tensor(norm.x(Xtr)), torch.tensor(norm.y(Ytr)).flatten(1)
    net = CVAE(X.shape[1], Y.shape[1], n_z)
    opt = torch.optim.Adam(net.parameters(), lr=C["LR"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=C["LR"] / 50)
    t0, last = time.perf_counter(), []
    for it in range(steps):
        idx = torch.randint(0, len(X), (C["BATCH"],), generator=g)
        mu, logvar = net.encode(X[idx], Y[idx])                      # the encoder looks at the answer
        z = mu + (0.5 * logvar).exp() * torch.randn(mu.shape, generator=g)      # reparameterization
        rec = ((net.decode(X[idx], z) - Y[idx]) ** 2).sum(1).mean()  # reconstruction
        kl = kl_normal(mu, logvar).mean()                            # the price of what the encoder said
        loss = rec + beta * kl
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it >= steps - 100:
            last.append((rec.item() / Y.shape[1], kl.item()))
    net.eval()
    info = dict(beta=beta, seed=seed, H=H, n_z=n_z, steps=steps, seconds=round(time.perf_counter() - t0, 2),
                params=sum(p.numel() for p in net.parameters()),
                recon_mse_per_dim=float(np.mean([a for a, _ in last])), kl_nats=float(np.mean([b for _, b in last])))
    return net, norm, info

# --- [cvae_plan]
class CVAEPlan:
    """The decoder of a trained CVAE as a planner. The encoder is not used: there is no answer to show it.

    mode "zero":    z = 0, the mean of the prior (what ACT does at test time)
    mode "chunk":   a new z from the prior for every chunk
    mode "episode": one z from the prior per episode, kept for all its chunks
    A `z` passed in the call overrides the mode.
    """
    def __init__(self, net, norm, mode, H, seed=99):
        self.net, self.norm, self.mode, self.H, self.times = net, norm, mode, H, []
        self.g, self.z_ep = torch.Generator().manual_seed(seed), None
    def new_episode(self):
        self.z_ep = torch.randn((1, self.net.n_z), generator=self.g)
    def __call__(self, q, scene, z=None):
        t0 = time.perf_counter()
        with torch.no_grad():
            o = torch.tensor(self.norm.x(observation(q, scene).astype(np.float32)))[None]
            if z is None:
                z = (torch.zeros((1, self.net.n_z)) if self.mode == "zero" else self.z_ep if self.mode == "episode"
                     else torch.randn((1, self.net.n_z), generator=self.g))
            chunk = q[None] + self.norm.yinv(self.net.decode(o, z).numpy().reshape(self.H, 6))
        self.times.append(time.perf_counter() - t0)
        return chunk
    plan = __call__                                                  # the name that time_policy calls

# --- [latent_stats]
def encode_rows(net, norm, episodes, H):
    """Run the encoder on every training row of `episodes`. Returns its mean (rows, n_z) and the KL of every row in nats."""
    X, Y = make_xy(episodes, H, False)
    with torch.no_grad():
        mu, logvar = net.encode(torch.tensor(norm.x(X)), torch.tensor(norm.y(Y)).flatten(1))
    return mu.numpy(), kl_normal(mu, logvar).numpy()

def encode_fork(net, norm, episodes, H):
    """The encoder's mean of z on the fork-step row of every episode: (episodes, n_z)."""
    X = np.array([observation(ep["q"][ep["fork"]], ep["scene"]) for ep in episodes], np.float32)
    Y = np.array([np.vstack([ep["u"], np.repeat(ep["u"][-1:], H, 0)])[ep["fork"]:ep["fork"] + H] - ep["q"][ep["fork"]] for ep in episodes], np.float32)
    with torch.no_grad():
        return net.encode(torch.tensor(norm.x(X)), torch.tensor(norm.y(Y)).flatten(1))[0].numpy()

def coin_from_z(mu_fork, episodes, fit=0.7):
    """Guess the coin from z alone: fit a straight line on the first 70% of the episodes, count on the rest."""
    coin = np.array([ep["scene"]["coin"] for ep in episodes], float)
    n_fit = int(fit * len(episodes))
    A = np.hstack([mu_fork[:n_fit], np.ones((n_fit, 1))])
    w = np.linalg.lstsq(A.T @ A + 1e-6 * np.eye(A.shape[1]), A.T @ coin[:n_fit], rcond=None)[0]
    guess = np.sign(np.hstack([mu_fork[n_fit:], np.ones((len(episodes) - n_fit, 1))]) @ w)
    return dict(correct=int((guess == coin[n_fit:]).sum()), n=len(episodes) - n_fit)

# --- [real_chunks]
def real_xy(episodes, H):
    """Training pairs from a LeRobot recording: the joint state in, the next H commands out, relative to the state."""
    X, Y = [], []
    for ep in episodes:
        U = np.vstack([ep["u"], np.repeat(ep["u"][-1:], H, 0)])
        for k in range(len(ep["q"])):
            X.append(ep["q"][k]); Y.append(U[k:k + H] - ep["q"][k])
    return np.array(X, np.float32), np.array(Y, np.float32)

def train_arrays(Xtr, Ytr, steps=10000, seed=0, C=SPEC):
    """The training loop of train_regression on plain arrays. Returns the network and the normaliser."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    norm = Norm(Xtr, Ytr)
    X, Y = torch.tensor(norm.x(Xtr)), torch.tensor(norm.y(Ytr)).flatten(1)
    net = mlp(X.shape[1], Y.shape[1], C)
    opt = torch.optim.Adam(net.parameters(), lr=C["LR"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=C["LR"] / 50)
    for it in range(steps):
        idx = torch.randint(0, len(X), (C["BATCH"],), generator=g)
        loss = ((net(X[idx]) - Y[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    return net, norm
# --- [end]
