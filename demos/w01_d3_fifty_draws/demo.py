#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W1 Demo 3: one fork, fifty draws, one stopwatch (a simulated SO-101 arm and a short post).

    demo.py inspect              versions, the robot model, is there a window, a trained policy, a rehearsal
    demo.py test                 checks that need no screen (under a minute)
    demo.py prepare              record 200 demonstrations, train the two policies -> runs/policy/ (a minute or two)
    demo.py rehearse             prepare, then measure everything once -> runs/rehearsal/ (numbers and pictures)
    demo.py check                compare the rehearsal with the numbers the slides were drawn from
    demo.py show                 in class: the arm is held at the fork; key 1 draws fifty chunks, key 2 shows the stopwatch
    demo.py show --no-window     the same calls and the same numbers, terminal only
    demo.py replay               step through the rehearsal with Enter (if the live demo fails)

The policies are trained before class (`prepare` or `rehearse`). In `show` the fifty calls of the sampler are
made and timed while you watch; they take a few milliseconds in all, and the window then draws the fifty chunks
one after another. Nothing in `show` is replayed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"
RED, GREEN, AMBER = "\033[31m", "\033[32m", "\033[33m"

try:
    import numpy as np
    import torch
    import armfork as af
except ImportError as e:                                                 # pragma: no cover
    sys.exit(f"{e}\nThis demo needs torch, numpy and mujoco: run ../setup.sh (or pip install them).")

CFG = tomllib.loads((HERE / "demo_config.toml").read_text(encoding="utf-8"))
REHEARSAL = HERE / "runs" / "rehearsal"
LIVE = HERE / "runs" / "live"
POLICY = HERE / "runs" / "policy"
SLIDE_DATA = HERE / ".." / ".." / "slides" / "assets" / "w01" / "w01-data.json"

T, DR, TM = CFG["train"], CFG["draws"], CFG["timing"]
N_STEPS = int(CFG["sampler"]["n_steps"])
C = af.SPEC
DEADLINE_MS = C["H_E"] * C["T_C"] * 1000                                 # 8 actions are executed before the next chunk is needed
torch.set_num_threads(int(T["threads"]))

COL_LEFT, COL_RIGHT, COL_INK, COL_DEMO = "#1f77b4", "#e6781e", "#333333", "#9aa5b1"
COL_POST, COL_GOAL = "#d62728", "#2ca02c"


def pct(v: float) -> str:
    return "%.1f%%" % (100 * v) if 0 < v < 0.1 else "%.0f%%" % (100 * v)


def say(s):
    print(f"{DIM}{s}{RESET}", flush=True)


# ------------------------------------------------------------------ the robot model, the scene, the stored policy
def menagerie_or_exit():
    men = af.find_menagerie(CFG["scene"].get("menagerie", ""))
    if men is None:
        sys.exit("The robot model is not here. Get it once (about 20 MB):\n"
                 "    ./present.sh fetch        (or see README: \"The robot model\")\n"
                 "or point MUJOCO_MENAGERIE at an existing checkout of mujoco_menagerie.")
    return men


def load_arm():
    men = menagerie_or_exit()
    return af.Arm(af.write_scene(men, POLICY)), men


def env_info(men=None) -> dict:
    import mujoco
    info = dict(python=sys.version.split()[0], platform=platform.platform(), machine=platform.machine(),
                torch=torch.__version__, numpy=np.__version__, mujoco=mujoco.__version__,
                threads=torch.get_num_threads(), device="cpu")
    try:
        import matplotlib
        info["matplotlib"] = matplotlib.__version__
    except Exception:
        info["matplotlib"] = None
    if men is not None:
        info["menagerie_commit"] = af.git_head(men)
    return info


def prepare(quiet=False, steps_scale=1.0):
    """Record the demonstrations, train the two policies, store them in runs/policy/. Returns what load_policy returns."""
    arm, men = load_arm()
    torch.manual_seed(0)
    if not quiet:
        say(f"{T['demos']} episodes of the scripted expert ...")
    t0 = time.perf_counter()
    demos, dinfo = af.record_demos(arm, int(T["demos"]))
    dinfo["seconds"] = round(time.perf_counter() - t0, 2)
    tr, va = af.split(demos)
    r0 = va[0]                                                            # the fork observation comes from a held-out demonstration
    k = r0["fork"]
    sc = r0["sc"]
    if not quiet:
        print(f"  expert: {dinfo['expert_success']} of {dinfo['episodes']} reach the goal without touching the post; "
              f"{dinfo['left']} went left, {dinfo['right']} went right   ({dinfo['seconds']} s)")

    def tick(name, steps):
        def f(i, loss):
            if not quiet:
                print(f"\r  {name}: step {i:6d} / {steps}   loss {loss:.4f}", end="", flush=True)
        return f
    out = {}
    for kind, name, steps, seed in (("reg", "regression", int(T["steps_regression"] * steps_scale), int(T["seed_regression"])),
                                    ("flow", "sampler", int(T["steps_sampler"] * steps_scale), int(T["seed_sampler"]))):
        out[kind] = af.train(kind, tr, va, steps, seed, every=max(1, steps // 50), on_step=tick(name, steps))
        if not quiet:
            i = out[kind]["info"]
            print(f"\r  {name}: {i['params']:,} parameters, {i['steps']} steps, {i['seconds']:.1f} s, "
                  f"held-out loss {i['val_loss']:.4f}      ")
    task = dict(
        what="W1 Demo 3: the trained policies' companion data (the fork observation, the demonstrations' paths)",
        date=dt.date.today().isoformat(), env=env_info(men), spec={k_: (list(v) if isinstance(v, tuple) else v) for k_, v in C.items()},
        demos=dinfo, training=dict(regression=out["reg"]["info"], sampler=out["flow"]["info"]),
        dims=dict(regression=out["reg"]["dims"], sampler=out["flow"]["dims"]),
        fork=dict(q=r0["Q"][k].tolist(), step=int(k), P=sc["P"].tolist(), G=sc["G"].tolist(), u=sc["u"].tolist(), n=sc["n"].tolist(),
                  tip_before_mm=np.round(af.in_post_frame(r0["X"][: k + 1], sc) * 1000, 1).tolist()),
        side_step_rad=af.side_step(tr),
        demo_paths_mm=[np.round(af.in_post_frame(r["X"][::2], r["sc"]) * 1000).astype(int).tolist() for r in demos],
        demo_coins=[int(r["sc"]["coin"]) for r in demos])
    POLICY.mkdir(parents=True, exist_ok=True)
    torch.save(dict(regression=out["reg"]["net"].state_dict(), sampler=out["flow"]["net"].state_dict(),
                    norm_regression={k_: torch.tensor(v) for k_, v in out["reg"]["norm"].arrays.items()},
                    norm_sampler={k_: torch.tensor(v) for k_, v in out["flow"]["norm"].arrays.items()}), POLICY / "weights.pt")
    (POLICY / "task.json").write_text(json.dumps(task) + "\n", encoding="utf-8")
    return load_policy(arm)


def load_policy(arm=None):
    """The two trained networks and the fork observation, or None when `prepare` has not been run."""
    if not (POLICY / "weights.pt").exists() or not (POLICY / "task.json").exists():
        return None
    task = json.loads((POLICY / "task.json").read_text(encoding="utf-8"))
    w = torch.load(POLICY / "weights.pt", weights_only=True)
    pol = dict(task=task)
    for name, kind in (("regression", "reg"), ("sampler", "flow")):
        net = af.new_net(kind, task["dims"][name])
        net.load_state_dict(w[name])
        pol[name] = (net, af.Norm(arrays={k: v.numpy() for k, v in w["norm_" + name].items()}))
    f = task["fork"]
    pol["q"] = np.array(f["q"])
    pol["sc"] = {k: np.array(f[k]) for k in ("P", "G", "u", "n")}
    pol["ref"] = task["side_step_rad"]
    pol["arm"] = arm if arm is not None else load_arm()[0]
    return pol


def policy_or_exit():
    pol = load_policy()
    if pol is None:
        sys.exit("No trained policy yet: run `prepare` (a minute or two), or `rehearse`.")
    return pol


# ------------------------------------------------------------------ the measurements, shared by show and rehearse
def fifty_calls(pol, g, n):
    """n calls of the sampler on the fork observation, each one timed. Returns chunks (n, H, 6), times in ms, turns."""
    net, nm = pol["sampler"]
    q, sc = pol["q"], pol["sc"]
    chunks, times = [], []
    for _ in range(n):
        t0 = time.perf_counter()
        ch = af.draw(net, nm, q, sc, g, N_STEPS)
        times.append((time.perf_counter() - t0) * 1000)
        chunks.append(ch)
    return np.array(chunks), times, [af.turn_of_base(ch, q) for ch in chunks]


def warm_up(pol):
    net, nm = pol["sampler"]
    gw = torch.Generator().manual_seed(12345)                            # its own noise: the draws that count are not shifted
    for _ in range(int(DR["warm_up"])):
        af.draw(net, nm, pol["q"], pol["sc"], gw, N_STEPS)


def regression_times(pol, n):
    net, nm = pol["regression"]
    return af.clock(lambda: af.answer(net, nm, pol["q"], pol["sc"]), n, warm=int(DR["warm_up"]))


def chunk_paths_mm(pol, chunks):
    """Where the tip would be at each of a chunk's joint targets (kinematics only), relative to the post: (forward, left) in mm."""
    arm, sc = pol["arm"], pol["sc"]
    now = arm.tip(pol["q"])
    out = []
    for ch in chunks:
        pts = np.array([now] + [arm.tip(a) for a in ch])
        out.append(np.round(af.in_post_frame(pts, sc) * 1000, 1))
    return np.array(out)


def hist_edges(ref):
    return np.linspace(-1.5 * ref, 1.5 * ref, 16)


def stopwatch(sampler_ms, regression_ms):
    s, r = af.time_stats(sampler_ms), af.time_stats(regression_ms)
    return dict(sampler=s, regression=r, n_steps=N_STEPS, deadline_ms=DEADLINE_MS,
                slower_than_regression_x=round(s["median_ms"] / r["median_ms"], 1),
                headroom_x=round(DEADLINE_MS / s["median_ms"], 1),
                T_net_ms=round(s["median_ms"] / N_STEPS, 4),
                N_max=int(DEADLINE_MS // (s["median_ms"] / N_STEPS)))


def print_tally(label, ty):
    print(f"\n  {BOLD}{label}{RESET}: {ty['n']} draws at the same fork observation")
    print(f"    head left   {ty['left']:4d}\n    head right  {ty['right']:4d}"
          f"{DIM}      (close to straight ahead: {ty['between']} of them){RESET}")


def print_stopwatch(sw, label="these calls"):
    s, r = sw["sampler"], sw["regression"]
    print(f"\n  {BOLD}the stopwatch{RESET} ({label}; CPU, {torch.get_num_threads()} threads)")
    print(f"    one call of the sampler ({sw['n_steps']} steps):  median {s['median_ms']:.3f} ms   slowest {s['max_ms']:.3f} ms   ({s['calls']} calls)")
    print(f"    one call of regression:           median {r['median_ms']:.3f} ms   slowest {r['max_ms']:.3f} ms   ({r['calls']} calls)")
    print(f"    the sampler is {sw['slower_than_regression_x']} times slower than regression")
    print(f"    deadline {sw['deadline_ms']:.0f} ms ({C['H_E']} actions at {1 / C['T_C']:.0f} Hz): "
          f"{sw['headroom_x']:.0f} times faster than it has to be; at most N = {sw['N_max']:,} steps would fit")


def load_rehearsal():
    p = REHEARSAL / "rehearsal.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def compare_with_rehearsal(ty):
    reh = load_rehearsal()
    if reh is None or reh["config"]["draws"] != CFG["draws"] or reh["config"]["sampler"] != CFG["sampler"]:
        return
    old = reh["fifty"]
    if (old["left"], old["right"]) == (ty["left"], ty["right"]):
        print(f"  {DIM}same counts as the rehearsal ({reh['date']}){RESET}")
    else:
        print(f"  {AMBER}not the rehearsal's counts{RESET} ({reh['date']}: {old['left']} left, {old['right']} right)")


# ------------------------------------------------------------------ the picture (the window and the stored PNGs share it)
def use_fonts(plt):
    f = CFG["window"]["font"]
    plt.rcParams.update({"font.size": f, "axes.titlesize": f + 1, "axes.labelsize": f, "xtick.labelsize": f - 2,
                         "ytick.labelsize": f - 2, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "sans-serif"})


class Scene:
    """Left: the table seen from above. Right: a count of where the chunks head, and (after key 2) the stopwatch."""

    def __init__(self, plt, pol):
        from matplotlib.patches import Circle
        self.plt, self.ref = plt, pol["ref"]
        task = pol["task"]
        w = CFG["window"]
        self.fig = plt.figure(figsize=(w["width_in"], w["height_in"]))
        gs = self.fig.add_gridspec(2, 2, width_ratios=[1.0, 1.05], height_ratios=[1.25, 1.0],
                                   left=0.03, right=0.975, top=0.86, bottom=0.10, wspace=0.12, hspace=0.42)
        self.top, self.hist, self.txt = self.fig.add_subplot(gs[:, 0]), self.fig.add_subplot(gs[0, 1]), self.fig.add_subplot(gs[1, 1])
        a = self.top                                                       # screen x = -left (so that left is on the left), screen y = forward
        for path in task["demo_paths_mm"]:
            p = np.array(path)
            a.plot(-p[:, 1], p[:, 0], color=COL_DEMO, lw=0.8, alpha=0.35, zorder=1)
        a.add_patch(Circle((0, 0), C["PILLAR_R"] * 1000, color=COL_POST, zorder=3))
        g = af.in_post_frame(np.array(task["fork"]["G"]), pol["sc"]) * 1000
        a.add_patch(Circle((-g[1], g[0]), 6, color=COL_GOAL, zorder=3))
        before = np.array(task["fork"]["tip_before_mm"])
        a.plot(-before[:, 1], before[:, 0], color=COL_INK, lw=3, zorder=4, solid_capstyle="round")
        self.now = (-before[-1, 1], before[-1, 0])
        a.scatter([self.now[0]], [self.now[1]], s=130, color="white", edgecolors=COL_INK, linewidths=3, zorder=8)
        f = w["font"] - 4
        a.annotate("the tip of the arm,\nheld at the fork", self.now, xytext=(-72, self.now[1] - 6), fontsize=f, color=COL_INK,
                   ha="left", va="top", arrowprops=dict(arrowstyle="-", color=COL_INK, lw=1))
        a.text(14, 2, "the post", fontsize=f, color=COL_POST, va="center")
        a.text(-g[1] + 10, g[0], "the goal", fontsize=f, color=COL_GOAL, va="center")
        a.text(0, 100, "grey: the 200 demonstrations", fontsize=f, color="#6b7280", ha="center", va="top")
        a.plot([45, 65], [-72, -72], color=COL_INK, lw=2)
        a.text(55, -69, "20 mm", fontsize=f - 1, ha="center", va="bottom", color=COL_INK)
        a.set_xlim(-78, 78); a.set_ylim(-80, 102); a.set_aspect("equal")
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_xlabel("\u2190 left          seen from above          right \u2192", color=COL_INK)
        self.lines = []
        h = self.hist
        self.edges = hist_edges(self.ref)
        mid = (self.edges[:-1] + self.edges[1:]) / 2
        self.bars = h.bar(mid, np.zeros(15), width=(self.edges[1] - self.edges[0]) * 0.92,
                          color=[COL_LEFT if m < 0 else COL_RIGHT for m in mid], zorder=3)
        h.set_xlim(self.edges[0], self.edges[-1]); h.set_ylim(0, 10)
        h.set_xticks([-self.ref, 0, self.ref])
        h.set_xticklabels(["\u2212%.2f\nleft" % self.ref, "0", "+%.2f\nright" % self.ref])
        for v in (-self.ref, self.ref):
            h.axvline(v, color="#999999", lw=1.2, ls=(0, (2, 4)), zorder=1)
        h.set_xlabel("turn of the base joint after 5 actions (rad)", fontsize=w["font"] - 2)
        h.set_ylabel("chunks", fontsize=w["font"] - 2)
        self.count = h.set_title("", loc="left", color=COL_INK, pad=10)
        self.txt.axis("off")
        self.watch = self.txt.text(0.0, 1.0, "", family="monospace", fontsize=w["font"] - 1, va="top", ha="left", color=COL_INK,
                                   bbox=dict(boxstyle="round,pad=0.6", fc="white", ec="#bbbbbb"), transform=self.txt.transAxes)
        self.watch.set_visible(False)
        self.title = self.fig.suptitle("", x=0.03, ha="left", y=0.965, color=COL_INK, fontsize=w["font"] + 3)
        self.clear()

    def say(self, s):
        self.title.set_text(s)

    def clear(self):
        for ln in self.lines:
            ln.remove()
        self.lines = []
        self.dp = []
        for b in self.bars:
            b.set_height(0)
        self.hist.set_ylim(0, 10)
        self.count.set_text("no draws yet")
        self.watch.set_visible(False)
        self.say("One observation: the arm is held at the fork. Nothing is drawn yet.")

    def add(self, path, dp):
        """One more chunk: its path on the left, its turn in the count on the right."""
        col = COL_LEFT if dp < 0 else COL_RIGHT
        (ln,) = self.top.plot(-path[:, 1], path[:, 0], color=col, lw=2.0, alpha=0.75, zorder=6, solid_capstyle="round")
        (dot,) = self.top.plot([-path[-1, 1]], [path[-1, 0]], "o", color=col, ms=5, alpha=0.9, zorder=7)
        self.lines += [ln, dot]
        self.dp.append(dp)
        cnt = np.histogram(np.clip(self.dp, self.edges[0], self.edges[-1]), self.edges)[0]
        for b, c in zip(self.bars, cnt):
            b.set_height(c)
        self.hist.set_ylim(0, max(10, cnt.max() * 1.15))
        ty = af.tally(self.dp, self.ref)
        self.count.set_text(f"{ty['n']} draws:   {ty['left']} head left   ·   {ty['right']} head right")
        self.say(f"Draw {ty['n']}: the same observation, new noise.")

    def done(self, n):
        self.say(f"{n} draws at the same fork. Only the noise changed.")

    def show_watch(self, sw):
        s, r = sw["sampler"], sw["regression"]
        self.watch.set_text(
            f"one call of the sampler ({sw['n_steps']} steps)\n"
            f"   median {s['median_ms']:6.3f} ms    slowest {s['max_ms']:6.3f} ms\n"
            f"one call of regression\n"
            f"   median {r['median_ms']:6.3f} ms    slowest {r['max_ms']:6.3f} ms\n"
            f"deadline: {C['H_E']} actions at {1 / C['T_C']:.0f} Hz = {sw['deadline_ms']:.0f} ms")
        self.watch.set_visible(True)
        self.say(f"The stopwatch: the {s['calls']} calls you just watched, on this CPU.")


def save_pictures(plt, pol, paths, dps, sw, before, out: Path):
    sc = Scene(plt, pol)
    sc.fig.savefig(out / "live_1_the_fork.png", dpi=110)
    for p, d in zip(paths, dps):
        sc.add(p, d)
    sc.done(len(dps))
    sc.fig.savefig(out / "live_2_fifty_draws.png", dpi=110)
    sc.show_watch(sw)
    sc.fig.savefig(out / "live_3_stopwatch.png", dpi=110)
    plt.close(sc.fig)
    # the count of the draws made before class
    w = CFG["window"]
    fig, h = plt.subplots(figsize=(w["width_in"], w["height_in"] * 0.72))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.84, bottom=0.2)
    edges = hist_edges(pol["ref"])
    mid = (edges[:-1] + edges[1:]) / 2
    h.bar(mid, before["hist"], width=(edges[1] - edges[0]) * 0.92, color=[COL_LEFT if m < 0 else COL_RIGHT for m in mid])
    h.set_xticks([-pol["ref"], 0, pol["ref"]])
    h.set_xticklabels(["\u2212%.2f\nleft" % pol["ref"], "0", "+%.2f\nright" % pol["ref"]])
    h.set_xlabel("turn of the base joint after 5 actions (rad)")
    h.set_ylabel("chunks")
    h.set_title(f"{before['n']} draws at the same fork:   {before['left']} head left   ·   {before['right']} head right   ·   "
                f"close to straight ahead: {pct(before['frac_between'])}", loc="left", fontsize=w["font"])
    fig.savefig(out / "before_class_200_draws.png", dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ show
HELP_KEYS = "1 fifty draws   2 the stopwatch   n fifty more (new noise)   r start again   q quit"


def cmd_show(args):
    pol = policy_or_exit()
    n_live = int(DR["n_live"])
    g = torch.Generator().manual_seed(int(DR["seed_live"]))
    state = dict(times=None, batches=0, log=[], sw=None)
    warm_up(pol)

    def run_fifty():
        if state["batches"] == 0:
            g.manual_seed(int(DR["seed_live"]))
        warm_up(pol)
        chunks, times, dps = fifty_calls(pol, g, n_live)
        state["times"], state["batches"] = times, state["batches"] + 1
        ty = af.tally(dps, pol["ref"])
        state["log"].append(dict(batch=state["batches"], tally=ty, turns=[round(v, 4) for v in dps],
                                 total_ms=round(sum(times), 2)))
        print_tally("fifty draws" if state["batches"] == 1 else f"fifty more (batch {state['batches']})", ty)
        if state["batches"] == 1:
            compare_with_rehearsal(ty)
        return chunks, dps

    def run_watch():
        sw = stopwatch(state["times"], regression_times(pol, n_live))
        state["sw"] = sw
        state["log"].append(dict(stopwatch=sw))
        print_stopwatch(sw, f"the {n_live} calls just made")
        return sw

    def finish():
        if not state["log"]:
            return
        LIVE.mkdir(parents=True, exist_ok=True)
        p = LIVE / (dt.datetime.now().strftime("%Y%m%d-%H%M%S") + ".json")
        p.write_text(json.dumps(dict(env=env_info(), config=CFG, runs=state["log"]), indent=1), encoding="utf-8")
        print(f"{DIM}saved {p.relative_to(HERE)}{RESET}")

    plt = None
    if not args.no_window:
        try:
            import matplotlib
            if args.keys:
                matplotlib.use("Agg")                                      # scripted keys: for testing without a screen
            elif CFG["window"].get("backend"):
                matplotlib.use(CFG["window"]["backend"])
            import matplotlib.pyplot as plt
            if not args.keys and matplotlib.get_backend().lower() in ("agg", "pdf", "svg", "ps", "cairo", "template"):
                raise RuntimeError(f"no window backend (matplotlib chose {matplotlib.get_backend()})")
        except Exception as e:
            print(f"{AMBER}no window: {e}{RESET}\nGoing on in the terminal only.")
            plt = None

    if plt is None:                                                        # terminal only: the same calls, the same numbers
        print(f"\n{BOLD}One fork, fifty draws, one stopwatch: terminal only.{RESET} The arm is held at the fork.")
        for label, fn in (("fifty draws", run_fifty), ("the stopwatch", run_watch)):
            try:
                input(f"\nEnter: {label}   (Ctrl-C to stop) ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            fn()
        finish()
        return

    for k in [k for k in plt.rcParams if k.startswith("keymap.")]:        # the window's own shortcuts would fight with ours
        plt.rcParams[k] = []
    plt.rcParams["toolbar"] = "None"
    use_fonts(plt)
    sc = Scene(plt, pol)
    try:
        sc.fig.canvas.manager.set_window_title("W1 Demo 3: one fork, fifty draws")
    except Exception:
        pass
    ctl = dict(pending=None, busy=False, open=True)
    script = list(args.keys.split(",")) if args.keys else None

    def on_key(ev):
        k = (ev.key or "").lower()
        if k in ("q", "escape"):
            ctl["open"] = False
        elif not ctl["busy"] and k in ("1", "2", "n", "r"):
            ctl["pending"] = k
    sc.fig.canvas.mpl_connect("key_press_event", on_key)
    sc.fig.canvas.mpl_connect("close_event", lambda ev: ctl.update(open=False))
    if not script:
        plt.show(block=False)
    print(f"\n{BOLD}Keys, typed in the window:{RESET} {HELP_KEYS}")
    pause = 0.0 if script else float(CFG["live"]["pause_s"])

    def flush(seconds):
        if script:
            return
        sc.fig.canvas.draw_idle()
        sc.fig.canvas.start_event_loop(max(seconds, 0.001))

    step = 0
    while ctl["open"]:
        if script is not None:
            if not script:
                break
            k = script.pop(0)
            if k == "q":
                break
        else:
            k, ctl["pending"] = ctl["pending"], None
        if k == "r":
            state.update(times=None, batches=0, sw=None)
            sc.clear()
        elif k == "1" or (k == "n" and state["batches"] > 0):
            if k == "1":
                state.update(times=None, batches=0, sw=None)
            ctl["busy"] = True
            sc.clear()
            sc.say("Calling the policy ...")
            flush(0.2)
            chunks, dps = run_fifty()
            for p, d in zip(chunk_paths_mm(pol, chunks), dps):
                sc.add(p, d)
                flush(pause)
                if not ctl["open"]:
                    break
            sc.done(len(dps))
            ctl["busy"] = False
        elif k == "2" and state["times"] is not None:
            sc.show_watch(run_watch())
        elif k in ("2", "n"):
            sc.say("Key 1 first: fifty draws.")
        if script is not None and args.snap and k:
            step += 1
            Path(args.snap).mkdir(parents=True, exist_ok=True)
            sc.fig.savefig(Path(args.snap) / f"step{step}_{k}.png", dpi=100)
        flush(0.05)
    plt.close("all")
    finish()


# ------------------------------------------------------------------ prepare, rehearse
def cmd_prepare(args):
    if load_policy_files() and not args.force:
        print("A trained policy is already in runs/policy/ (use --force to train it again).")
        return 0
    t0 = time.perf_counter()
    prepare()
    print(f"wrote runs/policy/   {DIM}({time.perf_counter() - t0:.0f} s in all){RESET}")
    return 0


def load_policy_files():
    return (POLICY / "weights.pt").exists() and (POLICY / "task.json").exists()


def cmd_rehearse(args):
    t_all = time.perf_counter()
    scale = args.steps_scale or 1.0
    pol = prepare(steps_scale=scale)
    task, ref, q = pol["task"], pol["ref"], pol["q"]
    net, nm = pol["sampler"]

    say(f"{DR['n_before']} draws at the fork ...")
    g = torch.Generator().manual_seed(int(DR["seed_before"]))
    dp = np.array([af.turn_of_base(af.draw(net, nm, q, pol["sc"], g, N_STEPS), q) for _ in range(int(DR["n_before"]))])
    ty = af.tally(dp, ref)
    p_left = ty["left"] / ty["n"]
    before = dict(n=ty["n"], left=ty["left"], right=ty["right"], frac_left=round(p_left, 4), wilson95_left=af.wilson(ty["left"], ty["n"]),
                  frac_between=round(ty["between"] / ty["n"], 4), hist=np.histogram(dp, hist_edges(ref))[0].tolist(),
                  mean_rad=round(float(dp.mean()), 4), demo_side_step_rad=round(ref, 4))
    print_tally(f"{ty['n']} draws", ty)
    print(f"    two draws disagree with probability 2 x {p_left:.2f} x {1 - p_left:.2f} = {2 * p_left * (1 - p_left):.3f}")

    say("the fifty draws of the live demo ...")
    warm_up(pol)
    chunks, times50, dps50 = fifty_calls(pol, torch.Generator().manual_seed(int(DR["seed_live"])), int(DR["n_live"]))
    ty50 = af.tally(dps50, ref)
    print_tally("fifty draws", ty50)
    paths = chunk_paths_mm(pol, chunks)
    sw50 = stopwatch(times50, regression_times(pol, int(DR["n_live"])))
    print_stopwatch(sw50, "the fifty calls")

    say("longer timing runs ...")
    gt = torch.Generator().manual_seed(5)
    t_s = af.clock(lambda: af.draw(net, nm, q, pol["sc"], gt, N_STEPS), int(TM["calls_sampler"]), warm=int(DR["warm_up"]))
    sw = stopwatch(t_s, regression_times(pol, int(TM["calls_regression"])))
    sw["hardware"] = f"{platform.machine()}, torch {torch.get_num_threads()} threads, cpu"
    print_stopwatch(sw, "longer runs")

    arm = dict(demos={k: task["demos"][k] for k in ("episodes", "left", "right", "expert_success")}, samples_at_fork=before,
               two_draws_disagree=round(2 * p_left * (1 - p_left), 3), H=C["H"], H_e=C["H_E"], f_c_hz=round(1 / C["T_C"]),
               N=N_STEPS, chunk_covers_ms=C["H"] * C["T_C"] * 1000, deadline_ms=DEADLINE_MS)
    rec = dict(what="W1 Demo 3 rehearsal: one fork, fifty draws, one stopwatch (simulated SO-101; one training run per policy)",
               date=dt.date.today().isoformat(), env=task["env"], config=CFG, steps_scale=scale, training=task["training"],
               arm=arm,
               fifty=dict(ty50, seed=int(DR["seed_live"]), turns_rad=[round(v, 4) for v in dps50], paths_mm=paths.tolist()),
               stopwatch_fifty=sw50, stopwatch=sw,
               draws_before_turns_rad=[round(float(v), 4) for v in dp])
    out = Path(args.out) if args.out else REHEARSAL
    out.mkdir(parents=True, exist_ok=True)
    (out / "rehearsal.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(f"\nwrote {out / 'rehearsal.json'}")
    if not args.no_pictures:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            use_fonts(plt)
            save_pictures(plt, pol, paths, dps50, sw50, before, out)
            print("wrote four pictures: live_1_the_fork.png, live_2_fifty_draws.png, live_3_stopwatch.png, before_class_200_draws.png")
        except Exception as e:
            print(f"{AMBER}no pictures: {e}{RESET}")
    print(f"{DIM}{time.perf_counter() - t_all:.0f} s in all{RESET}")
    return 0


# ------------------------------------------------------------------ check
def _flat(d, pre=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _flat(v, pre + k + ".")
        else:
            yield pre + k, v


def cmd_check(args):
    reh = load_rehearsal()
    if reh is None:
        print("No rehearsal yet: run `rehearse` first.")
        return 1
    if not SLIDE_DATA.exists():
        print("The slide data (slides/assets/w01/w01-data.json) is not here, so there is nothing to compare with.\n"
              "Compare your numbers with the table in the README instead.")
        return 0
    slide = json.loads(SLIDE_DATA.read_text(encoding="utf-8"))["arm"]
    mine = dict(_flat(reh["arm"]))
    same, diff = 0, []
    for k, v in _flat(slide):
        if k not in mine:                                                  # the slides hold more than this demo measures
            continue
        m = mine[k]
        if isinstance(v, list):
            ok = len(v) == len(m) and all(abs(a - b) <= args.tol for a, b in zip(v, m))
        elif isinstance(v, (bool, int)):
            ok = v == m
        else:
            ok = abs(v - m) <= args.tol
        if ok:
            same += 1
        else:
            diff.append((k, v, m))
    e = reh["env"]
    print(f"rehearsal of {reh['date']} ({e['machine']}, torch {e['torch']}, mujoco {e['mujoco']}, {e['threads']} threads) against the slide data")
    print(f"  {slide.get('source', '')}")
    print(f"  {same} numbers agree (tolerance {args.tol:g})")
    for k, v, m in diff:
        print(f"  {AMBER}differs{RESET}  {k}: slides {v}   rehearsal {m}")
    sw = reh["stopwatch"]
    print(f"  {DIM}times are not compared. Rehearsal, medians: regression {sw['regression']['median_ms']} ms, "
          f"sampler {sw['sampler']['median_ms']} ms ({sw['slower_than_regression_x']} times; headroom {sw['headroom_x']} times).{RESET}")
    for name, mch in slide.get("machines", {}).items():
        print(f"  {DIM}slides, {mch['label']}: regression {mch['regression_ms']} ms, sampler {mch['flow_8_steps_ms']} ms "
              f"({mch['slower_than_regression_x']} times; headroom {mch['headroom_x']} times){RESET}")
    f = reh["fifty"]
    print(f"  {DIM}the fifty live draws (not on the slides): {f['left']} left, {f['right']} right{RESET}")
    if not diff:
        print(f"{GREEN}all agree{RESET}")
        return 0
    print("The slides were drawn from other numbers: redraw them from this rehearsal, or find out what changed.")
    return 2


# ------------------------------------------------------------------ replay
def cmd_replay(args):
    reh = load_rehearsal()
    if reh is None:
        print("No rehearsal to replay: run `rehearse` first.")
        return 1
    e = reh["env"]

    def wait(msg):
        if args.all:
            print(f"\n{DIM}-- {msg}{RESET}")
            return
        try:
            input(f"\n{DIM}Enter: {msg}{RESET} ")
        except (EOFError, KeyboardInterrupt):
            print()
            raise SystemExit(0)
    print(f"{BOLD}Replay of the rehearsal of {reh['date']}{RESET} ({e['machine']}, torch {e['torch']}). Nothing is computed now.")
    print("The arm is held at the fork. The policy is called fifty times on that one observation.")
    wait("fifty draws")
    f = reh["fifty"]
    print_tally("fifty draws", f)
    wait("the stopwatch")
    print_stopwatch(reh["stopwatch_fifty"], "the fifty calls of the rehearsal")
    wait("the draws made before class")
    b = reh["arm"]["samples_at_fork"]
    print(f"  {b['n']} draws: {b['left']} head left, {b['right']} head right; close to straight ahead: {pct(b['frac_between'])}")
    print(f"  two draws disagree with probability {reh['arm']['two_draws_disagree']}")
    pics = sorted(p.name for p in REHEARSAL.glob("*.png"))
    if pics:
        print(f"\nPictures in runs/rehearsal/: {', '.join(pics)}")
    return 0


# ------------------------------------------------------------------ inspect, test
def cmd_inspect(args):
    men = af.find_menagerie(CFG["scene"].get("menagerie", ""))
    e = env_info(men)
    print(f"{BOLD}W1 Demo 3: one fork, fifty draws, one stopwatch{RESET}")
    for k, v in e.items():
        if k != "menagerie_commit":
            print(f"  {k:11s} {v}")
    if men is None:
        print(f"  robot model {AMBER}NOT FOUND{RESET} (./present.sh fetch)")
    else:
        c = e.get("menagerie_commit")
        note = "" if c == af.MENAGERIE_COMMIT else f"   {AMBER}the numbers were recorded at {af.MENAGERIE_COMMIT}{RESET}"
        print(f"  robot model found (mujoco_menagerie at {c}){note}")
    try:
        import matplotlib
        if CFG["window"].get("backend"):
            matplotlib.use(CFG["window"]["backend"])
        import matplotlib.pyplot  # noqa: F401
        b = matplotlib.get_backend()
        ok = b.lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template")
        print(f"  window      {'yes' if ok else 'NO'} (matplotlib backend: {b})")
    except Exception as ex:
        print(f"  window      NO ({ex})")
    if load_policy_files():
        t = json.loads((POLICY / "task.json").read_text(encoding="utf-8"))
        r = t["env"]
        print(f"  policy      trained {t['date']} on {r['machine']}, torch {r['torch']}: sampler {t['training']['sampler']['params']:,} "
              f"parameters, regression {t['training']['regression']['params']:,}")
    else:
        print(f"  policy      {AMBER}none yet{RESET} (./present.sh prepare, or rehearse)")
    reh = load_rehearsal()
    if reh is None:
        print("  rehearsal   none yet (./present.sh rehearse)")
    else:
        r = reh["env"]
        print(f"  rehearsal   {reh['date']} on {r['machine']}, torch {r['torch']}, {r['threads']} threads")
        if (r["torch"], r["machine"], r["threads"]) != (e["torch"], e["machine"], e["threads"]):
            print(f"  {AMBER}this machine is not the rehearsal's: the live counts may differ{RESET}")
    print(f"  slide data  {'found' if SLIDE_DATA.exists() else 'not here'}")
    return 0


def cmd_test(args):
    fails = []

    def ok(name, cond, detail=""):
        print(("  ok    " if cond else f"  {RED}FAIL{RESET}  ") + name + (f"   {DIM}{detail}{RESET}" if detail else ""))
        if not cond:
            fails.append(name)
    ty = af.tally([-0.08, -0.07, 0.08, 0.001], 0.08)
    ok("counting left and right", (ty["left"], ty["right"], ty["between"]) == (2, 2, 1))
    ok("Wilson interval", af.wilson(84, 200) == [0.354, 0.489], str(af.wilson(84, 200)))
    ok("the deadline", DEADLINE_MS == 160.0 and C["H"] * C["T_C"] * 1000 == 320.0, f"{DEADLINE_MS:.0f} ms; a chunk covers 320 ms")
    sw = stopwatch([0.27] * 5, [0.026] * 5)
    ok("the stopwatch's arithmetic", (sw["slower_than_regression_x"], sw["headroom_x"], sw["N_max"]) == (10.4, 592.6, 4740),
       f"{sw['slower_than_regression_x']} times slower, {sw['headroom_x']} times headroom, N at most {sw['N_max']}")
    men = af.find_menagerie(CFG["scene"].get("menagerie", ""))
    if men is None:
        print(f"  {AMBER}skip{RESET}  the checks on the arm: the robot model is not here (./present.sh fetch)")
        print(f"\n{len(fails)} failed" if fails else f"\n{GREEN}passed (the part that needs no robot model){RESET}")
        return 1 if fails else 0
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        arm = af.Arm(af.write_scene(men, Path(td)))
    m = arm.m
    ok("the scene: the arm, a post, a goal", (m.nu, m.nq, m.nmocap) == (6, 6, 2), f"{m.nu} actuators, {m.nmocap} mocap bodies")
    demos, info = af.record_demos(arm, 24)
    ok("the expert reaches the goal without touching the post", info["expert_success"] == 24, f"{info['expert_success']} of 24")
    ok("the coin sends it both ways", info["left"] > 0 and info["right"] > 0, f"{info['left']} left, {info['right']} right")
    r = demos[0]
    o = af.obs_vec(r["Q"][0], r["sc"])
    ok("the observation has ten numbers and no coin", o.shape == (10,))
    k = r["fork"]
    d5 = [rr["A"][rr["fork"] + af.KSTEP, 0] - rr["Q"][rr["fork"], 0] for rr in demos]
    agree = sum((d < 0) == (rr["sc"]["coin"] > 0) for d, rr in zip(d5, demos))
    ok("a negative turn of the base joint means left", agree == len(demos), f"{agree} of {len(demos)} demonstrations")
    left = [rr for rr in demos if rr["sc"]["coin"] > 0][0]
    side = af.in_post_frame(left["X"], left["sc"])[:, 1]
    ok("going left passes the post on the left", side[np.argmin(np.abs(af.in_post_frame(left["X"], left["sc"])[:, 0]))] > 0.02)
    tr, va = af.split(demos)
    torch.manual_seed(0)
    a = af.train("flow", tr, va, 40, 2)
    calls = []
    b = af.train("flow", tr, va, 40, 2, every=10, on_step=lambda i, l: calls.append(i))
    same = all(torch.equal(p, q_) for p, q_ in zip(a["net"].parameters(), b["net"].parameters()))
    ok("watching the training does not change it", same and calls == [10, 20, 30, 40])
    q = r["Q"][k]
    g = torch.Generator().manual_seed(1)
    ch = af.draw(a["net"], a["norm"], q, r["sc"], g, N_STEPS)
    ch2 = af.draw(a["net"], a["norm"], q, r["sc"], g, N_STEPS)
    ok("one call gives a chunk of 16 actions for 6 joints", ch.shape == (16, 6) and bool(np.isfinite(ch).all()))
    ok("two calls on the same observation differ (new noise)", not np.allclose(ch, ch2))
    ch3 = af.draw(a["net"], a["norm"], q, r["sc"], torch.Generator().manual_seed(1), N_STEPS)
    ok("the same noise gives the same chunk", np.array_equal(ch, ch3))
    reg = af.train("reg", tr, va, 40, 0)
    act = af.answer(reg["net"], reg["norm"], q, r["sc"])
    ok("regression gives one action", act.shape == (6,) and bool(np.isfinite(act).all()))
    tip = arm.tip(q)
    gap = float(np.linalg.norm(tip - r["X"][k])) * 1000
    ok("kinematics: the held tip is where the simulation had it", gap < 0.5, f"{gap:.3f} mm apart")
    t = af.clock(lambda: af.answer(reg["net"], reg["norm"], q, r["sc"]), 5, warm=2)
    ok("the clock returns one time per call", len(t) == 5 and min(t) > 0)
    print(f"\n{len(fails)} failed" if fails else f"\n{GREEN}all passed{RESET}")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect")
    sub.add_parser("test")
    p = sub.add_parser("prepare")
    p.add_argument("--force", action="store_true", help="train again even if runs/policy/ is there")
    p = sub.add_parser("rehearse")
    p.add_argument("--out", help="write here instead of runs/rehearsal/")
    p.add_argument("--steps-scale", type=float, help="e.g. 0.02: far fewer training steps, to try the command quickly (the numbers are then meaningless)")
    p.add_argument("--no-pictures", action="store_true")
    p = sub.add_parser("check")
    p.add_argument("--tol", type=float, default=5e-4)
    p = sub.add_parser("show")
    p.add_argument("--no-window", action="store_true")
    p.add_argument("--keys", help=argparse.SUPPRESS)                       # e.g. "1,2,q": scripted keys, no screen (for testing)
    p.add_argument("--snap", help=argparse.SUPPRESS)                       # with --keys: save a picture after each key here
    p = sub.add_parser("replay")
    p.add_argument("--all", action="store_true", help="print everything without waiting for Enter")
    args = ap.parse_args()
    fn = dict(inspect=cmd_inspect, test=cmd_test, prepare=cmd_prepare, rehearse=cmd_rehearse, check=cmd_check, show=cmd_show,
              replay=cmd_replay)
    sys.exit(fn[args.cmd](args) or 0)


if __name__ == "__main__":
    main()
