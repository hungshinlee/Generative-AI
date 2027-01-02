#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W1 Demo 1: three models on a forked road (synthetic data in two dimensions).

    demo.py inspect              versions, threads, is there a window, is there a rehearsal
    demo.py test                 a few checks that need no screen (a few seconds)
    demo.py rehearse             train every model once; write runs/rehearsal/ (numbers and pictures)
    demo.py check                compare the rehearsal with the numbers the slides were drawn from
    demo.py show                 the live half: the data, then one network trained while you watch
    demo.py show --no-window     the same training and the same numbers, terminal only
    demo.py replay               step through the rehearsal with Enter (if the live demo fails)

The live half trains the regression network (key 1) and a network ten times larger (key 2).
The mixture and the sampler are trained by `rehearse`; in class their pictures are shown, not re-run.
Everything in `show` is computed while you watch: nothing is replayed.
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

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import forkroad as fr  # noqa: E402

BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"
RED, GREEN, AMBER = "\033[31m", "\033[32m", "\033[33m"

CFG = tomllib.loads((HERE / "demo_config.toml").read_text(encoding="utf-8"))
REHEARSAL = HERE / "runs" / "rehearsal"
LIVE = HERE / "runs" / "live"
SLIDE_DATA = HERE / ".." / ".." / "slides" / "assets" / "w01" / "w01-data.json"

D, T, RD, RG, MX, SM = (CFG[k] for k in ("data", "train", "read", "regression", "mixture", "sampler"))
torch.set_num_threads(int(T["threads"]))

COL_DATA, COL_SMALL, COL_LARGE, COL_INK = "#7fb2d9", "#d62728", "#111111", "#333333"
COL_A, COL_B = "#2ca02c", "#9467bd"


def key_of(v: float) -> str:
    return "%g" % v


def pct(v: float) -> str:
    return "%.1f%%" % (100 * v) if 0 < v < 0.1 else "%.0f%%" % (100 * v)


# ------------------------------------------------------------------ data and training, shared by every command
def held_out():
    g = torch.Generator().manual_seed(int(D["test_seed"]))
    return fr.sample(int(D["n_test"]), g, D["noise"], D["p_plus"])


def shown_points():
    g = torch.Generator().manual_seed(int(D["shown_seed"]))
    c, x = fr.sample(int(D["n_shown"]), g, D["noise"], D["p_plus"])
    return c.squeeze(1).tolist(), x.squeeze(1).tolist()


def grid():
    n = int(CFG["live"]["grid"])
    return [-1 + 2 * i / (n - 1) for i in range(n)]


@torch.no_grad()
def line_of(model, xs):
    return model(torch.tensor([[v] for v in xs])).squeeze(1).tolist()


def train_regression(which: str, loss: str | None = None, seed: int | None = None, steps: int | None = None,
                     every: int = 0, on_step=None, model=None):
    """which: "small" or "large". Returns (model, seconds)."""
    width = RG["small_width"] if which == "small" else RG["large_width"]
    seed = RG["seed"] if seed is None else seed
    if model is None:
        model = fr.new_regression(int(width), seed)
    secs, _ = fr.fit(model, fr.REG_LOSSES[loss or RG["loss"]], seed, steps or int(T["steps"]), int(T["batch"]),
                     T["lr"], D["noise"], D["p_plus"], every=every, on_step=on_step)
    return model, secs


def report(model, te):
    return fr.regression_report(model, RD["points"], te[0], te[1], RD["at"], RD["half_window"], RD["within"])


def env_info() -> dict:
    import numpy
    info = dict(python=sys.version.split()[0], platform=platform.platform(), machine=platform.machine(),
                torch=torch.__version__, numpy=numpy.__version__, threads=torch.get_num_threads(), device="cpu")
    try:
        import matplotlib
        info["matplotlib"] = matplotlib.__version__
    except Exception:                                                     # the terminal-only paths do not need it
        info["matplotlib"] = None
    return info


def table_rows(small: dict, large: dict | None):
    """The rows of the table shown after key 2 (and printed in the terminal)."""
    rows = [("small", small)]
    if large is not None:
        rows.append(("ten times larger", large))
    out = []
    for name, r in rows:
        out.append((name, "{:,}".format(r["params"]), "%.3f" % r["pred_at"], pct(r["data_within_of_pred"]),
                    "%.4f" % r["val_mse"]))
    if large is not None:
        out.append(("best single answer", "", "%.3f" % fr.conditional_mean(RD["at"], D["p_plus"]), "",
                    "%.4f" % fr.best_single_answer_mse(D["noise"], D["p_plus"])))
    return out


def print_table(small: dict, large: dict | None):
    at = RD["at"]
    print()
    print(f"  {BOLD}at c = {at:g}{RESET}"
          f"{DIM}   (held-out points near it: {small['n_test_near']}){RESET}")
    head = ("", "parameters", "its answer", f"data within {RD['within']:g}", "held-out error")
    rows = [head] + table_rows(small, large)
    w = [max(len(r[i]) for r in rows) for i in range(5)]
    for k, r in enumerate(rows):
        line = "  " + r[0].ljust(w[0]) + "".join("   " + r[i].rjust(w[i]) for i in range(1, 5))
        print((DIM + line + RESET) if k == 0 else line)
    print()


def print_answers(name: str, r: dict, secs: float):
    print(f"\n  {BOLD}{name}{RESET}: {r['params']:,} parameters, trained in {secs:.1f} s")
    for k, v in r["pred_at_c"].items():
        print(f"    c = {float(k):5.2f}   its answer  {v:7.4f}")


def load_rehearsal():
    p = REHEARSAL / "rehearsal.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def compare_with_rehearsal(which: str, r: dict):
    """After a live run: say whether the numbers are the rehearsal's."""
    reh = load_rehearsal()
    if reh is None or (RG["loss"], D["p_plus"]) != (reh["config"]["regression"]["loss"], reh["config"]["data"]["p_plus"]):
        return
    old = reh["toy"]["small" if which == "small" else "ten_x"]
    same = all(abs(old["pred_at_c"][k] - v) < 5e-5 for k, v in r["pred_at_c"].items()) and abs(old["val_mse"] - r["val_mse"]) < 5e-5
    if same:
        print(f"  {DIM}same numbers as the rehearsal ({reh['date']}){RESET}")
    else:
        print(f"  {AMBER}not the rehearsal's numbers{RESET} ({reh['date']}: "
              + ", ".join(f"c = {k}: {v}" for k, v in old["pred_at_c"].items()) + f"; held-out error {old['val_mse']})")


# ------------------------------------------------------------------ the picture (the window and the stored PNGs share it)
def use_fonts(plt):
    f = CFG["window"]["font"]
    plt.rcParams.update({"font.size": f, "axes.titlesize": f + 3, "axes.labelsize": f + 1, "xtick.labelsize": f - 2,
                         "ytick.labelsize": f - 2, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "sans-serif"})


def road_axes(ax, pts, labels=True):
    ax.scatter(pts[0], pts[1], s=7, color=COL_DATA, alpha=0.35, linewidths=0, zorder=1, rasterized=True)
    ax.axvline(0, color="#999999", lw=1.2, ls=(0, (2, 4)), zorder=0)
    ax.set_xlim(-1.03, 1.03)
    ax.set_ylim(-1.3, 1.3)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xticklabels(["\u22121.0", "\u22120.5", "0\nthe fork", "0.5", "1.0"])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    if labels:
        ax.set_xlabel("where you are on the road,  c")
        ax.set_ylabel("which way you go,  x")


class Scene:
    """The first half: the data, the small network's line, then the large network's line and the table."""

    def __init__(self, plt, pts):
        self.plt = plt
        w = CFG["window"]
        self.fig, self.ax = plt.subplots(figsize=(w["width_in"], w["height_in"]))
        self.fig.subplots_adjust(left=0.09, right=0.98, top=0.90, bottom=0.15)
        road_axes(self.ax, pts)
        self.xs = grid()
        (self.l_small,) = self.ax.plot([], [], color=COL_SMALL, lw=4.5, zorder=4, solid_capstyle="round")
        (self.l_large,) = self.ax.plot([], [], color=COL_LARGE, lw=2.6, ls=(0, (5, 3)), zorder=5)
        self.marks = self.ax.scatter([], [], s=90, color="white", edgecolors=COL_SMALL, linewidths=2.5, zorder=6)
        self.title = self.ax.set_title("", loc="left", color=COL_INK, pad=14)
        mono = dict(family="monospace", fontsize=w["font"] - 2, va="bottom", ha="left", color=COL_INK, zorder=7,
                    bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#bbbbbb", alpha=0.96))
        self.box_small = self.ax.text(-0.99, -1.25, "", **mono)
        mono2 = dict(mono, va="top", fontsize=w["font"] - 4)
        self.box_table = self.ax.text(-0.99, 1.24, "", **mono2)
        self.box_small.set_visible(False)
        self.box_table.set_visible(False)
        self.say("The data. Nothing is trained yet.")

    def say(self, s):
        self.title.set_text(s)

    def line(self, which, ys):
        (self.l_small if which == "small" else self.l_large).set_data(self.xs, ys)

    def clear(self):
        self.l_small.set_data([], [])
        self.l_large.set_data([], [])
        self.marks.set_offsets([[float("nan"), float("nan")]])
        self.box_small.set_visible(False)
        self.box_table.set_visible(False)
        self.say("The data. Nothing is trained yet.")

    def done_small(self, r, secs=None):
        pts = [[float(k), v] for k, v in r["pred_at_c"].items()]
        self.marks.set_offsets(pts)
        lines = ["small network: {:,} parameters".format(r["params"]) + ("" if secs is None else f", {secs:.1f} s")]
        lines += [f"  c = {float(k):5.2f}   its answer {v:7.3f}" for k, v in r["pred_at_c"].items()]
        self.box_small.set_text("\n".join(lines))
        self.box_small.set_visible(True)
        self.say("One answer for every place on the road (red).")

    def done_large(self, small, large):
        head = ("at c = %g" % RD["at"], "parameters", "answer", "data within %g" % RD["within"], "held-out error")
        # "best single answer": the average of the data at this c, which no single answer can beat on squared error
        rows = [head] + table_rows(small, large)
        w = [max(len(r[i]) for r in rows) for i in range(5)]
        txt = "\n".join(r[0].ljust(w[0]) + "".join("  " + r[i].rjust(w[i]) for i in range(1, 5)) for r in rows)
        self.box_table.set_text(txt)
        self.box_table.set_visible(True)
        self.say("Ten times the parameters (black, dashed), on the same data.")


def save_first_half_pictures(plt, pts, small_line, large_line, rs, rl, out: Path):
    sc = Scene(plt, pts)
    sc.fig.savefig(out / "first_half_1_data.png", dpi=110)
    sc.line("small", small_line)
    sc.done_small(rs)
    sc.fig.savefig(out / "first_half_2_small.png", dpi=110)
    sc.line("large", large_line)
    sc.done_large(rs, rl)
    sc.fig.savefig(out / "first_half_3_ten_times.png", dpi=110)
    plt.close(sc.fig)


def save_mixture_picture(plt, pts, xs, curves, reports, out: Path):
    w = CFG["window"]
    seeds = [str(s) for s in MX["show_seeds"]]
    fig, axes = plt.subplots(1, len(seeds), figsize=(w["width_in"], w["height_in"] * 0.82), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.84, bottom=0.19, wspace=0.06)
    for k, (ax, sd) in enumerate(zip(axes, seeds)):
        road_axes(ax, pts, labels=False)
        ax.set_xlabel("where you are on the road,  c")
        if k == 0:
            ax.set_ylabel("which way you go,  x")
        cv = curves[sd]
        for j, col in enumerate((COL_A, COL_B)):
            # a centre is drawn where its weight is not negligible
            ys = [m if p > 0.02 else float("nan") for m, p in zip(cv["mu"][j], cv["pi"][j])]
            ax.plot(xs, ys, color=col, lw=4, zorder=4, solid_capstyle="round")
        r = reports[sd]
        ax.set_title(f"random start {sd}: " + ("two groups found" if r["found_two_groups"] else "two groups not found"),
                     loc="left", fontsize=w["font"])
        ax.set_ylim(-1.55, 1.3)
        ax.text(0.98, 0.03, "at c = %g: centres %s, weights %s" % (
            RD["at"], ", ".join("%.2f" % v for v in r["mu_at"]), ", ".join("%.2f" % v for v in r["pi_at"])),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=w["font"] - 4, family="monospace", color=COL_INK,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#bbbbbb", alpha=0.96))
    found = sum(v["found_two_groups"] for v in reports.values())
    fig.suptitle(f"A mixture of {MX['J']} Gaussians, {len(reports)} random starts: {found} found the two groups",
                 x=0.08, ha="left", fontsize=w["font"] + 1)
    fig.savefig(out / "second_half_1_mixture.png", dpi=110)
    plt.close(fig)


def save_sampler_picture(plt, pts, road_c, road_x, at_draws, shares, fifty, out: Path):
    w = CFG["window"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(w["width_in"], w["height_in"] * 0.82), gridspec_kw=dict(width_ratios=[1.25, 1]))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.84, bottom=0.19, wspace=0.2)
    road_axes(a, pts)
    a.set_ylim(-1.55, 1.3)
    a.text(0.02, 0.03, f"fifty draws at c = {RD['at']:g}: {fifty['left']} down, {fifty['right']} up, {fifty['middle']} between",
           transform=a.transAxes, ha="left", va="bottom", fontsize=w["font"] - 4, family="monospace", color=COL_INK,
           bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#bbbbbb", alpha=0.96))
    a.scatter(road_c, road_x, s=9, color=COL_LARGE, alpha=0.55, linewidths=0, zorder=4)
    a.set_title("draws (black) on top of the data", loc="left", fontsize=w["font"])
    at = RD["at"]
    b.hist(at_draws, bins=[-1.3 + 0.05 * i for i in range(53)], color=COL_LARGE)
    b.axvspan(-SM["between"], SM["between"], color=COL_SMALL, alpha=0.08, lw=0)
    b.set_xlim(-1.3, 1.3)
    b.set_xlabel("x")
    b.set_ylabel("draws")
    b.set_title("%s draws at c = %g" % ("{:,}".format(shares["n"]), at), loc="left", fontsize=w["font"])
    top = b.get_ylim()[1] * 1.18
    b.set_ylim(0, top)
    f = w["font"] - 3
    b.text(-at, top * 0.98, pct(shares["near_minus"]), ha="center", va="top", fontsize=f + 3)
    b.text(at, top * 0.98, pct(shares["near_plus"]), ha="center", va="top", fontsize=f + 3)
    b.text(0, top * 0.55, "between:\n" + pct(shares["between"]), ha="center", va="center", fontsize=f + 1, color=COL_SMALL)
    fig.suptitle(f"A sampler: from noise to an answer in {SM['n_steps']} steps", x=0.08, ha="left", fontsize=w["font"] + 1)
    fig.savefig(out / "second_half_2_sampler.png", dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ show
HELP_KEYS = "1 train the small network   2 train one ten times larger   r start again   q quit"


def cmd_show(args):
    if RG["loss"] != "mse":
        print(f"{DIM}regression.loss = {RG['loss']}{RESET}")
    te = held_out()
    state = dict(small=None, large=None, log=[])

    def run(which, on_step=None, every=0):
        model, secs = train_regression(which, every=every, on_step=on_step)
        r = report(model, te)
        state[which] = dict(model=model, report=r, seconds=round(secs, 2))
        state["log"].append(dict(which=which, seconds=round(secs, 2), report=r))
        print_answers("small network" if which == "small" else "ten times larger", r, secs)
        compare_with_rehearsal(which, r)
        if which == "large":
            print_table(state["small"]["report"], r)
        return model, r, secs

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
            if CFG["window"].get("backend"):
                matplotlib.use(CFG["window"]["backend"])
            import matplotlib.pyplot as plt
            if matplotlib.get_backend().lower() in ("agg", "pdf", "svg", "ps", "cairo", "template"):
                raise RuntimeError(f"no window backend (matplotlib chose {matplotlib.get_backend()})")
        except Exception as e:
            print(f"{AMBER}no window: {e}{RESET}\nGoing on in the terminal only.")
            plt = None

    if plt is None:                                                        # terminal only: the same training, the same numbers
        print(f"\n{BOLD}The forked road, terminal only.{RESET} c <= 0: x = 0.  c > 0: x = +c or -c.  Noise {D['noise']:g}.")
        for which, label in (("small", "the small network"), ("large", "a network ten times larger")):
            try:
                input(f"\nEnter: train {label}   (Ctrl-C to stop) ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            steps = int(T["steps"])

            def tick(i, loss):
                print(f"\r  step {i:5d} / {steps}   {RG['loss']} {loss:.4f}", end="", flush=True)
            run(which, on_step=tick, every=max(1, steps // 20))
        finish()
        return

    for k in [k for k in plt.rcParams if k.startswith("keymap.")]:        # the window's own shortcuts would fight with ours
        plt.rcParams[k] = []
    plt.rcParams["toolbar"] = "None"
    use_fonts(plt)
    sc = Scene(plt, shown_points())
    try:
        sc.fig.canvas.manager.set_window_title("W1 Demo 1: the forked road")
    except Exception:
        pass
    ctl = dict(pending=None, busy=False, open=True)

    def on_key(ev):
        k = (ev.key or "").lower()
        if k in ("q", "escape"):
            ctl["open"] = False
        elif not ctl["busy"] and k in ("1", "2", "r"):
            ctl["pending"] = k
    sc.fig.canvas.mpl_connect("key_press_event", on_key)
    sc.fig.canvas.mpl_connect("close_event", lambda ev: ctl.update(open=False))
    plt.show(block=False)
    print(f"\n{BOLD}Keys, typed in the window:{RESET} {HELP_KEYS}")
    steps, every, pause = int(T["steps"]), int(CFG["live"]["redraw_every"]), float(CFG["live"]["pause_s"])

    def flush(seconds):
        sc.fig.canvas.draw_idle()
        sc.fig.canvas.start_event_loop(max(seconds, 0.001))

    while ctl["open"]:
        k, ctl["pending"] = ctl["pending"], None
        if k == "r":
            state.update(small=None, large=None)
            sc.clear()
        elif k == "1" or (k == "2" and state["small"] is not None):
            which = "small" if k == "1" else "large"
            label = "the small network" if which == "small" else "a network ten times larger"
            if which == "small" and state["large"] is not None:
                state["large"] = None
                sc.clear()
            ctl["busy"] = True
            width = RG["small_width"] if which == "small" else RG["large_width"]
            model = fr.new_regression(int(width), RG["seed"])
            sc.line(which, line_of(model, sc.xs))
            sc.say(f"Training {label}:  step 0 of {steps:,}")
            flush(0.4)

            def tick(i, loss, model=model, which=which, label=label):
                sc.line(which, line_of(model, sc.xs))
                sc.say(f"Training {label}:  step {i:,} of {steps:,}   ·   "
                       f"{'squared' if RG['loss'] == 'mse' else 'absolute'} error {loss:.3f}")
                flush(pause)
                return ctl["open"]
            t0 = time.perf_counter()
            _, secs = fr.fit(model, fr.REG_LOSSES[RG["loss"]], RG["seed"], steps, int(T["batch"]), T["lr"], D["noise"],
                             D["p_plus"], every=every, on_step=tick)
            wall = time.perf_counter() - t0
            if not ctl["open"]:
                break
            r = report(model, te)
            state[which] = dict(model=model, report=r)
            state["log"].append(dict(which=which, seconds_with_drawing=round(wall, 2), report=r))
            print_answers("small network" if which == "small" else "ten times larger", r, wall)
            compare_with_rehearsal(which, r)
            if which == "small":
                sc.done_small(r)
            else:
                sc.done_large(state["small"]["report"], r)
                print_table(state["small"]["report"], r)
            ctl["busy"] = False
        elif k == "2":
            sc.say("Key 1 first: the small network.")
        flush(0.05)
    plt.close("all")
    finish()


# ------------------------------------------------------------------ rehearse
def cmd_rehearse(args):
    t_all = time.perf_counter()
    steps = int(args.steps or T["steps"])
    te = held_out()
    at = RD["at"]
    xs = grid()
    say = lambda s: print(f"{DIM}{s}{RESET}", flush=True)
    toy = dict(noise_std=D["noise"], p_plus=D["p_plus"], at=at, steps=steps)
    secs = {}

    say("regression, small and ten times larger ...")
    small, secs["small"] = train_regression("small", steps=steps)
    large, secs["ten_x"] = train_regression("large", steps=steps)
    rs, rl = report(small, te), report(large, te)
    toy["n_test_near_c_0p8"] = rs["n_test_near"]
    for name, r in (("small", rs), ("ten_x", rl)):
        toy[name] = dict(params=r["params"], pred_at_c=r["pred_at_c"], val_mse=r["val_mse"],
                         data_within_0p1_of_pred_at_0p8=r["data_within_of_pred"])
    toy["ten_x"]["params_ratio"] = round(rl["params"] / rs["params"], 2)
    toy["val_mse_if_conditional_mean_everywhere"] = round(fr.best_single_answer_mse(D["noise"], D["p_plus"]), 4)
    print_answers("small network", rs, secs["small"])
    print_answers("ten times larger", rl, secs["ten_x"])
    print_table(rs, rl)

    say("the small network again, with absolute error, once per random start ...")
    toy["l1_pred_at_0p8_by_seed"] = {}
    for sd in RG["l1_seeds"]:
        m, _ = train_regression("small", loss="l1", seed=sd, steps=steps)
        toy["l1_pred_at_0p8_by_seed"][str(sd)] = round(float(line_of(m, [at])[0]), 3)
    print("  absolute error, answer at c = %g by random start: %s" % (at, toy["l1_pred_at_0p8_by_seed"]))

    say("mixture ...")
    J = int(MX["J"])
    nll = lambda mm, c, x, g, J=J: fr.mdn_nll(mm, c, x, J=J)
    mix_reports, mix_curves = {}, {}
    for sd in MX["seeds"]:
        m = fr.new_mixture(J, int(MX["width"]), sd)
        fr.fit(m, nll, sd, steps, int(T["batch"]), T["lr"], D["noise"], D["p_plus"])
        mix_reports[str(sd)] = fr.mixture_report(m, J, te[0], te[1], at)
        mix_curves[str(sd)] = fr.mixture_curves(m, J, xs)
    toy["mixture_J2_by_seed"] = {sd: dict(test_nll=r["test_nll"], pi_at_0p8=r["pi_at"], mu_at_0p8=r["mu_at"],
                                          found_two_groups=r["found_two_groups"]) for sd, r in mix_reports.items()}
    toy["mixture_J2_seeds_that_found_two"] = sum(r["found_two_groups"] for r in mix_reports.values())
    toy["mixture_nll"] = {f"J={J}": mix_reports[str(MX["seeds"][0])]["test_nll"]}
    for Jx in MX["also_J"]:
        m = fr.new_mixture(int(Jx), int(MX["width"]), 0)
        fr.fit(m, lambda mm, c, x, g, Jx=Jx: fr.mdn_nll(mm, c, x, J=int(Jx)), 0, steps, int(T["batch"]), T["lr"],
               D["noise"], D["p_plus"])
        toy["mixture_nll"][f"J={Jx}"] = fr.mixture_report(m, int(Jx), te[0], te[1], at)["test_nll"]
    toy["mixture_nll"] = dict(sorted(toy["mixture_nll"].items()))
    for sd, r in mix_reports.items():
        print(f"  random start {sd}: centres at c = {at:g}: {r['mu_at']}  weights {r['pi_at']}  "
              + (f"{GREEN}two groups{RESET}" if r["found_two_groups"] else f"{AMBER}not two groups{RESET}"))
    print(f"  found the two groups: {toy['mixture_J2_seeds_that_found_two']} of {len(mix_reports)} random starts")

    say("the sampler ...")
    flow = fr.new_sampler(int(SM["width"]), int(SM["depth"]), int(SM["seed"]))
    secs["flow"], _ = fr.fit(flow, fr.fm_loss, int(SM["seed"]), steps * 2, int(T["batch"]), T["lr"], D["noise"], D["p_plus"])
    n, N = int(SM["n_draws"]), int(SM["n_steps"])
    g = torch.Generator().manual_seed(int(SM["draws_seed"]))
    for _ in range(2):                    # the course's earlier check took two batches from this generator first;
        torch.randn(n, 1, generator=g)    # skipping them keeps these numbers the same as that check's
    x_at = fr.draw(flow, torch.full((n, 1), at), N, g)
    toy["flow_8_steps_at_c_0p8"] = fr.where_draws_land(x_at, at, SM["near"], SM["between"])
    x50 = fr.draw(flow, torch.full((50, 1), at), N, torch.Generator().manual_seed(int(SM["fifty_seed"]))).squeeze(1)
    b = SM["between"]
    toy["fifty_draws"] = dict(left=int((x50 < -b).sum()), right=int((x50 > b).sum()), middle=int((x50.abs() <= b).sum()))
    toy["n_steps"] = N
    toy["train_seconds"] = {k: round(v, 1) for k, v in secs.items()}
    s = toy["flow_8_steps_at_c_0p8"]
    print(f"  {n:,} draws at c = {at:g}, {N} steps: near -{at:g}: {pct(s['near_minus'])}   near +{at:g}: {pct(s['near_plus'])}   "
          f"between: {pct(s['between'])}   elsewhere: {pct(s['elsewhere'])}")
    print(f"  fifty draws: {toy['fifty_draws']}")
    # draws along the whole road, for the picture only (their own generator)
    gr = torch.Generator().manual_seed(21)
    road_c = torch.linspace(-1, 1, 81).repeat_interleave(25).unsqueeze(1)
    road_x = fr.draw(flow, road_c, N, gr)

    say("timing: one answer against one draw ...")
    c1, g1 = torch.tensor([[at]]), torch.Generator().manual_seed(5)
    timing = dict(hardware=f"{platform.machine()}, torch {torch.get_num_threads()} threads, cpu",
                  regression=fr.clock(lambda: small(c1)), sampler=fr.clock(lambda: fr.draw(flow, c1, N, g1)), n_steps=N)
    timing["ratio_sampler_over_regression"] = round(timing["sampler"]["median_ms"] / timing["regression"]["median_ms"], 1)
    print(f"  one answer {timing['regression']['median_ms']} ms (median), one draw of {N} steps "
          f"{timing['sampler']['median_ms']} ms: {timing['ratio_sampler_over_regression']} times")

    rec = dict(what="W1 Demo 1 rehearsal: three models on a forked road (synthetic data, one run each unless a seed is named)",
               date=dt.date.today().isoformat(), env=env_info(), config=CFG, toy=toy, timing=timing,
               curves=dict(grid=[round(v, 4) for v in xs],
                           small=[round(v, 4) for v in line_of(small, xs)],
                           ten_x=[round(v, 4) for v in line_of(large, xs)],
                           mixture=mix_curves,
                           sampler_draws_at=[round(v, 3) for v in x_at.squeeze(1).tolist()],
                           sampler_fifty=[round(v, 3) for v in x50.tolist()],
                           sampler_road=dict(c=[round(v, 3) for v in road_c.squeeze(1).tolist()],
                                             x=[round(v, 3) for v in road_x.squeeze(1).tolist()])))
    out = Path(args.out) if args.out else REHEARSAL
    out.mkdir(parents=True, exist_ok=True)
    (out / "rehearsal.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(f"\nwrote {out / 'rehearsal.json'}")
    if args.no_pictures:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        use_fonts(plt)
        pts = shown_points()
        save_first_half_pictures(plt, pts, rec["curves"]["small"], rec["curves"]["ten_x"], rs, rl, out)
        save_mixture_picture(plt, pts, xs, mix_curves, mix_reports, out)
        save_sampler_picture(plt, pts, rec["curves"]["sampler_road"]["c"], rec["curves"]["sampler_road"]["x"],
                             rec["curves"]["sampler_draws_at"], s, toy["fifty_draws"], out)
        print("wrote five pictures: first_half_*.png, second_half_*.png")
    except Exception as e:
        print(f"{AMBER}no pictures: {e}{RESET}")
    print(f"{DIM}{time.perf_counter() - t_all:.0f} s in all{RESET}")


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
    slide = json.loads(SLIDE_DATA.read_text(encoding="utf-8"))["toy"]
    mine = dict(_flat(reh["toy"]))
    skip = ("source", "train_seconds.", "one_peak.")
    same, diff, missing = 0, [], []
    for k, v in _flat(slide):
        if k.startswith(skip):
            continue
        if k not in mine:
            missing.append(k)
            continue
        m = mine[k]
        if isinstance(v, list):
            ok = len(v) == len(m) and all(abs(a - b) <= args.tol for a, b in zip(v, m))
        elif isinstance(v, bool) or isinstance(v, int):
            ok = v == m
        else:
            ok = abs(v - m) <= args.tol
        if ok:
            same += 1
        else:
            diff.append((k, v, m))
    e = reh["env"]
    print(f"rehearsal of {reh['date']} ({e['machine']}, torch {e['torch']}, {e['threads']} threads) against the slide data")
    print(f"  {slide.get('source', '')}")
    print(f"  {same} numbers agree (tolerance {args.tol:g})")
    for k, v, m in diff:
        print(f"  {AMBER}differs{RESET}  {k}: slides {v}   rehearsal {m}")
    for k in missing:
        print(f"  {AMBER}not in the rehearsal{RESET}  {k}")
    ts, tr = slide.get("train_seconds", {}), reh["toy"]["train_seconds"]
    print(f"  {DIM}training time, seconds (not compared): slides {ts}   rehearsal {tr}{RESET}")
    if not diff and not missing:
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
    t, at = reh["toy"], reh["toy"]["at"]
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
    print(f"The road: c <= 0: x = 0.  c > 0: x = +c or -c (share of +c: {t['p_plus']:g}).  Noise {t['noise_std']:g}.")
    wait("the small network")
    print(f"  small network: {t['small']['params']:,} parameters")
    for k, v in t["small"]["pred_at_c"].items():
        print(f"    c = {float(k):5.2f}   its answer  {v:7.4f}")
    wait("a network ten times larger")
    head = ("", "parameters", "its answer", "data within 0.1", "held-out error")
    rows = [head]
    for name, k in (("small", "small"), ("ten times larger", "ten_x")):
        r = t[k]
        rows.append((name, f"{r['params']:,}", "%.3f" % r["pred_at_c"][key_of(at)], pct(r["data_within_0p1_of_pred_at_0p8"]),
                     "%.4f" % r["val_mse"]))
    rows.append(("best single answer", "", "", "", "%.4f" % t["val_mse_if_conditional_mean_everywhere"]))
    w = [max(len(r[i]) for r in rows) for i in range(5)]
    print(f"  at c = {at:g} (held-out points near it: {t['n_test_near_c_0p8']})")
    for r in rows:
        print("  " + r[0].ljust(w[0]) + "".join("   " + r[i].rjust(w[i]) for i in range(1, 5)))
    wait("the mixture, from five random starts")
    for sd, r in t["mixture_J2_by_seed"].items():
        print(f"  random start {sd}: centres at c = {at:g}: {r['mu_at_0p8']}   weights {r['pi_at_0p8']}   "
              + ("two groups" if r["found_two_groups"] else "not two groups"))
    print(f"  found the two groups: {t['mixture_J2_seeds_that_found_two']} of {len(t['mixture_J2_by_seed'])}")
    wait("the sampler")
    s = t["flow_8_steps_at_c_0p8"]
    print(f"  {s['n']:,} draws at c = {at:g}, {t['n_steps']} steps:  near -{at:g}: {pct(s['near_minus'])}   "
          f"near +{at:g}: {pct(s['near_plus'])}   between: {pct(s['between'])}   elsewhere: {pct(s['elsewhere'])}")
    f = t["fifty_draws"]
    print(f"  fifty draws: {f['left']} down, {f['right']} up, {f['middle']} between")
    tm = reh["timing"]
    print(f"  one answer {tm['regression']['median_ms']} ms, one draw {tm['sampler']['median_ms']} ms "
          f"(medians; {tm['ratio_sampler_over_regression']} times)")
    pics = sorted(p.name for p in REHEARSAL.glob("*.png"))
    if pics:
        print(f"\nPictures in runs/rehearsal/: {', '.join(pics)}")
    return 0


# ------------------------------------------------------------------ inspect, test
def cmd_inspect(args):
    e = env_info()
    print(f"{BOLD}W1 Demo 1: three models on a forked road{RESET}")
    for k, v in e.items():
        print(f"  {k:11s} {v}")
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
    s = fr.new_regression(int(RG["small_width"]))
    l = fr.new_regression(int(RG["large_width"]))
    print(f"  networks    {fr.n_params(s):,} and {fr.n_params(l):,} parameters ({fr.n_params(l) / fr.n_params(s):.1f} times)")
    print(f"  training    {T['steps']} steps of {T['batch']} points; loss: {RG['loss']}; share of +c after the fork: {D['p_plus']:g}")
    reh = load_rehearsal()
    if reh is None:
        print("  rehearsal   none yet (./present.sh rehearse)")
    else:
        r = reh["env"]
        print(f"  rehearsal   {reh['date']} on {r['machine']}, torch {r['torch']}, {r['threads']} threads")
        if (r["torch"], r["machine"], r["threads"]) != (e["torch"], e["machine"], e["threads"]):
            print(f"  {AMBER}this machine is not the rehearsal's: the live numbers may differ in the third decimal{RESET}")
    print(f"  slide data  {'found' if SLIDE_DATA.exists() else 'not here'}")
    return 0


def cmd_test(args):
    fails = []

    def ok(name, cond, detail=""):
        print(("  ok    " if cond else f"  {RED}FAIL{RESET}  ") + name + (f"   {DIM}{detail}{RESET}" if detail else ""))
        if not cond:
            fails.append(name)
    g = torch.Generator().manual_seed(0)
    c, x = fr.sample(20000, g, 0.05, 0.5)
    left, right = c <= 0, c > 0
    ok("before the fork the data stay on the road", float(x[left].abs().max()) < 0.3)
    ok("after the fork every point is near +c or -c", float((x[right].abs() - c[right]).abs().max()) < 0.3)
    up = float((x[right] > 0).float().mean())
    ok("the two ways get half each", abs(up - 0.5) < 0.03, f"share of +c: {up:.3f}")
    c7, x7 = fr.sample(20000, torch.Generator().manual_seed(0), 0.05, 0.7)
    up7 = float((x7[c7 > 0.2] > 0).float().mean())
    ok("p_plus moves the split", abs(up7 - 0.7) < 0.03, f"share of +c with p_plus = 0.7: {up7:.3f}")
    ns, nl = fr.n_params(fr.new_regression(32)), fr.n_params(fr.new_regression(106))
    ok("parameter counts", (ns, nl) == (1153, 11661), f"{ns:,} and {nl:,}")
    ok("best single answer, by the formula", abs(fr.best_single_answer_mse(0.05, 0.5) - 0.1692) < 5e-5,
       "%.4f" % fr.best_single_answer_mse(0.05, 0.5))
    emp = float((x ** 2).mean())                      # with half and half, the conditional mean is 0 everywhere
    ok("best single answer, on data", abs(emp - fr.best_single_answer_mse(0.05, 0.5)) < 0.01, f"{emp:.4f}")
    a = fr.new_regression(32, 0)
    b = fr.new_regression(32, 0)
    kw = dict(steps=60, batch=64, lr=2e-3)
    calls = []
    fr.fit(a, fr.mse_loss, 0, **kw)
    fr.fit(b, fr.mse_loss, 0, every=10, on_step=lambda i, l: calls.append(i), **kw)
    same = all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    ok("watching the training does not change it", same and calls == [10, 20, 30, 40, 50, 60])
    m = fr.new_mixture(2, 32, 0)
    v = fr.mdn_nll(m, c[:64], x[:64], J=2)
    ok("mixture: the loss is one finite number", v.ndim == 0 and bool(torch.isfinite(v)))
    f = fr.new_sampler(64, 3, 0)
    xd = fr.draw(f, torch.full((50, 1), 0.8), 8, torch.Generator().manual_seed(1))
    ok("sampler: one draw per request", tuple(xd.shape) == (50, 1) and bool(torch.isfinite(xd).all()))
    sh = fr.where_draws_land(torch.tensor([[-0.8], [0.8], [0.0], [0.5]]), 0.8, 0.15, 0.4)
    ok("counting where draws land", (sh["near_minus"], sh["near_plus"], sh["between"], sh["elsewhere"]) == (0.25, 0.25, 0.25, 0.25))
    ok("config: the places read aloud include the place where the table is read", RD["at"] in RD["points"])
    print(f"\n{len(fails)} failed" if fails else f"\n{GREEN}all passed{RESET}")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect")
    sub.add_parser("test")
    p = sub.add_parser("rehearse")
    p.add_argument("--out", help="write here instead of runs/rehearsal/")
    p.add_argument("--steps", type=int, help="fewer training steps, to try the command quickly")
    p.add_argument("--no-pictures", action="store_true")
    p = sub.add_parser("check")
    p.add_argument("--tol", type=float, default=5e-4)
    p = sub.add_parser("show")
    p.add_argument("--no-window", action="store_true")
    p = sub.add_parser("replay")
    p.add_argument("--all", action="store_true", help="print everything without waiting for Enter")
    args = ap.parse_args()
    fn = dict(inspect=cmd_inspect, test=cmd_test, rehearse=cmd_rehearse, check=cmd_check, show=cmd_show, replay=cmd_replay)
    sys.exit(fn[args.cmd](args) or 0)


if __name__ == "__main__":
    main()
