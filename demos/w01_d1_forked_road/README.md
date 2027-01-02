<!-- 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。 -->
# Week 1, Demo 1: three models on a forked road

A road runs from left to right. At one point it forks into two ways. The data are thousands of points on
that road: `c` says where you are on the road (from -1 to 1), and `x` says which way you go.

- Before the fork (`c <= 0`): `x = 0`. One road.
- After the fork (`c > 0`): `x = +c` or `x = -c`, half and half. Two ways, further apart as you go on.
- Every point gets a little noise (standard deviation 0.05).

Three small models are trained on these points. All of them read `c`.

| model | what it gives back for one `c` |
|---|---|
| regression | one answer, scored by squared error |
| mixture | two Gaussians: two centres, each with a weight |
| sampler | a draw. It starts from noise and walks to an answer in 8 steps (a small flow-matching model, used as a black box this week) |

It goes with slides 12 to 15 and slide 22 of week 1. In class, the regression is trained live
(the small network, then one ten times larger). The mixture and the sampler are shown as stored pictures from `rehearse`.

## What you need

- Python 3.11 or later, `torch`, `numpy`, `matplotlib`. No GPU, nothing to download.
- Everything runs on a laptop CPU. Training one model takes a few seconds; `rehearse` takes about a minute.
- Tested with `torch` 2.16.0 on macOS (Apple silicon) and on Linux.

## Run it

```bash
python demo.py test               # twelve checks, no window
python demo.py show               # the live half: a window; keys are typed in the window
python demo.py show --no-window   # the same training and numbers, terminal only
python demo.py rehearse           # every model once -> runs/rehearsal/ (numbers and five pictures)
python demo.py replay             # step through the stored rehearsal with Enter
```

`present.sh` wraps the same commands for the course's shared environment (`../setup.sh` builds it with `uv`).

Keys in `show`, typed in the window:

| key | |
|---|---|
| `1` | train the small network (1,153 parameters) |
| `2` | train a network ten times larger (11,661 parameters); it works after `1` |
| `r` | start again |
| `q` | quit |

Nothing in `show` is replayed: the network is trained while you watch, and the line is redrawn every 100 steps.

## What to look for

1. Before you press `1`: draw the line you expect. The network gives one answer for each place on the road. Where does its line go after the fork?
2. Before you press `2`: will a network ten times larger change the answer?
3. In the pictures from `rehearse`: the mixture was trained from five random starts. How many found the two ways?
4. The sampler: where do its draws land at `c = 0.8`? Do all of them land on a way that is in the data?

## Expected output

`python demo.py rehearse` prints these. With `torch` 2.16.0 on an Apple-silicon Mac, 2 CPU threads:

At `c = 0.8`, where the data sit at +0.8 and -0.8:

| | parameters | its answer | data within 0.1 of its answer | held-out squared error |
|---|---|---|---|---|
| small network | 1,153 | 0.006 | 0% (of 997 points) | 0.1695 |
| ten times larger | 11,661 | 0.007 | 0% | 0.1694 |
| best that any single answer can do | | 0 | | 0.1692 |

- Mixture of two Gaussians: 2 of 5 random starts found the two groups (starts 1 and 4).
- Sampler, 2,000 draws at `c = 0.8`: 45% near -0.8, 52% near +0.8, 1.4% between the two ways. Fifty draws: 23 down, 27 up.

On another machine the third decimal can differ. For example, on a Linux x86 machine the larger network answered 0.013 at `c = 0.8`.
What does not change: both networks answer near 0, where there are no data.

## Change one thing

Everything you may want to change is in `demo_config.toml`:

- `data.p_plus`: the share of points that take the upper way after the fork. Try 0.7.
- `regression.loss`: `"mse"` (squared error) or `"l1"` (absolute error).
- `sampler.n_steps`, `mixture.J`, the widths of the networks, the random seeds.

Write your prediction down before you run it.

## Files

| file | |
|---|---|
| `forkroad.py` | the data, the three models, how each is trained and read. `torch` only |
| `demo.py` | the commands, the window, the stored pictures, the rehearsal |
| `demo_config.toml` | the data, the networks, the seeds, the window |
| `present.sh` | entry point for the course's shared environment |
| `runs/rehearsal/` | the recorded rehearsal: `rehearsal.json` and five pictures |
