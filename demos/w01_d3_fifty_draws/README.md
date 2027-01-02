<!-- 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。 -->
# Week 1, Demo 3: one fork, fifty draws, one stopwatch

A simulated robot arm (an SO-101) has to reach a goal that lies behind a short post. A scripted expert
shows how: it goes round the post on the left or on the right. A coin, flipped once per episode, decides.
The coin is **not** part of what a policy reads.

Two small policies are trained on 200 demonstrations of that expert. Both read the same ten numbers:
the six joint angles of the arm, and where the post and the goal are.

| policy | what one call gives back |
|---|---|
| regression | one action: six joint targets. One network call. |
| sampler | a *chunk*: 16 actions, made in one go. It starts from random noise and walks to the chunk in 8 steps, one network call per step (a small flow-matching model, used as a black box this week; week 8 opens it). |

The demo holds the arm still at the fork: the last moment at which left and right look the same. It then
calls the sampler fifty times on that one observation, and times every call.

It goes with slides 33 to 37 and slide 40 of week 1.

## What you need

- Python 3.11 or later, `torch`, `numpy`, `matplotlib`, and `mujoco` (the core package; no `lerobot`). No GPU.
- The robot model: the folder `robotstudio_so101` of
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0 licence). See below.
- Everything runs on a laptop CPU. Training the two policies takes a minute or two.
- Tested with `torch` 2.16.0 and `mujoco` 4.2.0 on macOS (Apple silicon) and on Linux.

## The robot model

The Menagerie files are not edited. The demo writes a second scene file that includes them and adds the post and the goal.

```bash
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie
cd mujoco_menagerie && git sparse-checkout set robotstudio_so101 && git checkout 0b8773ab17a2 && cd ..
```

Put the folder `mujoco_menagerie` next to `demo.py` or one level above it, or set the environment variable
`MUJOCO_MENAGERIE` to where it is, or write the path in `demo_config.toml` (`[scene] menagerie`).

## Run it

```bash
python demo.py test               # checks, no window
python demo.py prepare            # 200 demonstrations, then train the two policies -> runs/policy/
python demo.py show               # a window; keys are typed in the window
python demo.py show --no-window   # the same calls and numbers, terminal only
python demo.py rehearse           # prepare, then measure everything once -> runs/rehearsal/ (numbers and four pictures)
python demo.py replay             # step through the stored rehearsal with Enter
```

`present.sh` wraps the same commands for the course's shared environment (`../setup.sh` builds it with `uv`).

Keys in `show`, typed in the window:

| key | what happens |
|---|---|
| `1` | the sampler is called fifty times on the fork observation; the fifty chunks are drawn one after another |
| `2` | the stopwatch: how long one call took (median and slowest of those fifty), and one call of regression |
| `n` | fifty more, from new noise |
| `r` | start again |
| `q` | quit |

## What you see

- **Left**: the table from above. Grey: the 200 demonstrations. Red: the post. Green: the goal. The white dot is
  the tip of the arm, held at the fork. Each coloured line is one chunk: where the tip would go if the arm
  followed its 16 joint targets (computed with kinematics; nothing is simulated while the arm is held).
- **Right, top**: a count. For each chunk, how far its fifth action has turned the base joint. Negative is left.
  The dotted lines mark the size of that turn in the demonstrations.
- **Right, bottom** (after key `2`): the stopwatch.

Between two draws, the observation does not change. Only the noise does.

## Expected output

The counts depend on the machine only through floating-point rounding; the times depend on it entirely.
On macOS (Apple silicon) and on Linux (x86-64), both with `torch` 2.16.0, `mujoco` 4.2.0 and 2 threads:

| | head left | head right |
|---|---:|---:|
| 200 draws (`rehearse`) | 84 | 116 |
| the first 50 draws in `show` | 21 | 29 |

The first fifty draws always start from the same seed, so they come out the same each time you start `show`.
Press `n` for fifty draws from new noise: the split moves.

One call of the sampler took about 0.2 to 0.3 ms on the Mac and about 0.65 ms on the Linux machine; one call of
regression about 0.02 ms and 0.05 ms. Your times will differ.
The deadline is 160 ms: the arm executes 8 actions of a chunk at 50 Hz before it needs the next chunk.

## Things to change

In `demo_config.toml`:

- `draws.seed_live`, `draws.n_live`: other noise, more or fewer draws.
- `train.seed_sampler`: train the sampler again from another random start (`python demo.py prepare --force`).
- `train.threads`: the number of CPU threads. Watch the stopwatch.
- `sampler.n_steps`: the number of steps from noise to a chunk.

## Files

| file | |
|---|---|
| `armfork.py` | the task (scene, expert, demonstrations), the two networks, how they are trained and called; no screen |
| `demo.py` | the commands, the window, the stored pictures |
| `demo_config.toml` | seeds, numbers of draws, window |
| `runs/rehearsal/` | one stored run: `rehearsal.json` and four pictures |
