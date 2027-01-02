<!-- 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。 -->
# Classroom demos — code and rehearsal records

These are the programs the instructor runs live in class, at most one in each half of a lecture. **You are not required to run anything here.** Your own hands-on work is the lab project (the notebooks under `labs/`), which is optional and not graded; these demos are published so that you can read them, re-run them, and change them. Every number the slides quote from a demo comes from the rehearsal record checked in with it (`runs/rehearsal/` in each folder).

Each week's page on the course site has a *Demos* section that says what each demo shows and links to its folder here. Each folder has its own `README.md` with requirements, commands, keys, and what you should see.

Some results on the slides are charts computed before class, or stored recordings, rather than demos. Those have no folder here.

## Layout

```
demos/
  setup.sh                  builds the shared .venv with uv (Python 3.12) and pins versions
  versions.lock             the pinned versions: Python, torch, NumPy, matplotlib, mujoco
  requirements.lock.txt     full `pip freeze` of the instructor's environment, for reference
  wNN_dK_<name>/            one demo per folder: week NN, demo K (the "Demo K" in the slide footers)
    demo.py                 the program: inspect, test, rehearse, check, show, replay
    present.sh              entry point for the shared environment
    demo_config.toml        parameters: change these, not the code
    runs/rehearsal/         the instructor's rehearsal record: the numbers on the slides
    README.md               what it shows, requirements, how to run, what to expect
```

## Running one

You need Python 3.11 or later; no GPU. Each folder's README lists the packages it needs (`torch`, `numpy` and `matplotlib`; from week 1's Demo 3 on, also `mujoco`). Either install them yourself and call `python demo.py <command>`, or build the shared environment:

```bash
cd demos
./setup.sh                  # needs uv
cd w01_d1_forked_road
./present.sh test           # checks that need no screen
./present.sh show           # the live window; keys are typed in the window
```

Demos with the robot arm need its model, which is not in this repository. `./present.sh fetch` in such a folder gets it from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`robotstudio_so101`, Apache-2.0) at the commit the numbers were recorded with. These demos also train their small policies before they can show anything (`./present.sh prepare`, a minute or two on a laptop); the trained weights are not in this repository.

## What has been tested

One machine: an Apple M5 Max (macOS 27, Python 3.12) with the versions in `versions.lock`, plus a Linux container with the same versions. Counts and model outputs agree between the two except where a folder's README says otherwise; times differ.
