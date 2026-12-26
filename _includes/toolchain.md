<!-- 此檔由 scripts/build_weeks.py 從課程大綱過濾產生，請勿直接編輯。大綱正本在 private repo（$COURSE_OUTLINE），改完請重跑腳本。 -->

## Platforms and Toolchain

**Hands-on work is graded: the milestones of the lab project count for 60%.** W2 is a hands-on lab in class: everyone brings up the simulated arm, records a first set of demonstrations and trains a first baseline policy. Every other week has a short exercise in layers, and the lowest layer, **T0**, is always there: a laptop is enough for every week's exercise and for the lab project.

From W2 on, the T0 exercises follow one **lab project** on the simulated arm: the same code grows from week to week. It is written against the slowest-moving layer of the toolchain — the core `mujoco` interface, NumPy, pandas and PyTorch — so that what you write keeps working. `lerobot`, `gym-pusht` and `gym-aloha` appear only in the lecturer's demos and in optional exercises with pinned versions. The notebooks will be published here as they are tested.

| Layer | What you need | What it lets you do |
|:----|:--------------------------|:--------------------------|
| **T0** | A laptop (or a notebook in the browser), two-dimensional toy data, MuJoCo, and public demonstration data; public speech recordings for W12 and the speech examples | The baseline version of every week: write a VAE, a diffusion model and flow matching from scratch on toy data; train a small policy in simulation; run small codecs and speech synthesizers |
| **T2** | One SO-101 arm (leader and follower) and one or two USB cameras — **reserved: the course has no physical arm at present** | Record your own demonstrations by teleoperation (you move one arm, the other copies it), train ACT or Diffusion Policy on them, and run the policy on the arm |
| **T3** | One 16 GB CUDA GPU (the planning baseline for projects) | Fine-tune a small vision-language-action model; train diffusion models of images and actions |

There is no T1 here: the layer names are shared with [Predictive AI](https://hungshinlee.github.io/Predictive-AI/), where T1 is a phone or a cheap sensor.

**The course robot is simulated.** Demos, exercises and projects use the SO-101 model in MuJoCo and public SO-101 datasets; anything that needs a physical arm is marked as reserved.

**Demos run live on the lecturer's machine**, a MacBook Pro M5 Max (64 GB, no CUDA). Only inference, and training on two-dimensional toy data, happen live; all other training is done beforehand and shown as a recording. Isaac Sim and Isaac Lab (which need an RTX-class GPU under Linux or Windows) and LeRobot's LIBERO environment (Linux only) cannot run there, and that limit is part of the material. MuJoCo has been run on the demo machine, in the lab project of [Predictive AI](https://hungshinlee.github.io/Predictive-AI/), which uses the same arm model. According to their documentation, `gym-pusht`, `gym-aloha` and Genesis run on Apple silicon too; they have not been tested there yet. The speech tools (W12 and the speech examples) have been, in the demos of [Speech Processing and Human-Machine Interaction](https://hungshinlee.github.io/Speech-AI/).

**Check the memory before you choose a project.** The figures are LeRobot's own, from its Compute Hardware Guide (batch size 8, described there as indicative; read on December 12, 2026). They have not been measured in this course.

| Policy | Memory for training | On a 16 GB GPU |
|:----------------------|:-----------------|:---------------------------------|
| ACT, VQ-BeT | about 2–6 GB | can be trained |
| Diffusion Policy | about 8–14 GB | can be trained |
| SmolVLA | about 10–16 GB | borderline: smaller batches, vision encoder frozen |
| π0 family, GR00T | about 24–40 GB | cannot be trained; running a released checkpoint is the most you can plan for |

**Pin your versions.** LeRobot had breaking changes in every minor release during 2026. Exercise instructions will name the versions they were tested with; the course fixes them when the first demo is built.

| Library | Used for |
|:----------------------|:--------------------------|
| `torch` | Models written from scratch on toy data (W1–W8) and the lab project; its MPS backend on Apple silicon |
| `lerobot` | Policies — ACT, VQ-BeT, Diffusion Policy, SmolVLA — and demonstration datasets, in demos and pinned optional exercises |
| `gym-pusht`, `gym-aloha` | The PushT and ALOHA simulation environments |
| `mujoco` | The simulated SO-101 arm; the only simulator the lab project depends on |
| `torchcfm` | Conditional flow matching on toy data (W7) |
| `transformers` | Neural codecs (EnCodec, Mimi, DAC) and the SpeechT5 synthesizer (the speech examples in W1 and W4) |
| `f5-tts` | A flow-matching speech synthesizer (the speech examples in W1, W7 and W8; W12) |
| `mlx-audio`, `moshi-mlx` | Streaming synthesis and full-duplex dialogue on Apple silicon (W12) |
