<!--
網站英文片段的來源檔（手寫）。scripts/build_weeks.py 依 `<!-- file: X -->` 切段，
寫成 _includes/X，供 syllabus.qmd 與 resources.qmd 引用。

中文原文在教師端的 private repo（不在這裡、不上網站）；兩邊各自維護。
改了大綱的對應區塊（生成預算、主要教科書、附錄 A、平台與實作與附錄 C）記得回來同步這裡。
大綱裡還沒查證完的條目不寫進這裡，與每週頁的過濾規則一致。
-->

<!-- file: budget.md -->
## The Generation Budget: The Course's Shared Coordinate System

Week 1 hands out the table below, and every later week fills in one row. It is where any discussion of a generative model comes back down to numbers.

**The six cells of one generation**

| # | Cell | What goes in it |
|:--|:-------------|:----------------------------------------|
| 1 | What is generated | the space and its size: an action chunk is $H \times d_a$ (steps × action dimensions); an image is height × width × 3, or its latent; a video multiplies that by the number of frames |
| 2 | Conditioning | images (how many cameras), language, the robot's own joint readings, a goal; how large the condition encoder is, and whether it has to run again for every sample |
| 3 | Path | one step / autoregressive (how many tokens) / iterative denoising (how many network calls) |
| 4 | Time | $T_{\text{gen}} \approx T_{\text{enc}} + N \cdot T_{\text{net}} + T_{\text{dec}}$: encode the condition once, call the generator $N$ times, decode tokens or a latent back into a signal. Action chunks need no decoding, so $T_{\text{dec}}$ is zero for them; it first shows up with sound (the speech example in W7, then W12) and grows with images and video (W13) |
| 5 | How long it lasts | a chunk of $H$ steps at control rate $f_c$ covers $H / f_c$ seconds, but only its first $H_e$ steps are executed before the next chunk takes over; $C$ frames of sound at frame rate $f_r$ cover $C / f_r$ seconds |
| 6 | Who judges | a fidelity metric / a success rate (over how many trials) / people who look or listen |

$N$ is the number of network calls actually made, also written NFE. For an autoregressive model it is the number of tokens; Heun's method makes two calls per step; classifier-free guidance makes two per sampling step (W8).

**One inequality checked every week: is the sample ready in time?**

- *Robot:* $T_{\text{gen}} < H_e / f_c$ — the next chunk has to be ready before the current one runs out. Meanwhile the world keeps moving: by the time a chunk is executed, the observation it was generated from is already $T_{\text{gen}}$ old. What to do about that gap is the subject of W10.
- *Sound (W12):* every chunk has to take less time to generate than to play (a real-time factor below 1), in the worst case and not only on average. The time to the first packet, $T_{\text{fp}}$, is recorded separately. In full-duplex dialogue the deadline shrinks to a single frame, $1 / f_r$ — 80 ms for the Mimi codec.
- *Images and video:* frames generated per second ≥ frames played per second. Otherwise the model is an offline data engine, not a live simulator.

The times in the budget are measured, not assumed: every week's demos report at least one $T_{\text{gen}}$, together with the hardware it ran on. Latencies in papers are measured on CUDA GPUs or TPUs and do not carry over to another machine.

<!-- file: textbooks.md -->
## Core Textbooks

| Short name | Book | Used in |
|:-------|:----------------------------------------|:--------------------|
| **UDL** | Prince, *Understanding Deep Learning*, MIT Press, 2023 (free PDF and notebooks: <https://udlbook.github.io/udlbook/>) | **The main reading for Part I** (W1–W7, apart from the W2 lab) and the book to catch up with: GANs, normalizing flows, VAEs and diffusion have a chapter each. One section each in W8, W13, W14 |
| **BB** | Bishop & Bishop, *Deep Learning: Foundations and Concepts*, Springer, 2024 | W1–W7: the same ground from a consistently probabilistic point of view |
| **PML2** | Murphy, *Probabilistic Machine Learning: Advanced Topics*, MIT Press, 2023 (free PDF: <https://probml.github.io/pml-book/book2.html>) | A reference, not read chapter by chapter; Part IV covers the whole family of generative models |
| **TOM** | Tomczak, *Deep Generative Modeling*, 2nd ed., Springer, 2024 | W3, W4 and self-study: short chapters with PyTorch code |
| **PDM** | Lai, Song, Kim, Mitsufuji & Ermon, *The Principles of Diffusion Models*, arXiv:2510.21890, 2025 — a monograph on arXiv, **not a formally published textbook** | W5–W8 and W10: the variational, score and flow views in one framework, up to guidance, solvers and distillation. A reference in W13 and W14 |
| **FMG** | Lipman et al., *Flow Matching Guide and Code*, arXiv:2412.06264, 2024 — a tutorial with a PyTorch package | W7 and W10; a reference in W12 and W13 |
| **HE** | Holderrieth & Erives, *An Introduction to Flow Matching and Diffusion Models*, arXiv:2506.02070, 2025 — lecture notes of MIT 6.S184, whose [course site](https://diffusion.csail.mit.edu/) has three labs | W5–W8 and W10: the gentlest way into the mathematics. Its third lab (diffusion transformers and VAEs) in W13 |
| **RLT** | Capuano et al., *Robot Learning: A Tutorial*, arXiv:2510.12403, 2025 — a tutorial written alongside the LeRobot code, **not a peer-reviewed paper** | The shared robotics reading: W9 and W11; background for W1–W4, W13 and W14 |

No single book covers Parts II and III; from W9 on, each week's references are mostly papers. The sound week (W12) and the four speech examples (W1, W4, W7, W8) are taught in full depth in the sister course [Speech Processing and Human-Machine Interaction](https://hungshinlee.github.io/Speech-AI/) — see its W6, W8 and W13.

<!-- file: reading-table.md -->
## If You Read Only One Paper a Week

| Week | Topic | Paper |
|:----|:---------------|:-------------------------------------------------|
| W1 | The failure of averaging | Pan et al., **Much Ado About Noising: Dispelling the Myths of Generative Robotic Control**, ICLR 2026 (arXiv:2512.01809) — argues that coping with multimodal data is *not* what makes generative policies work; practice for the five questions |
| W2 | Platform lab | Florence et al., **Implicit Behavioral Cloning**, CoRL 2021 (arXiv:2109.00137) — read the motivation: the claim that plain regression cannot represent multimodal behaviour, which the lab lets you check on demonstrations you record yourself |
| W3 | VAE and ACT | Zhao et al., **Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware** (ACT), RSS 2023 (arXiv:2304.13705) — read the architecture figure and the ablations |
| W4 | Tokens and autoregression | Pertsch et al., **FAST: Efficient Action Tokenization for Vision-Language-Action Models**, arXiv:2501.09747, 2025 — start with why binning each dimension separately does badly on high-frequency actions |
| W5 | Diffusion and the score | Ho, Jain & Abbeel, **Denoising Diffusion Probabilistic Models**, NeurIPS 2020 (arXiv:2006.11239) — its $t$ is written $k$ in this course |
| W6 | Samplers and DDIM | Song, Meng & Ermon, **Denoising Diffusion Implicit Models**, ICLR 2021 (arXiv:2010.02502) — the same trained network with a different sampler; read how it avoids retraining |
| W7 | Flow matching | Lipman et al., **Flow Matching for Generative Modeling**, arXiv:2210.02747, 2022 — the step to understand is the marginalization |
| W8 | Conditioning and guidance | Bradley & Nakkiran, **Classifier-Free Guidance is a Predictor-Corrector**, arXiv:2408.09000, 2024 — shows that guidance does not sample from the distribution usually assumed |
| W9 | Diffusion Policy | Chi et al., **Diffusion Policy: Visuomotor Policy Learning via Action Diffusion**, RSS 2023 (arXiv:2303.04137) — then go back to the W1 paper |
| W10 | Real-time generation | Black et al., **Real-Time Execution of Action Chunking Flow Policies**, NeurIPS 2025 (arXiv:2506.07339) — follow the timeline |
| W11 | Vision-language-action models | Kim et al., **Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success** (OpenVLA-OFT), RSS 2025 (arXiv:2502.19645) — argues that parallel decoding with a plain L1 loss keeps up with more elaborate action heads. If you have time for a second, for the second half of the week: Lin et al., **Data Scaling Laws in Imitation Learning for Robotic Manipulation**, arXiv:2410.18647, 2024 — diversity against quantity: what to add when you collect more demonstrations |
| W12 | Streaming speech and full duplex | Guo et al., **StreamFlow: Streaming Flow Matching with Block-wise Guided Attention Mask for Speech Token Decoding**, NCMMSC 2025 (arXiv:2506.23986) — short; read it next to the W10 paper: the same handover between chunks, solved in training |
| W13 | Images, video and world models | Kang et al., **How Far is Video Generation from World Model: A Physical Law Perspective**, ICML 2025 (arXiv:2411.02385) — a negative result: the models did not carry physical laws beyond their training distribution. If you have time for a second, for the first half of the week: Rombach et al., **High-Resolution Image Synthesis with Latent Diffusion Models**, CVPR 2022 (arXiv:2112.10752) — where the two-stage recipe comes from |
| W14 | Evaluation and safety | Kress-Gazit et al., **Robot Learning as an Empirical Science: Best Practices for Policy Evaluation**, arXiv:2409.09491, 2024 — what to report along with a success rate |

<!-- file: toolchain.md -->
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
