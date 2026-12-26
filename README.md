# Generative-AI — Generative AI: Principles and Practice of Generative Modeling

**生成式 AI：生成模型的原理與實作**

A graduate course (Master's / PhD), taught in English: 16 weeks × 3 hours (15 lectures and one hands-on lab), with a lab project that runs through the term; slides and the course site are in English. Assessment is a midterm exam (20%), a final exam (20%) and the milestones of the lab project (60%).

**Course site:** <https://hungshinlee.github.io/Generative-AI/>

**Lecturer:** [Hung-Shin Lee (李鴻欣)](https://web.ntnu.edu.tw/~hslee/)

**Semester:** Spring 2027 (115 學年度第 2 學期)

This repository holds the *public* side of the course: the website source, and — as each week opens — the slides and the classroom demo code. The teaching materials it is generated from (the full course outline and the speaker notes) are kept in a private repository and are not published.

## The course in one paragraph

The course is built around one question: **why is a modern robot policy — or a world model — a generative model, which failure does each of its parts fix, and how long does one sample take?** The principles of generative modeling are general; a robot gives them consequences, because its samples are executed rather than looked at. Each family of models is first built on two-dimensional toy data, each policy is compared with a well-tuned regression baseline, and every week fills in one row of the **generation budget** — what is generated, on what condition, along which path, in how much time, for how long it lasts, and who judges it. One week (W13) applies the same principles to sound, and four short speech examples appear along the way.

## Course map

| Part I — Foundations of Generative Modeling | Part II — Generative Policies | Part III — Sound, Video, Worlds, and Evaluation |
|---|---|---|
| W1 Why Robots Need Generative Models: Multimodal Data, the Failure of Averaging, and the Anatomy of a Generation Problem | W8 Conditioning and Guidance: Who the Model Listens To, and How Hard | W13 ♪ Speech: Keeping Up — Streaming Generation, Chunk Handoff, and Full-Duplex Dialogue |
| W2 ⚙ Platform Lab: Recording Your First Demonstrations in Simulation and Closing the Loop with a Regression Policy | W9 Diffusion Policy and Action Chunking: Turning a Generative Model into a Controller | W14 Image and Video Generation: Latent Diffusion, DiT, and Video Tokenizers |
| W3 Latent Variables and the VAE: From the ELBO to ACT | W10 Real-Time Generation: Few-Step Sampling, Distillation, and Real-Time Chunking | W15 World Models as Generative Simulators and Data Engines: Controllable Video Generation and the Data It Makes |
| W4 Autoregressive Generation and Tokenization: Turning a Continuous World into Tokens | W11 Vision-Language-Action Models I: From VLMs to Actions — Architecture and Pre-Training | W16 Evaluation, Safety, and Open Problems: Who Decides Whether a Sample Is Good |
| W5 Diffusion I: Noising, Denoising, and the Score | W12 Vision-Language-Action Models II: Making One Work on a Low-Cost Arm — Public Data, Training from Scratch vs. Fine-Tuning, and Post-Training |  |
| W6 Diffusion II: Continuous Generation Time, a Family of Samplers, and DDIM |  |  |
| W7 Flow Matching: Learning the Velocity Directly, Straightening the Path, and Its Relation to Diffusion |  |  |

⚙ marks the hands-on lab week; ♪ marks the sound week.

## What is published

The site has its skeleton — home, syllabus, resources — and **no week is open yet**. Week pages open one at a time once each week's English version is ready; until a week opens, its page does not exist in this repository at all.

## Repository layout

Files marked ⚙︎ are generated and are overwritten on the next publish; do not edit them by hand.

| Path | What it is |
|---|---|
| `_quarto.yml` | Site configuration: navbar, sidebar, and the render list (which weeks are open) |
| `index.qmd`, `syllabus.qmd`, `resources.qmd` | The site's own pages |
| `slides.qmd` ⚙︎ | The slide index |
| `weeks/wNN.qmd` ⚙︎ | One page per **open** week, filtered from the course outline |
| `_includes/*.md` ⚙︎ | Fragments included by the pages: course map, weekly schedule, generation budget, textbooks, reading table, toolchain |
| `docs/site-en.md` | The hand-written English source of the course-level fragments |
| `scripts/build_weeks.py`, `scripts/visibility.py` | The build and the visibility filter (deny by default) |
| `styles.scss`, `_present-mode.html` | Styling; presentation mode (press `z`) |
| `.github/workflows/publish.yml` | Leak check, `quarto render`, deploy to GitHub Pages |

## Building locally

```bash
quarto preview
```

The weekly pages are regenerated from the private outline by the lecturer's publishing script; they cannot be rebuilt from this repository alone.
