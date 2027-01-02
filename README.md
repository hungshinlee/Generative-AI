# Generative-AI — Generative AI: Principles and Practice of Generative Modeling

**生成式 AI：生成模型的原理與實作**

A graduate course (Master's / PhD), taught in English: 14 weeks × 3 hours (13 lectures and one hands-on lab), with an optional lab project that runs through the term; slides and the course site are in English. Assessment is a written analysis of a research topic chosen by the student: a first version at the midterm (40%) and the revised, detailed version at the final (60%). There are no exams, and the lab project is not graded.

**Course site:** <https://hungshinlee.github.io/Generative-AI/>

**Lecturer:** [Hung-Shin Lee (李鴻欣)](https://web.ntnu.edu.tw/~hslee/)

**Semester:** Spring 2027 (115 學年度第 2 學期)

This repository holds the *public* side of the course: the website source, and — as each week opens — the slides and the classroom demo code. The teaching materials it is generated from (the full course outline and the speaker notes) are kept in a private repository and are not published.

## The course in one paragraph

The course is built around one question: **why is a modern robot policy — or a world model — a generative model, which failure does each of its parts fix, and how long does one sample take?** The principles of generative modeling are general; a robot gives them consequences, because its samples are executed rather than looked at. Each family of models is first built on two-dimensional toy data, each policy is compared with a well-tuned regression baseline, and every week fills in one row of the **generation budget** — what is generated, on what condition, along which path, in how much time, for how long it lasts, and who judges it. One week (W12) applies the same principles to sound, and four short speech examples appear along the way.

## Course map

| Part I — Foundations of Generative Modeling | Part II — Generative Policies | Part III — Sound, Video, Worlds, and Evaluation |
|---|---|---|
| W1 Why Robots Need Generative Models: Multimodal Data, the Failure of Averaging, and the Anatomy of a Generation Problem | W8 Conditioning and Guidance: Who the Model Listens To, and How Hard | W12 ♪ Speech: Keeping Up — Streaming Generation, Chunk Handoff, and Full-Duplex Dialogue |
| W2 ⚙ Platform Lab: Recording Your First Demonstrations in Simulation and Closing the Loop with a Regression Policy | W9 Diffusion Policy and Action Chunking: Turning a Generative Model into a Controller | W13 Images, Video, and World Models: Latent Diffusion and Controllable Video Generation |
| W3 Latent Variables and the VAE: From the ELBO to ACT | W10 Real-Time Generation: Few-Step Sampling, Distillation, and Real-Time Chunking | W14 Evaluation, Safety, and Open Problems: Who Decides Whether a Sample Is Good |
| W4 Autoregressive Generation and Tokenization: Turning a Continuous World into Tokens | W11 Vision-Language-Action Models: From VLMs to Actions, and Making One Work on a Low-Cost Arm |  |
| W5 Diffusion I: Noising, Denoising, and the Score |  |  |
| W6 Diffusion II: Continuous Generation Time, a Family of Samplers, and DDIM |  |  |
| W7 Flow Matching: Learning the Velocity Directly, and Its Relation to Diffusion |  |  |

⚙ marks the hands-on lab week; ♪ marks the sound week.

## What is published

Week 1 is open: its page, slides, a reading guide in English and in Chinese, and the two classroom demos under `demos/`. The other thirteen weeks are not open yet. Week pages open one at a time once each week's English version is ready; until a week opens, its page does not exist in this repository at all.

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
