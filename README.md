# Generative-AI — Generative AI: Principles and Practice of Generative Modeling

**生成式 AI：生成模型的原理與實作**

A graduate course (Master's / PhD): 14 weeks × 3 hours of lectures in Mandarin, with an optional hands-on exercise every week; slides and the course site are in English. Assessment is a midterm report (40%) and a final paper (60%); the weekly exercises count as bonus credit.

**Course site:** <https://hungshinlee.github.io/Generative-AI/>

**Lecturer:** [Hung-Shin Lee (李鴻欣)](https://web.ntnu.edu.tw/~hslee/)

**Semester:** Spring 2027 (115 學年度第 2 學期)

This repository holds the *public* side of the course: the website source, and — as each week opens — the slides and the classroom demo code. The teaching materials it is generated from (the full course outline and the speaker notes) are kept in a private repository and are not published.

## The course in one paragraph

The course is built around one question: **why is a modern robot policy — or a world model — a generative model, which failure does each of its parts fix, and how long does one sample take?** The principles of generative modeling are general; a robot gives them consequences, because its samples are executed rather than looked at. Each family of models is first built on two-dimensional toy data, each policy is compared with a well-tuned regression baseline, and every week fills in one row of the **generation budget** — what is generated, on what condition, along which path, in how much time, for how long it lasts, and who judges it. Two weeks (W10, W11) apply the same principles to sound.

## Course map

| Part I — Foundations of Generative Modeling | Part II — Generative Policies | Part III — Sound, Video, Worlds, and Evaluation |
|---|---|---|
| W1 Why Robots Need Generative Models: Multimodal Data, the Failure of Averaging, and the Anatomy of a Generation Problem | W6 Conditioning and Guidance: Who the Model Listens To, and How Hard | W10 ♪ Speech I: What Sound Becomes and How It Is Generated — Neural Codecs, Autoregression over Tokens, and Flow Matching |
| W2 Latent Variables and the VAE: From the ELBO to ACT | W7 Diffusion Policy and Action Chunking: Turning a Generative Model into a Controller | W11 ♪ Speech II: Keeping Up — Streaming Generation, Chunk Handoff, and Full-Duplex Dialogue |
| W3 Autoregressive Generation and Tokenization: Turning a Continuous World into Tokens | W8 Real-Time Generation: Few-Step Sampling, Distillation, and Real-Time Chunking | W12 Image and Video Generation: Latent Diffusion, DiT, and Video Tokenizers |
| W4 Diffusion I: Noising, Denoising, and the Score | W9 Vision-Language-Action Models: From VLMs to Actions to Your Own Arm — Architecture, Pre-Training, Fine-Tuning, and Post-Training | W13 World Models as Generative Simulators and Data Engines: Controllable Video Generation and the Data It Makes |
| W5 Diffusion II and Flow Matching: From SDEs to ODEs, and Straightening the Path | | W14 Evaluation, Safety, and Open Problems: Who Decides Whether a Sample Is Good |

♪ marks the two sound weeks.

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
