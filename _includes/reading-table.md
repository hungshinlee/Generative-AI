<!-- 此檔由 scripts/build_weeks.py 從課程大綱過濾產生，請勿直接編輯。大綱正本在 private repo（$COURSE_OUTLINE），改完請重跑腳本。 -->

## If You Read Only One Paper a Week

| Week | Topic | Paper |
|:----|:---------------|:-------------------------------------------------|
| [W1](weeks/w01.qmd) | The failure of averaging | Pan et al., **Much Ado About Noising: Dispelling the Myths of Generative Robotic Control**, ICLR 2026 (arXiv:2512.01809) — argues that coping with multimodal data is *not* what makes generative policies work; practice for the five questions |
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
