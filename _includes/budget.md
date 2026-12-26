<!-- 此檔由 scripts/build_weeks.py 從課程大綱過濾產生，請勿直接編輯。大綱正本在 private repo（$COURSE_OUTLINE），改完請重跑腳本。 -->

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
