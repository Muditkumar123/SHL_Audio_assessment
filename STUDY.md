# STUDY: walkthrough prep

Read this top to bottom before the interview. Each section covers one part of `train.py` and the questions you're likely to get about it.

## 0. The 30-second pitch
"I turned the brief into a spec and found the data didn't match it: MP4 files posing as wavs, mixed sample rates, and no transcripts. I fixed that with ffmpeg and Whisper. The model is built exactly to the brief. I proved each requirement with a test rather than trusting the AI's code. The honest result is that the pipeline is verified, but with 55 training clips the model doesn't reliably beat predicting the mean, and I measured that with 3 seeds instead of overclaiming."

## 1. Shapes through one forward pass (B = batch, d = 256)
| Step | Tensor | Shape |
|---|---|---|
| Input wav | `wav` | [B, S] samples (15 s = 240,000) |
| wav2vec2 hidden states | 13 × | [B, F, 768], F ≈ S/320 ≈ 749 frames (20 ms each) |
| Layer mix + projection | `x` | [B, F, 256] |
| Frame padding mask | `a_pad` | [B, F], True = padding |
| Transformer + attention pool | `a` | [B, 256] |
| BERT hidden states | 13 × | [B, L, 768], L = tokens |
| Projection + BiGRU | `y` | [B, L, 256] (128 per direction) |
| Mean ⊕ max → Linear | `t` | [B, 512] → [B, 256] |
| Cross-attention + LayerNorm | `h` | [B, L, 256] (one output per text token) |
| Masked mean | `c` | [B, 256] |
| Gate logits → view → softmax | `w` | [B, 3, 256], sums to 1 over dim 1 |
| Fusion | `f` | [B, 256] |
| Head → 1 + 4σ | score | [B] |

## 2. Key concepts, one line each
- **Frozen encoder:** `requires_grad_(False)` plus `torch.no_grad()` in the forward pass, so no gradients and no activation memory are kept. `train()` is overridden so the encoders stay in eval mode, meaning dropout is off inside them.
- **Softmax layer mix:** `w = softmax(params)`, then `sum_l w_l · H_l`. Starting params at 0 gives an equal average. It is learnable, so the model picks which layers matter for grammar.
- **Key padding mask:** True marks positions that attention must ignore. Their scores become −inf before the softmax, so they get exactly 0 weight.
- **Packed sequence:** the GRU processes each sequence only up to its true length. Without packing, the backward GRU would start on padding tokens and carry that state into the real ones.
- **Masked mean:** `sum(y·mask) / length`. **Masked max:** fill padding with −inf first.
- **Cross-attention:** Q comes from the text tokens, K and V from the audio frames. Each word looks for the audio frames that match it. The residual and LayerNorm keep the original token information.
- **Gated fusion:** for each of the 256 dimensions, the model decides how much to trust audio, text or cross. The softmax is over the 3 sources (dim=1), not over the dimensions.
- **1 + 4·sigmoid:** sigmoid ∈ (0, 1), so the score is in (1, 5). Clamping would have zero gradient outside the range.
- **AdamW:** weight decay is applied directly to the weights, not mixed into the gradient as L2 is. There's no decay on biases and norms, because shrinking them toward 0 doesn't regularise anything useful. There's none on the layer-mix scalars either, because decay would push them toward an equal average.
- **Warmup and cosine:** the learning rate ramps up linearly from 0, then follows a half cosine down to 0. `LambdaLR` multiplies each group's base rate, so both rates (1e-4 and 1e-3) follow the same shape.
- **Gradient norm:** the L2 norm over all trainable gradients, measured before clipping.
- **Pearson vs RMSE:** Pearson measures ranking and linear agreement and ignores a constant offset. RMSE measures absolute error. A model that always predicts the mean has RMSE equal to the label spread, and its Pearson is undefined.

## 3. Likely questions, with answers
**Q: Why not pass attention_mask to wav2vec2?**
wav2vec2-base uses GroupNorm in its first conv layer and was trained without masks. The HF docs say to zero-pad and pass no mask for this model. The cost is that padding shifts the normalisation statistics. I measured about 0.07 on the output, so evaluation runs at batch size 1.

**Q: How do you know padding doesn't leak elsewhere?**
There are tests. Adding 7 padding tokens leaves `t` unchanged to 1e-5 (measured 2e-7), and adding 9 junk padding frames (×10 magnitude) leaves `a` unchanged.

**Q: How do the 2 workers avoid repeating each other's random draws?**
PyTorch seeds each worker's torch generator with base_seed + worker_id. The augmentation uses only torch's generator, and `worker_init_fn` seeds numpy and random from `torch.initial_seed()` too. The base seed comes from a seeded `torch.Generator`, so runs reproduce. A test checks 4 distinct draws, and that the same seed gives identical batches.

**Q: Why the order: truncate, then augment, then normalise?**
The brief specifies truncate, then augment, then pre-process. **Be ready for the follow-up:** per-clip zero-mean, unit-variance normalisation undoes any pure gain. The noise is also added relative to the (gained) signal power. So after normalisation, the ±6 dB gain has almost no effect on what wav2vec2 sees, and only the noise matters. The gain is implemented as the brief requires. It would matter if the pre-processing kept the absolute level (for example a fixed global scale, or no normalisation). Saying this shows you checked the interaction instead of just ticking the box.

**Q: How is the noise SNR computed?**
`noise_power = mean(x²) / 10^(snr/10)`, then add `randn · sqrt(noise_power)`. It's computed after the gain, so the SNR is relative to the gained signal.

**Q: Why 4 parameter groups?**
They are {sequence layers, head} × {decay, no decay}. The brief asks for 2 learning rates and a weight-decay split, which gives 2 × 2 = 4. The rule for no decay is `p.ndim <= 1`.

**Q: Why is your learning rate 10× the brief's example?**
The sequence layers start from random weights and get only 42 optimizer steps. At 1e-5 they would stay near their initial values. The brief says to choose and justify, and I didn't tune it on validation.

**Q: Why save only the trainable weights?**
The frozen weights are identical to the hub versions, which saves about 800 MB. When loading, `strict=False` plus an assert that only `audio_enc.`/`text_enc.` keys are missing keeps it safe.

**Q: Your model barely beats the mean. Isn't that a failure?**
The brief's bar is a correct pipeline. With 55 clips and a 13-clip validation set, a single number is noise. I measured the noise: across 3 seeds, the split moves RMSE by about 0.2, so I reported that rather than a cherry-picked split. Seed 2 reaches Pearson 0.51 (0.69 at 30 s), so there is some signal on some splits.

**Q: Why is RMSE on seed 1 worse than the mean predictor?**
That validation split is harder: its labels sit further from the training mean (floor 0.830 vs 0.685 on seed 2), and the model's predictions spread out without ranking those clips correctly (Pearson 0.03). With 13 clips, one or two outliers dominate the result.

**Q: How did you check the AI's code?**
- A spec written before any code.
- A review of every commit against the spec, in CHANNEL.md.
- A metric checked against hand-worked values: RMSE √(1/3) = 0.577 and Pearson √(27/28) = 0.982 for [1,2,3] vs [1,2,4].
- Tests for each requirement.
- `test.py` reproducing train.py's numbers.
- CPU and GPU giving identical predictions.
- A decision rule fixed before seeing the results.

**Q: What about the Whisper bias?**
Whisper's language model tends to output fluent text, so some errors get "fixed". It isn't total: clip audio_80 keeps "My stay at a resort it was". The fix would be an ASR model that keeps errors and disfluencies, or human transcripts.

**Q: What else would you try?**
k-fold CV, then retest 30 s, then simple baselines such as ridge regression on error rate and speech rate, then a masked wav2vec2 variant, then ordinal loss or QWK for the half-step labels.

## 4. Hand calculations to rehearse
- **RMSE** of [1,2,3] vs [1,2,4]: errors 0, 0, 1 → √(1/3) = **0.577**
- **Pearson**: x deviations −1, 0, 1; y deviations −4/3, −1/3, 5/3 → covariance 3, √(2 · 42/9) = √(28/3) → 3/√(28/3) = √(27/28) = **0.982**
- **Warmup steps**: 3 epochs × 14 steps = 42; int(0.1 × 42) = **4** warmup steps
- **wav2vec2 frames**: 15 s × 50 frames/s ≈ **749** frames
- **Sign test**: 3/3 wins by chance = (1/2)³ = **0.125**

## 5. Numbers to know by heart
| Item | Value |
|---|---|
| Labelled / test clips | 68 / 32 (train 55, val 13) |
| Frozen / trainable params | 203.9M / 3.02M |
| Seed 42 floor / CPU baseline RMSE | 0.789 / 0.776 |
| 15 s vs 30 s average RMSE gain | 0.028 (SD of the 15 s runs across splits: 0.104) |
| CPU epoch time | about 4.5 min at 15 s |
| GPU run | about 3.5 min for 3 epochs (GTX 1650) |
