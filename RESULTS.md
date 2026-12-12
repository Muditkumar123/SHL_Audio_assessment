# RESULTS (val split, 13 clips: differences under ~0.1 RMSE or ~0.2 Pearson are noise)

| # | Change | Val Pearson | Val RMSE | Epochs | Notes |
|---|---|---|---|---|---|
| 0 | Predict train mean (2.845) | n/a | 0.789 | 0 | floor to beat |
| 1 | SPEC defaults, smoke run | 0.288 | 0.786 | 1 | 1ca6e6c; ~5.5 min with Whisper sharing the CPU; mean grad norm 3.85 (clip at 1.0 is active) |
| 2 | SPEC defaults (baseline) | 0.246 | 0.776 | 3 | ckpt_base.pt; per epoch RMSE 0.824 → 0.764 → 0.776; train loss 0.70 → 0.53 keeps falling, val flat → beats the floor by 0.013, **within noise** |
| 3 | + max_audio_sec 30 | | | 3 | audio covers more of what the transcript says |

## Decision rule for 30 s vs 15 s (fixed at 10:38, before any 30 s result was seen)
GPU runs, seeds 42/1/2. Each seed's two runs share the same val split, so they are paired. Prefer 30 s only if **all** of these hold:
1. RMSE(30 s) < RMSE(15 s) on every seed (3/3. Even 3/3 is only suggestive: one-sided sign test p = 0.125).
2. mean(RMSE₁₅ − RMSE₃₀) > max(SD(RMSE₁₅ over the 3 seeds, ddof=1), 0.05).
3. Pearson(30 s) ≥ Pearson(15 s) on every seed (no averaging).
4. Both settings beat the train-mean floor RMSE on every seed's split. Otherwise the comparison is moot.
Clarification (10:39, no 30 s final result seen yet): rule 3 is ≥, so a tie passes. Values are compared at 3 decimals, as logged.
If fewer than 3 seed pairs finish, the result is **inconclusive** and the default stays 15 s. 30 s also roughly doubles CPU time per epoch, which is a cost on the mandatory CPU path.

| Seed | Floor RMSE | 15 s Pearson | 15 s RMSE | 30 s Pearson | 30 s RMSE |
|---|---|---|---|---|---|
| 42 | 0.789 | 0.252 | 0.778 | 0.339 | 0.768 |
| 1 | 0.830 | 0.027 | 0.858 | 0.047 | 0.836 |
| 2 | 0.685 | 0.510 | 0.651 | 0.692 | 0.599 |

10:43 status: rule 4 already fails on seed 1. 15 s RMSE 0.858 is worse than that split's floor 0.830, so **the default stays 15 s whatever the remaining runs show.** Seed 42 alone favours 30 s by 0.010 RMSE, which is below the 0.05 bar.

### Verdict (10:53, all 6 runs finished)
| Rule | Result |
|---|---|
| 1. 30 s lower RMSE on every seed | ✅ 3/3 (Δ = +0.010, +0.022, +0.052) |
| 2. mean Δ > max(SD₁₅, 0.05) | ❌ mean Δ 0.028 < SD₁₅ 0.104 |
| 3. Pearson(30 s) ≥ Pearson(15 s) on every seed | ✅ 3/3 (+0.087, +0.020, +0.182) |
| 4. Both beat the floor on every split | ❌ seed 1: 15 s 0.858 and 30 s 0.836 > floor 0.830 |

**Default stays 15 s.** 30 s wins in direction on every split (suggestive, sign test p = 0.125), but the gain is about a quarter of the split-to-split spread, and on seed 1 neither setting beats the mean. Next step with more time or data: re-test 30 s with more seeds or k-fold.
