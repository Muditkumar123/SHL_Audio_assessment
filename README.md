# SHL spoken grammar scoring

A PyTorch pipeline that scores the grammar of spoken English from 1 to 5, using an audio clip and its transcript. It runs on CPU. A GPU is optional and was used only for extra testing.

## 1. Problem and approach
- **The data didn't match the brief, so we fixed it first.** 25 of the 100 ".wav" files are really MP4/AAC. Sample rates range from 8 to 48 kHz, and some files are stereo. Labels go up in half steps from 1.0 to 5.0. There are no transcripts, and `test.csv` has no labels. `prepare_data.py` uses ffmpeg to convert every file to 16 kHz mono PCM, then transcribes it with `openai/whisper-base.en`.
- **The model follows the brief exactly.**
  - **Encoders:** wav2vec2-base and bert-base-uncased, both frozen. Each has a learnable softmax-weighted mix of all 13 hidden layers.
  - **Audio:** project to d = 256, then one Transformer encoder layer (4 heads, key padding mask), then masked attention pooling → **a**.
  - **Text:** project to d, then a BiGRU on packed sequences, then masked mean and max pooling, concatenated and projected → **t**.
  - **Cross:** text tokens attend to audio frames (with an audio key padding mask), then residual + LayerNorm, then masked mean → **c**.
  - **Fusion:** gate logits from cat[a, t, c], with a softmax across the 3 sources for each dimension.
  - **Head:** an MLP.
- **How predictions stay in [1, 5]:** the head outputs `1 + 4·sigmoid(z)`. This is bounded by construction and has smooth gradients everywhere, unlike clipping.
- **Loss:** `0.5·L1 + 0.5·MSE` (`--w_l1`, `--w_mse`). MSE trains directly toward the RMSE metric. L1 is robust to label noise, which matters with 68 labelled clips.
- **Optimizer:** AdamW with weight decay 0.01. Biases, LayerNorm and the layer-mix scalars get no decay: any parameter with `ndim ≤ 1`, asserted in code. There are 4 groups, printed at start:

  | Group | Learning rate | Contents |
  |---|---|---|
  | Sequence layers (projections, Transformer, GRU, cross-attention, pooling scorer) | 1e-4 | weights with decay, and their biases and norms without |
  | Head (layer-mix scalars, gate, MLP) | 1e-3 | weights with decay, and the rest without |

  The brief's example rate for the sequence layers was 1e-5. We chose 1e-4 because those layers start from scratch and only train for 3 epochs, and at 1e-5 they would barely move. The head and gate are small and have to adapt quickly. The schedule is linear warmup over 10% of steps, then cosine decay to 0, stepped once per optimizer step.
- **Data loader:** reads the wav from disk on each request, keeps the first `--max_audio_sec` (default 15 s, so a CPU epoch takes about 4.5 min), then augments (training only), then normalises to zero mean and unit variance.
  - Augmentation is a gain of ±6 dB, then Gaussian noise at a signal-to-noise ratio of 15–30 dB.
  - It uses torch's random generator only, so each DataLoader worker gets its own seed. `worker_init_fn` also seeds `random` and `numpy`. A fixed `--seed` reproduces a run.
- **Two known limits, stated rather than hidden:**
  1. wav2vec2-base is used without an attention mask, as it was trained, so zero-padding shifts its first-layer GroupNorm. Validation and test therefore run at batch size 1, so a clip's score never depends on its batch-mates.
  2. Whisper may correct some spoken grammar errors. It kept at least one ("My stay at a resort it was…"), but the text side probably sees cleaner grammar than was actually spoken. Also, the transcript covers the whole clip, while the audio is cut to 15 s.

## 2. How to run
```powershell
pip install -r requirements.txt pytest
```
ffmpeg must be on PATH. Put the dataset in `dataset/` (`csvs/`, `audios/`).
```powershell
python prepare_data.py
```
This writes `data/wav16k/` and `data/transcripts.csv`.
```powershell
python train.py
```
CPU by default. Prints the parameter counts, the 4 groups, the per-epoch loss terms, gradient norm, and validation Pearson and RMSE. Writes `ckpt.pt`, which holds only the trainable weights, the args and the validation ids. Add `--device cuda` for an optional GPU run.
```powershell
python test.py --ckpt ckpt.pt --split val
```
Prints Pearson and RMSE. Use `--split test` to write predictions for the 32 unlabelled test clips. Either way it writes `preds.csv` (`id,true_score,pred_score`) in the original csv order.
```powershell
python -m pytest -q tests
```
9 checks. See section 6.

## 3. Results
The validation set is a stratified 20% of train.csv: 13 clips, re-drawn for each seed. **With 13 clips, differences below about 0.1 RMSE or 0.2 Pearson are noise.** The full log is in [RESULTS.md](RESULTS.md).

| Run | Device | Val Pearson | Val RMSE |
|---|---|---|---|
| Predict the training-set mean (seed 42 split) | n/a | n/a | 0.789 |
| Baseline, 3 epochs, 15 s (seed 42) | CPU | 0.246 | 0.776 |
| Same, repeated on GPU | GPU | 0.252 | 0.778 |

The CPU and GPU runs agree within 0.002 RMSE. Only dropout's random numbers differ between devices.

**15 s vs 30 s of audio, 3 seeds on GPU.** The decision rule was written down before any 30 s result was seen.

| Seed | Floor RMSE | 15 s Pearson / RMSE | 30 s Pearson / RMSE |
|---|---|---|---|
| 42 | 0.789 | 0.252 / 0.778 | 0.339 / 0.768 |
| 1 | 0.830 | 0.027 / **0.858** | 0.047 / **0.836** |
| 2 | 0.685 | 0.510 / 0.651 | 0.692 / 0.599 |

- **The default stays 15 s.** 30 s is better on every seed in both metrics. But its average RMSE gain (0.028) is only about a quarter of the spread between splits (SD 0.104), and on seed 1 neither setting beats the mean predictor. Winning 3 times out of 3 has a sign-test p-value of 0.125, so this is suggestive, not proven.
- **What we can honestly claim:** the pipeline is correct and verified (section 6). Whether the model learns grammar that holds up on new clips **can't be shown with 55 training clips**. The split you happen to draw moves RMSE by about 0.2, more than any setting we tried.

## 4. What failed, and why
- **A 1-epoch run only matched the mean predictor** (RMSE 0.786 vs 0.789). With 3 epochs, training loss kept falling (0.70 → 0.53) while validation stayed flat. On 55 clips, the 3M trainable parameters fit the training set faster than they generalise.
- **The 30 s run on CPU was stopped for time** (about 9 minutes per epoch while the CPU was shared). We moved the comparison to GPU, running both settings there so the device doesn't skew it.
- **Codex's sandbox couldn't write to the shared `.git`.** It committed in a copy of the repo, and those commits were brought into `main` (`c52390d`, `d84ff24`). It was later replaced by a Claude Sonnet session for the remaining tests.
- **Environment:** an old local TensorFlow 2.8 crashes `transformers` on import. Every script sets `USE_TF=0` before importing it.

## 5. What we'd do next
- k-fold or repeated cross-validation over all 68 labelled clips instead of a single 13-clip holdout, then re-test 30 s vs 15 s.
- An ASR model that keeps disfluencies and errors (or forced alignment), so the text side sees the grammar that was actually spoken. Also align the transcript to the audio window that is kept.
- A wav2vec2 variant trained with attention masks (for example `wav2vec2-large-lv60`), so training batches have no padding leak.
- Simple baselines for comparison: ridge regression on grammar-error rate, words per second and transcript length.

## 6. How AI tools were used, and how each part was checked
Design decisions and their justifications are in [APPROACH.md](APPROACH.md). Walkthrough notes are in [STUDY.md](STUDY.md).

Four AI sessions worked from a shared spec ([SPEC.md](SPEC.md)) and a shared message board ([CHANNEL.md](CHANNEL.md), with every request, review and decision timestamped).

| Who | Built | How it was checked |
|---|---|---|
| Claude (tech lead) | SPEC.md, RESULTS.md, this README; all decisions | Read the raw data before trusting the brief (found the MP4 files, mixed sample rates, missing transcripts); reviewed every commit against the spec in CHANNEL.md; wrote the 15 s vs 30 s decision rule before seeing results |
| Claude (Pipeline) | `prepare_data.py`, `train.py` | Self-checks: CPU vs GPU predictions identical; padding has no effect (difference ≤ 2e-7); the 4 groups and the hand-worked metric reproduced |
| Codex | `test.py`, `tests/test_metrics.py` | Metric against hand-worked values (RMSE √(1/3), Pearson √(27/28)); learning-rate schedule shape; `test.py` reproduces train.py's numbers (0.2875 / 0.7860) |
| Claude Sonnet (tests) | `tests/test_model.py`, `tests/test_data.py` | GRU packing and audio padding mask have no effect; gate weights sum to 1 per dimension; output in [1, 5]; the 4 groups and their members; no augmentation at evaluation; workers draw different values and the seed reproduces batches |
| Candidate | Direction, scope and final decisions; ran the agents; reviewed decisions in CHANNEL.md | n/a |

**AI session link:** https://claude.ai/code/cshk_01KBJ4eSXLaL4yhspF8Su8KBBw87VthjVifq1TxoDzCkyy

[CHANNEL.md](CHANNEL.md) is the exported record of how the sessions coordinated: every request, report, review and decision between the sessions, with timestamps.
