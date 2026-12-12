# SPEC: Spoken grammar scoring (SHL, 90 min)

## Task (one sentence)
A PyTorch model, trainable on CPU, that predicts a 1–5 grammar score (half-step labels) from a speech clip and its ASR transcript. It must use the exact architecture, loss, data loader, optimizer and printouts the brief lists.

## Deliverables (public GitHub repo)
- `train.py`: ONE file with every class and function needed for training. Prints: frozen and trainable param counts, and lr + weight decay of each of the 4 param groups (at start). Prints each epoch: L1, MSE, total loss, grad norm, val Pearson, val RMSE. Saves a checkpoint.
- `test.py`: loads the checkpoint, prints the same metrics, writes `preds.csv` (`id,true_score,pred_score`) in the original metadata file order.
  - `--split val` (default): the val ids taken from the checkpoint, in train.csv order. Prints Pearson and RMSE.
  - `--split test`: every row of test.csv, in file order, with `true_score` left empty (no labels exist), so no metrics.
- `prepare_data.py`: run once (see Data). Not part of training, so train.py stays a single file.
- `README.md`: approach, run commands, results, and the AI session export or link (required).
- Pass bar: the first epoch is visibly running from the CLI. **Get there first, then improve.**

## Data (checked by the tech lead at 09:35; the real data differs from the brief)
- Raw files: `dataset/csvs/train.csv` (`filename,label`, 68 rows) and `dataset/csvs/test.csv` (`filename`, 32 rows, **no labels**). Audio is `dataset/audios/{train,test}/<filename>.wav`, and all 100 files exist.
- **Labels are half-steps** from 1.0 to 5.0, not integers: {1:1, 1.5:1, 2:15, 2.5:12, 3:25, 3.5:7, 4:2, 4.5:2, 5:3}, mean 2.85. They are skewed toward 2–3.
- **The audio is not uniform 16 kHz mono.** Sample rates are 8k, 16k, 22.05k, 44.1k and 48k. 9 files are stereo. **25 ".wav" files are really MP4/AAC**, and soundfile can't open them. Durations are 24–60 s.
- **There are no transcripts.** We have to produce them with ASR.
- `prepare_data.py` (Pipeline) does two things:
  1. Convert every file with `ffmpeg -i in -ac 1 -ar 16000 -c:a pcm_s16le` (ffmpeg is installed) into `data/wav16k/{train,test}/<filename>.wav`.
  2. Transcribe the 16k files with `openai/whisper-base.en` through the HF `pipeline("automatic-speech-recognition", chunk_length_s=30)`, greedy, on CPU, into `data/transcripts.csv` (`split,filename,text`). Run it in the background as soon as it's written.
- train.py's Dataset reads `data/wav16k/...` from disk on each request and asserts sr == 16000.
- Caveat for the README: Whisper tends to "fix" grammar errors, so the text stream sees cleaner grammar than was actually spoken. This is a known bias we're stating, not fixing.
- Env: torch 2.0.1 is installed; transformers and torchaudio are not. `pip install "transformers==4.46.3"`. Pin it, because newer transformers needs a newer torch and refuses to load `.bin` weights on torch < 2.6. Don't use torchaudio (soundfile is installed). **Every script's first lines set `os.environ.setdefault("USE_TF", "0")` before any transformers import.** The local TF 2.8 crashes the import because of a protobuf conflict.
- Split: stratified 80/20 on train.csv by `round(label)`, seed 42 → ~14 val clips. Save the val ids in the checkpoint. With 14 val clips, any metric is very noisy.

## Interface (do not change without the tech lead)
`train.py` exposes these at top level (test.py imports them):
- `GrammarDataset(rows, data_dir, max_audio_sec, train: bool)` → `__getitem__` returns `{"id", "wav": FloatTensor[T], "text": str, "score": float}`
- `Collate(tokenizer)`: a picklable class, not a lambda. Returns `wav [B,T]`, `wav_len [B]`, `input_ids`, `attention_mask`, `score [B]`, `ids`
- `GrammarScorer(d=256)`: `forward(wav, wav_len, input_ids, attention_mask) -> FloatTensor[B]` in [1, 5]
- `compute_metrics(preds, targets) -> {"pearson", "rmse"}` over the WHOLE set (concat all batches first)
- `build_param_groups(model, lr_seq, lr_head, wd=0.01) -> list[dict]` (4 groups)

## Model (brief steps 1–5; pin these choices)
- Encoders: `facebook/wav2vec2-base` and `bert-base-uncased`, `requires_grad=False`, kept in `.eval()` even during training, run under `torch.no_grad()`. `output_hidden_states=True` gives 13 layers each.
- **wav2vec2-base: do NOT pass attention_mask** (it was trained without one; HF docs say zero-pad). Frame mask from `encoder._get_feat_extract_output_lengths(wav_len)`.
- Pre-processing (after augmentation): per-clip zero-mean/unit-var on the unpadded samples (what Wav2Vec2FeatureExtractor does).
- Layer mix: `nn.Parameter(torch.zeros(13))` → softmax → weighted sum. One per encoder.
- Audio: Linear(768→d) → `TransformerEncoderLayer(d, nhead=4, batch_first=True)` with `src_key_padding_mask` (True = pad) → masked attention pooling (Linear(d→1), masked_fill −inf, softmax) → `a`. Keep the frame seq.
- Text: Linear(768→d) → `GRU(d, d//2, bidirectional=True, batch_first=True)` via `pack_padded_sequence(lengths.cpu(), enforce_sorted=False)` and `pad_packed_sequence(total_length=L)` → concat [masked mean, masked max] → Linear(2d→d) → `t`. Keep the token seq.
- Cross: `MultiheadAttention(d, 4, batch_first=True)`, query = text seq, key/value = audio seq, `key_padding_mask` = audio pad → LayerNorm(text + attn) → masked mean over text tokens → `c`.
- Fusion: Linear(3d→3d) on cat[a,t,c] → view(B,3,d) → softmax(dim=1) → sum(w · stack[a,t,c]).
- Head: Linear(d→d/2) → GELU → Dropout(0.1) → Linear(→1) → **`1 + 4·sigmoid(z)`** (this is how predictions stay in [1, 5]; state it in the README).

## Loss
`total = w_l1·L1 + w_mse·MSE`, CLI `--w_l1 0.5 --w_mse 0.5`. Why: MSE targets the RMSE metric; L1 is robust to noisy labels on 100 samples.

## Data loading / augmentation
- Read the wav from disk in `__getitem__` (soundfile/torchaudio) → truncate to the first `--max_audio_sec` (default **15**, so CPU epochs stay ~minutes; say so) → train-only aug → pre-processing.
- Aug: gain `U(−6, 6)` dB (`x·10^(dB/20)`), then Gaussian noise at SNR `U(15, 30)` dB (`noise_power = signal_power / 10^(snr/10)`). Off when `train=False`.
- RNG: use **torch** RNG only inside the dataset (torch already gives each worker a distinct seed). Also `worker_init_fn` seeds `random` and `numpy` from `torch.initial_seed() % 2**32`. DataLoader `generator=torch.Generator().manual_seed(seed)`. `--seed` sets everything.
- Windows: everything at top level, `if __name__ == "__main__":` guard, `--num_workers 2` must run.

## Training
- AdamW. **4 groups** = {seq, head} × {decay 0.01, no decay}. No decay = any param with `ndim <= 1` (biases, LayerNorm, layer-weight scalars). Assert the layer scalars land in no-decay.
- seq group: projections, Transformer layer, attention-pool scorer, GRU, text-vector Linear, cross-attn + its LayerNorm. head group: both layer-weight scalars, gate Linear, MLP head.
- LRs: `--lr_seq 1e-4 --lr_head 1e-3`. Why: the seq layers are trained from scratch on a few epochs, so the brief's 1e-5 would barely move them. The head and gates are small and need to move fast. Print all 4 groups.
- Schedule: `LambdaLR`, linear warmup over 10% of total steps, then cosine to 0. `scheduler.step()` after every `optimizer.step()`.
- Grad norm: `clip_grad_norm_(trainable, 1.0)` returns the pre-clip norm; print the epoch mean.
- Defaults: `--epochs 3 --batch_size 4 --d 256`. Checkpoint `ckpt.pt` = **trainable params only** + args + val_ids (no 800 MB of frozen weights). test.py loads with `strict=False` and asserts the missing keys are all encoder keys.

## Metric
- Pearson (`np.corrcoef`; if preds are constant → print nan and warn) and RMSE, on all val predictions together.
- Reference row: predict the train mean → RMSE baseline. The model must beat it to claim anything.

## Verification (Codex: `tests/`, each a fast CPU check with tiny random encoders or the real ones)
1. Packed GRU: appending pad tokens leaves `t` unchanged (atol 1e-5).
2. Audio mask: zero-padding a clip leaves `a` unchanged (Transformer + pooling).
3. Gate weights sum to 1 per dimension; output lies in [1, 5].
4. Aug: train=True with 2 workers → different draws per worker; same seed twice → identical batches; train=False → no change.
5. Param groups: 4 groups, the expected members, the layer scalars have no decay.
6. `compute_metrics` by hand: preds [1,2,3], targets [1,2,4] → RMSE 0.577, Pearson 0.982.
7. Scheduler: LR at step 0 ≈ 0, peaks at the end of warmup, ~0 at the last step.

## File ownership
- Pipeline: `prepare_data.py`, `train.py`, `data/` and `dataset/` (both gitignored), `.gitignore`, `requirements.txt`
- Codex: `test.py`, `tests/`, review of `train.py`
- Tech lead: `SPEC.md`, `RESULTS.md`, `README.md`
- Everyone appends: `CHANNEL.md` (shared message board; rules are at the top of the file)

## Out of scope
- Fine-tuning the encoders, hyperparameter search, GPU-only code, deployment/API, k-fold CV.

## Change log
- 10:31: `--device` (default cpu) added to train.py for optional GPU runs. GPU is used only to repeat experiments across seeds; the CPU path is the deliverable.
