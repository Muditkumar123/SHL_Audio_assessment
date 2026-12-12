# APPROACH: decisions to defend

Each decision gives the choice, the reason, the alternative we rejected, and the evidence. Numbers come from RESULTS.md and CHANNEL.md.

## Data
| Decision | Why | Rejected alternative | Evidence |
|---|---|---|---|
| Convert every file once with ffmpeg to 16 kHz mono PCM (`prepare_data.py`) | 25 ".wav" files are MP4/AAC that soundfile can't open; rates range 8–48 kHz; 9 files are stereo | Decoding and resampling inside `__getitem__`: slow (an ffmpeg call per sample per epoch) and adds a torchaudio dependency | Header check: 25 files start with `ftypisom`; after conversion, 100/100 files are (16000, 1) |
| The Dataset still reads the wav from disk on each request | The brief says the loader reads each wav "when the sample is requested"; conversion is a one-time format fix, not caching | Preloading all audio into RAM | `GrammarDataset.__getitem__` calls `sf.read(..., frames=max_audio_sec*SR)` |
| Transcripts from `whisper-base.en`, generated once | There were no transcripts, but the model needs text; base.en is a good CPU tradeoff (about 3 clips per minute) | whisper-small (too slow on CPU in 90 min); no text stream (breaks the brief) | `data/transcripts.csv`: 100 rows, none empty or under 5 words |
| State the Whisper bias in the README | Whisper tends to "correct" grammar, so the text side sees cleaner speech than was spoken | Ignoring it | Clip audio_80 keeps "My stay at a resort it was…", so it's partial, not total |
| Stratified 80/20 split by `round(label)`, seed 42 | Labels skew toward 2–3; stratifying keeps the rare 4–5 labels in both sets | A random split (val could get no high scores) | 55 / 13 clips |
| Validation ids saved in the checkpoint | `test.py` must score exactly the clips train.py validated on | Re-deriving the split in test.py (silently wrong if the seed or code changes) | `test.py` reproduces train.py's metrics exactly: 0.2875 / 0.7860 |

## Model
| Decision | Why | Rejected alternative |
|---|---|---|
| `facebook/wav2vec2-base`, `bert-base-uncased`, frozen, `.eval()` always (`train()` is overridden) | 68 labels, CPU only; freezing gives 204M frozen vs 3.0M trainable parameters; eval mode stops dropout inside the frozen encoders adding noise | Fine-tuning: it would overfit 55 clips and be too slow on CPU |
| All 13 hidden states (embeddings plus 12 layers), mixed with `softmax(w)`, w initialised to 0 | The brief says "all hidden layers"; starting at 0 means a uniform average; softmax keeps the mix weights positive and summing to 1 | Last layer only (grammar and phonetic information sit in middle layers) |
| **No attention_mask passed to wav2vec2-base** | The base model was trained without one (`feat_extract_norm="group"`); the HF docs say to zero-pad and not pass a mask | Passing a mask, which this checkpoint doesn't support properly |
| Frame mask from `_get_feat_extract_output_lengths(wav_len)` | Converts sample lengths into frame counts from the conv stack's strides | Estimating the frame count as `len/320` (off by one at the edges) |
| Evaluation at batch size 1 | GroupNorm in the first conv layer normalises over time, padding included, so a padded clip's score shifts by about 0.07 depending on its batch-mates | Accepting batch-dependent scores |
| Masked attention pooling: `Linear(d→1)`, masked_fill −inf, softmax over time | The brief asks for it; −inf gives padded frames exactly zero weight | Mean pooling |
| BiGRU with hidden size d/2 per direction, run on `pack_padded_sequence(enforce_sorted=False)` | The output stays d-wide; packing means the backward direction starts at the last real token, not at padding | An unpacked GRU: the backward pass would read the padding first |
| `pad_packed_sequence(total_length=L)` | Keeps the sequence length equal to the mask length, so the masks line up | Without it, shapes break when the longest item is shorter than L |
| Masked max uses masked_fill −inf | Padding positions (zeros from unpacking) would otherwise win the max | Plain `max` |
| Cross-attention via `MultiheadAttention(d, 4)`: Q = GRU token sequence, K/V = audio frames after the Transformer, audio key padding mask | Exactly what the brief describes: text tokens attend to audio frames | Using the audio as queries |
| Gate: `Linear(3d→3d)` → view(B,3,d) → softmax(dim=1) | Per source, per dimension, summing to 1 over the 3 sources (tested) | A single scalar gate per source |
| Head: `Linear(d→d/2) → GELU → Dropout(0.1) → Linear(→1)` → `1 + 4·sigmoid` | Bounded to [1, 5] by construction, with gradients everywhere | `clamp(1, 5)`: zero gradient outside the range, so the model can get stuck |

## Training
| Decision | Why | Evidence |
|---|---|---|
| Loss 0.5·L1 + 0.5·MSE | MSE trains toward the RMSE metric; L1 is robust to noisy half-step labels; equal weights because there was no time to tune them (tuning on 13 val clips would overfit them anyway) | 3 loss terms printed each epoch |
| No decay for `ndim ≤ 1` parameters | This catches every bias, LayerNorm weight and layer-mix scalar with one rule; an assert checks the scalars land in head/no_decay | Test: 4 groups, every trainable parameter in exactly one group, encoders excluded |
| Learning rates of 1e-4 for the sequence layers and 1e-3 for the head | The sequence layers start from scratch with 3 epochs × 14 steps = 42 steps, so 1e-5 would barely move them; the head and gate are small and must adapt fast | The brief invites "choose and justify" |
| Warmup over 10% of steps (4 steps), then cosine to 0, stepped every batch | Avoids large early updates while the attention layers are random | Test: LR 0 at step 0, 1.0 at the end of warmup, 0 at the last step |
| Gradient clipping at 1.0; print the **pre-clip** norm | `clip_grad_norm_` returns the total norm before clipping, which is the honest number | Mean norm 3–6, so clipping is active (expected with fresh layers at 1e-3) |
| Augmentation with torch's random generator, plus `worker_init_fn` seeding numpy/random, plus a seeded DataLoader `generator` | torch already gives each worker its own seed (base_seed + worker_id); numpy wouldn't, which is the classic bug where workers repeat each other's draws; the generator makes the base seed reproducible | Test: 4 distinct draws with 2 workers; the same seed gives identical batches |
| Gain augmentation is kept even though normalisation cancels it | The brief requires gain, then noise, then pre-processing. Per-clip zero-mean/unit-variance normalisation removes any constant gain, and the SNR noise scales with the signal, so the gain is close to a no-op. We state this rather than silently changing the pre-processing | Known interaction, documented; not tested |
| Last-epoch checkpoint, no "best on val" selection | Choosing an epoch by its val score would let the 13-clip val set leak into the reported number | `saved ... last epoch` |
| Checkpoint holds the trainable weights only (12 MB) | The frozen weights reload from the hub; `strict=False` and an assert make sure only encoder keys are missing | test.py asserts no missing non-encoder keys and no unexpected keys |
| `--max_audio_sec 15` | About 4.5 min per CPU epoch; 30 s roughly doubles that | The 15 s vs 30 s experiment below |

## Evaluation
| Decision | Why |
|---|---|
| Report the train-mean predictor as the floor | Any claim must beat "always predict the average"; ours does by only 0.013 on seed 42 |
| Pearson and RMSE on all val predictions concatenated | The brief requires it; per-batch averages would be wrong, and Pearson on a batch of 1 is undefined |
| Pearson returns NaN with a warning on constant predictions | `np.corrcoef` would divide by zero; better to say so than print garbage |
| Decision rule written before seeing 30 s results, and kept even when 30 s looked better | Choosing the rule after the data is p-hacking on 13 clips |
| GPU only to repeat experiments across 3 seeds; CPU is the deliverable | The brief makes CPU compatibility mandatory and allows a GPU only for additional testing; the GPU baseline matched the CPU one within 0.002 RMSE |

## The one-paragraph defence
The pipeline is correct, and we can show it: 9 tests cover masks, packing, gates, the optimizer groups, augmentation randomness, metrics and the schedule, and `test.py` reproduces `train.py`'s numbers exactly. The model doesn't reliably beat predicting the mean, because with 55 training clips the split you draw moves RMSE by about 0.2, more than any setting we changed. We measured that spread with 3 seeds instead of overclaiming a single 13-clip number.
