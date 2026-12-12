"""Spoken grammar scorer: frozen wav2vec2-base + bert-base-uncased, small trainable fusion head.

Run: python train.py            (defaults: 3 epochs, batch 4, first 15 s of audio)
Needs data/wav16k/ and data/transcripts.csv from prepare_data.py.
"""
import os

# the machine's old tensorflow 2.8 breaks on protobuf 7 when transformers imports it; we only need torch
os.environ.setdefault("USE_TF", "0")

import argparse
import csv
import math
import random
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoTokenizer, BertModel, Wav2Vec2Model

SR = 16000
AUDIO_MODEL = "facebook/wav2vec2-base"
TEXT_MODEL = "bert-base-uncased"
ENCODER_PREFIXES = ("audio_enc.", "text_enc.")
HEAD_PREFIXES = ("audio_layer_w", "text_layer_w", "gate.", "head.")


# ---------------------------------------------------------------- data
def load_rows(split, csv_dir="dataset/csvs", transcripts="data/transcripts.csv"):
    """Rows of {"id", "split", "text", "score"} in metadata file order (score is nan for test)."""
    with open(transcripts, newline="", encoding="utf-8") as f:
        text = {(r["split"], r["filename"]): r["text"] for r in csv.DictReader(f)}
    rows = []
    with open(Path(csv_dir) / f"{split}.csv", newline="") as f:
        for r in csv.DictReader(f):
            key = (split, r["filename"])
            assert key in text, f"no transcript for {key}: run prepare_data.py to completion"
            rows.append({"id": r["filename"], "split": split, "text": text[key],
                         "score": float(r["label"]) if "label" in r else float("nan")})
    return rows


def stratified_split(rows, val_frac=0.2, seed=42):
    """80/20 split stratified by the label rounded half-up; returns (train_rows, val_rows) in file order."""
    rng = np.random.RandomState(seed)
    by_class = {}
    for i, r in enumerate(rows):
        by_class.setdefault(math.floor(r["score"] + 0.5), []).append(i)
    val = set()
    for k in sorted(by_class):
        idx = rng.permutation(by_class[k])
        val.update(idx[:round(val_frac * len(idx))].tolist())
    return [r for i, r in enumerate(rows) if i not in val], [r for i, r in enumerate(rows) if i in val]


class GrammarDataset(torch.utils.data.Dataset):
    def __init__(self, rows, data_dir, max_audio_sec, train: bool):
        self.rows, self.data_dir, self.max_audio_sec, self.train = rows, Path(data_dir), max_audio_sec, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        path = self.data_dir / "wav16k" / r["split"] / f"{r['id']}.wav"
        wav, sr = sf.read(path, dtype="float32", frames=int(self.max_audio_sec * SR))
        assert sr == SR and wav.ndim == 1, (path, sr, wav.shape)
        wav = torch.from_numpy(wav)
        if self.train:  # torch RNG only: each DataLoader worker gets its own seed
            gain_db = torch.empty(1).uniform_(-6, 6)
            wav = wav * 10 ** (gain_db / 20)
            snr_db = torch.empty(1).uniform_(15, 30)
            noise_power = wav.pow(2).mean() / 10 ** (snr_db / 10)
            wav = wav + torch.randn_like(wav) * noise_power.sqrt()
        wav = (wav - wav.mean()) / torch.sqrt(wav.var(unbiased=False) + 1e-7)  # as Wav2Vec2FeatureExtractor
        return {"id": r["id"], "wav": wav, "text": r["text"], "score": r["score"]}


class Collate:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        lens = torch.tensor([len(b["wav"]) for b in batch])
        wav = torch.zeros(len(batch), int(lens.max()))  # zero-pad: wav2vec2-base was trained without a mask
        for i, b in enumerate(batch):
            wav[i, :len(b["wav"])] = b["wav"]
        tok = self.tokenizer([b["text"] for b in batch], padding=True, truncation=True,
                             max_length=512, return_tensors="pt")
        return {"wav": wav, "wav_len": lens, "input_ids": tok["input_ids"],
                "attention_mask": tok["attention_mask"],
                "score": torch.tensor([b["score"] for b in batch], dtype=torch.float32),
                "ids": [b["id"] for b in batch]}


def worker_init_fn(_):
    s = torch.initial_seed() % 2 ** 32
    random.seed(s)
    np.random.seed(s)


# ---------------------------------------------------------------- model
def layer_mix(hidden_states, weights):
    w = torch.softmax(weights, 0)
    return (torch.stack(hidden_states, 0) * w[:, None, None, None]).sum(0)


class GrammarScorer(nn.Module):
    def __init__(self, d=256, audio_model=AUDIO_MODEL, text_model=TEXT_MODEL):
        super().__init__()
        self.audio_enc = Wav2Vec2Model.from_pretrained(audio_model)
        self.text_enc = BertModel.from_pretrained(text_model)
        for enc in (self.audio_enc, self.text_enc):
            enc.requires_grad_(False)
            enc.eval()
        ha, ht = self.audio_enc.config.hidden_size, self.text_enc.config.hidden_size
        self.audio_layer_w = nn.Parameter(torch.zeros(self.audio_enc.config.num_hidden_layers + 1))
        self.text_layer_w = nn.Parameter(torch.zeros(self.text_enc.config.num_hidden_layers + 1))
        # audio
        self.a_proj = nn.Linear(ha, d)
        self.a_tf = nn.TransformerEncoderLayer(d, nhead=4, batch_first=True)
        self.a_score = nn.Linear(d, 1)
        # text
        self.t_proj = nn.Linear(ht, d)
        self.gru = nn.GRU(d, d // 2, bidirectional=True, batch_first=True)
        self.t_vec = nn.Linear(2 * d, d)
        # cross
        self.cross = nn.MultiheadAttention(d, 4, batch_first=True)
        self.cross_norm = nn.LayerNorm(d)
        # fusion + head
        self.gate = nn.Linear(3 * d, 3 * d)
        self.head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Dropout(0.1), nn.Linear(d // 2, 1))

    def train(self, mode=True):
        super().train(mode)
        self.audio_enc.eval()  # frozen encoders never use dropout
        self.text_enc.eval()
        return self

    def forward(self, wav, wav_len, input_ids, attention_mask):
        with torch.no_grad():
            ah = self.audio_enc(wav, output_hidden_states=True).hidden_states  # no attention_mask, by design
            th = self.text_enc(input_ids=input_ids, attention_mask=attention_mask,
                               output_hidden_states=True).hidden_states
            frames = self.audio_enc._get_feat_extract_output_lengths(wav_len)
        # audio branch
        x = self.a_proj(layer_mix(ah, self.audio_layer_w))
        a_pad = torch.arange(x.size(1), device=x.device)[None] >= frames[:, None]  # True = pad
        x = self.a_tf(x, src_key_padding_mask=a_pad)
        s = self.a_score(x).squeeze(-1).masked_fill(a_pad, float("-inf"))
        a = (torch.softmax(s, 1).unsqueeze(-1) * x).sum(1)
        # text branch
        L = input_ids.size(1)
        t_len = attention_mask.sum(1)
        t_mask = attention_mask.bool().unsqueeze(-1)
        y = self.t_proj(layer_mix(th, self.text_layer_w))
        y = pack_padded_sequence(y, t_len.cpu(), batch_first=True, enforce_sorted=False)
        y, _ = pad_packed_sequence(self.gru(y)[0], batch_first=True, total_length=L)
        mean = (y * t_mask).sum(1) / t_len[:, None]
        mx = y.masked_fill(~t_mask, float("-inf")).max(1).values
        t = self.t_vec(torch.cat([mean, mx], -1))
        # cross attention: text tokens attend to audio frames
        att, _ = self.cross(y, x, x, key_padding_mask=a_pad, need_weights=False)
        h = self.cross_norm(y + att)
        c = (h * t_mask).sum(1) / t_len[:, None]
        # gated fusion: per-dimension softmax over the 3 sources
        B, d = a.shape
        w = torch.softmax(self.gate(torch.cat([a, t, c], -1)).view(B, 3, d), dim=1)
        f = (w * torch.stack([a, t, c], 1)).sum(1)
        return 1 + 4 * torch.sigmoid(self.head(f).squeeze(-1))  # keeps predictions in [1, 5]


# ---------------------------------------------------------------- training utils
def build_param_groups(model, lr_seq, lr_head, wd=0.01):
    groups = {(part, decay): [] for part in ("seq", "head") for decay in (True, False)}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        part = "head" if n.startswith(HEAD_PREFIXES) else "seq"
        groups[(part, p.ndim > 1)].append((n, p))
    no_decay_names = {n for n, _ in groups[("head", False)]}
    assert {"audio_layer_w", "text_layer_w"} <= no_decay_names, "layer scalars must not get weight decay"
    return [{"name": f"{part}/{'decay' if decay else 'no_decay'}",
             "params": [p for _, p in ps], "param_names": [n for n, _ in ps],
             "lr": lr_seq if part == "seq" else lr_head, "weight_decay": wd if decay else 0.0}
            for (part, decay), ps in groups.items()]


def compute_metrics(preds, targets):
    preds, targets = np.asarray(preds, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    rmse = float(np.sqrt(np.mean((preds - targets) ** 2)))
    if preds.std() == 0 or targets.std() == 0:
        warnings.warn("constant predictions or targets: Pearson is undefined")
        return {"pearson": float("nan"), "rmse": rmse}
    return {"pearson": float(np.corrcoef(preds, targets)[0, 1]), "rmse": rmse}


def warmup_cosine(total_steps, warmup_frac=0.1):
    warm = max(1, int(warmup_frac * total_steps))

    def f(step):
        if step < warm:
            return step / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total_steps - warm))))
    return f


def to_device(batch, device):
    """Batch-level move only: loading and augmentation stay on the CPU workers."""
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def predict(model, loader):
    """Returns (ids, preds, targets) over the whole loader."""
    model.eval()
    device = next(model.parameters()).device
    ids, preds, targets = [], [], []
    for b in loader:
        b = to_device(b, device)
        preds.append(model(b["wav"], b["wav_len"], b["input_ids"], b["attention_mask"]).cpu())
        targets.append(b["score"].cpu())
        ids += b["ids"]
    return ids, torch.cat(preds).numpy(), torch.cat(targets).numpy()


def make_loader(rows, args, tokenizer, train):
    # eval at batch 1: wav2vec2-base's GroupNorm sees zero-padding, so batched scores would depend on batch-mates
    return torch.utils.data.DataLoader(
        GrammarDataset(rows, args.data_dir, args.max_audio_sec, train=train),
        batch_size=args.batch_size if train else 1, shuffle=train, num_workers=args.num_workers,
        collate_fn=Collate(tokenizer), worker_init_fn=worker_init_fn,
        generator=torch.Generator().manual_seed(args.seed))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--csv_dir", default="dataset/csvs")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--lr_seq", type=float, default=1e-4)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--w_l1", type=float, default=0.5)
    p.add_argument("--w_mse", type=float, default=0.5)
    p.add_argument("--max_audio_sec", type=float, default=15.0)  # first 15 s only, so CPU epochs take minutes
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ckpt", default="ckpt.pt")
    p.add_argument("--device", default="cpu")  # CPU is the official path; cuda only for extra noise runs
    return p.parse_args()


def main():
    args = parse_args()
    seed_all(args.seed)
    rows = load_rows("train", args.csv_dir, Path(args.data_dir) / "transcripts.csv")
    train_rows, val_rows = stratified_split(rows, seed=args.seed)
    print(f"train {len(train_rows)} / val {len(val_rows)} clips")

    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)
    train_dl = make_loader(train_rows, args, tokenizer, train=True)
    val_dl = make_loader(val_rows, args, tokenizer, train=False)

    model = GrammarScorer(d=args.d).to(args.device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"params: frozen {n_frozen:,}  trainable {sum(p.numel() for p in trainable):,}")
    groups = build_param_groups(model, args.lr_seq, args.lr_head, args.wd)
    for g in groups:
        print(f"  group {g['name']:<15} lr={g['lr']:.0e} wd={g['weight_decay']}  "
              f"({len(g['params'])} tensors, {sum(p.numel() for p in g['params']):,} params)")
    opt = torch.optim.AdamW(groups)
    total_steps = args.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(total_steps))

    train_mean = float(np.mean([r["score"] for r in train_rows]))
    val_y = np.array([r["score"] for r in val_rows])
    print(f"baseline (predict train mean {train_mean:.3f}): val RMSE {np.sqrt(np.mean((val_y - train_mean) ** 2)):.4f}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        sums = {"l1": 0.0, "mse": 0.0, "total": 0.0, "gnorm": 0.0}
        for step, b in enumerate(train_dl, 1):
            b = to_device(b, args.device)
            pred = model(b["wav"], b["wav_len"], b["input_ids"], b["attention_mask"])
            l1, mse = F.l1_loss(pred, b["score"]), F.mse_loss(pred, b["score"])
            loss = args.w_l1 * l1 + args.w_mse * mse
            opt.zero_grad()
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)  # pre-clip norm
            opt.step()
            sched.step()
            for k, v in (("l1", l1), ("mse", mse), ("total", loss), ("gnorm", gnorm)):
                sums[k] += float(v)
            print(f"  epoch {epoch} step {step}/{len(train_dl)} loss {float(loss):.4f}", flush=True)
        n = len(train_dl)
        _, preds, targets = predict(model, val_dl)
        m = compute_metrics(preds, targets)
        print(f"epoch {epoch}: L1 {sums['l1'] / n:.4f}  MSE {sums['mse'] / n:.4f}  total {sums['total'] / n:.4f}  "
              f"grad_norm {sums['gnorm'] / n:.4f}  val_pearson {m['pearson']:.4f}  val_rmse {m['rmse']:.4f}",
              flush=True)

    state = {k: v for k, v in model.state_dict().items() if not k.startswith(ENCODER_PREFIXES)}
    torch.save({"model": state, "args": vars(args), "val_ids": [r["id"] for r in val_rows]}, args.ckpt)
    print(f"saved {args.ckpt} ({len(state)} trainable tensors, last epoch)")


if __name__ == "__main__":
    main()
