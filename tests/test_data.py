import os

os.environ.setdefault("USE_TF", "0")

import argparse

import pytest
import torch

from train import TEXT_MODEL, AutoTokenizer, GrammarDataset, load_rows, make_loader


@pytest.fixture(scope="module")
def row():
    return load_rows("train")[0]


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(TEXT_MODEL)


def _args(seed=42, workers=2):
    return argparse.Namespace(data_dir="data", max_audio_sec=1.0, batch_size=1, num_workers=workers, seed=seed)


def test_eval_has_no_augmentation(row):
    ds = GrammarDataset([row], "data", 1.0, train=False)
    assert torch.equal(ds[0]["wav"], ds[0]["wav"])


def test_train_augmentation_changes_wav(row):
    ds = GrammarDataset([row], "data", 1.0, train=True)
    assert not torch.equal(ds[0]["wav"], ds[0]["wav"])


def _batches(rows, tok, seed):
    loader = make_loader(rows, _args(seed), tok, train=True)
    return [b["wav"] for b in loader]


def test_workers_draw_differently_and_seed_reproduces(row, tok):
    rows = [row] * 4  # same clip everywhere: any difference is augmentation
    a, b = _batches(rows, tok, 42), _batches(rows, tok, 42)
    assert all(torch.equal(x, y) for x, y in zip(a, b)), "same seed must reproduce batches"
    assert len({x.numpy().tobytes() for x in a}) == 4, "every draw (and so every worker) must differ"
