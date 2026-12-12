import os

os.environ.setdefault("USE_TF", "0")

import pytest
import torch

from train import TEXT_MODEL, AutoTokenizer, GrammarScorer, build_param_groups

TEXT = "she go to school yesterday and buyed two apple"


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GrammarScorer(d=256).eval()


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(TEXT_MODEL)


def _capture(module):
    out = []
    handle = module.register_forward_hook(lambda m, i, o: out.append(o.detach()))
    return out, handle


def _wav(n=16000):
    return torch.randn(1, n), torch.tensor([n])


def test_gru_padding_leaves_text_vector_unchanged(model, tok):
    wav, wl = _wav()
    enc = tok([TEXT], return_tensors="pt")
    pad = 7
    ids = torch.cat([enc["input_ids"], torch.zeros(1, pad, dtype=torch.long)], 1)
    mask = torch.cat([enc["attention_mask"], torch.zeros(1, pad, dtype=torch.long)], 1)
    out, h = _capture(model.t_vec)
    with torch.no_grad():
        model(wav, wl, enc["input_ids"], enc["attention_mask"])
        model(wav, wl, ids, mask)
    h.remove()
    assert torch.allclose(out[0], out[1], atol=1e-5)


def _pool(model, x, pad):
    h = model.a_tf(x, src_key_padding_mask=pad)  # same as GrammarScorer.forward
    s = model.a_score(h).squeeze(-1).masked_fill(pad, float("-inf"))
    return (torch.softmax(s, 1).unsqueeze(-1) * h).sum(1)


def test_audio_mask_leaves_pooled_vector_unchanged(model):
    T, extra = 20, 9
    x = torch.randn(1, T, 256)
    junk = torch.randn(1, extra, 256) * 10  # pad frames hold junk, must be ignored
    pad0 = torch.zeros(1, T, dtype=torch.bool)
    pad1 = torch.cat([pad0, torch.ones(1, extra, dtype=torch.bool)], 1)
    with torch.no_grad():
        a0 = _pool(model, x, pad0)
        a1 = _pool(model, torch.cat([x, junk], 1), pad1)
    assert torch.allclose(a0, a1, atol=1e-5)


def test_gate_sums_to_one_and_output_in_range(model, tok):
    enc = tok([TEXT, "hello there"], padding=True, return_tensors="pt")
    wav = torch.randn(2, 16000)
    out, h = _capture(model.gate)
    with torch.no_grad():
        y = model(wav, torch.tensor([16000, 16000]), enc["input_ids"], enc["attention_mask"])
    h.remove()
    w = torch.softmax(out[0].view(2, 3, 256), dim=1)
    assert torch.allclose(w.sum(1), torch.ones(2, 256), atol=1e-5)
    assert y.shape == (2,) and ((y >= 1) & (y <= 5)).all()


def test_param_groups(model):
    groups = build_param_groups(model, 1e-4, 1e-3)
    assert [g["name"] for g in groups].count("head/no_decay") == 1 and len(groups) == 4
    by = {g["name"]: g for g in groups}
    assert {"audio_layer_w", "text_layer_w"} <= set(by["head/no_decay"]["param_names"])
    assert by["head/no_decay"]["weight_decay"] == 0 and by["head/decay"]["weight_decay"] == 0.01
    assert by["seq/decay"]["lr"] == 1e-4 and by["head/decay"]["lr"] == 1e-3
    seen = [id(p) for g in groups for p in g["params"]]
    trainable = [id(p) for p in model.parameters() if p.requires_grad]
    assert len(seen) == len(set(seen)) and set(seen) == set(trainable)
    assert not any(n.startswith(("audio_enc.", "text_enc.")) for g in groups for n in g["param_names"])
