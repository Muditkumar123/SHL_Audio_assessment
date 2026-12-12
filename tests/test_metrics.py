import os

os.environ.setdefault("USE_TF", "0")

import math

import pytest
import torch

from train import compute_metrics, warmup_cosine


def test_compute_metrics_matches_hand_calculation():
    metrics = compute_metrics([1, 2, 3], [1, 2, 4])

    assert metrics["rmse"] == pytest.approx(math.sqrt(1 / 3))
    assert metrics["pearson"] == pytest.approx(math.sqrt(27 / 28))


def test_warmup_cosine_learning_rate():
    total_steps, warmup_steps = 100, 10
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=1.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(total_steps))

    rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(total_steps):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])

    assert rates[0] == pytest.approx(0.0)
    assert rates[warmup_steps // 2] == pytest.approx(0.5)
    assert rates[warmup_steps] == pytest.approx(1.0)
    assert rates[(warmup_steps + total_steps) // 2] == pytest.approx(0.5)
    assert rates[-1] == pytest.approx(0.0)
