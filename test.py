import os

os.environ.setdefault("USE_TF", "0")

import argparse
import csv
from pathlib import Path

import torch

from train import (
    ENCODER_PREFIXES,
    TEXT_MODEL,
    AutoTokenizer,
    GrammarScorer,
    compute_metrics,
    load_rows,
    make_loader,
    predict,
)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a spoken grammar scoring checkpoint.")
    parser.add_argument("--ckpt", default="ckpt.pt")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    cli = parser.parse_args()

    checkpoint = torch.load(cli.ckpt, map_location="cpu", weights_only=True)
    args = argparse.Namespace(**checkpoint["args"])
    metadata_split = "train" if cli.split == "val" else "test"
    rows = load_rows(metadata_split, args.csv_dir, Path(args.data_dir) / "transcripts.csv")
    if cli.split == "val":
        val_ids = set(checkpoint["val_ids"])
        rows = [row for row in rows if row["id"] in val_ids]
        missing_ids = val_ids.difference(row["id"] for row in rows)
        if missing_ids:
            raise ValueError(f"Validation IDs missing from train.csv: {sorted(missing_ids)}")

    model = GrammarScorer(d=args.d)
    missing, unexpected = model.load_state_dict(checkpoint["model"], strict=False)
    missing_trainable = [key for key in missing if not key.startswith(ENCODER_PREFIXES)]
    assert not missing_trainable, f"Missing non-encoder checkpoint keys: {missing_trainable}"
    assert not unexpected, f"Unexpected checkpoint keys: {unexpected}"

    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)
    loader = make_loader(rows, args, tokenizer, train=False)
    ids, preds, targets = predict(model, loader)

    if cli.split == "val":
        metrics = compute_metrics(preds, targets)
        print(f"val_pearson {metrics['pearson']:.4f}  val_rmse {metrics['rmse']:.4f}")

    with open("preds.csv", "w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("id", "true_score", "pred_score"))
        for clip_id, pred, target in zip(ids, preds, targets):
            writer.writerow((clip_id, target if cli.split == "val" else "", pred))


if __name__ == "__main__":
    main()
