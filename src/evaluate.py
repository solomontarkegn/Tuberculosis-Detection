"""Evaluate a saved model on the test split. Run only after all model choices are final."""
import argparse
import csv
import json
from pathlib import Path

import torch

from data import load_split
from metrics import compute_metrics
from models import CustomCNN
from train_cnn import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="the TBX11K folder")
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/cnn.pt"))
    parser.add_argument("--out", type=Path, default=Path("results/cnn"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = CustomCNN().to(device)
    model.load_state_dict(ckpt["state_dict"])

    images, labels, groups, paths = load_split(args.data_root, args.splits / "test.csv", ckpt["image_size"])
    prob = predict(model, images, device, ckpt["mean"], ckpt["std"]).sigmoid().numpy()
    # The threshold was fixed on the tune split; it is not re-chosen here.
    metrics = compute_metrics(labels.numpy(), prob, ckpt["threshold"], groups)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(args.out / "test_predictions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "subgroup", "probability"])
        writer.writerows(zip(paths, labels.int().tolist(), groups, prob.tolist()))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
