"""Train the custom CNN. Uses the train and tune splits only; never reads the test split."""
import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from data import IMAGE_SIZE, augment, load_split
from metrics import choose_threshold, compute_metrics
from models import CustomCNN

SEED = 42


def to_input(batch, device, mean, std, train=False):
    x = batch.to(device).float() / 255
    if train:
        x = augment(x)
    return (x - mean) / std


@torch.no_grad()
def predict(model, images, device, mean, std, batch_size=128):
    """Return the logits for a set of images."""
    model.eval()
    return torch.cat([model(to_input(b, device, mean, std)).cpu() for b in images.split(batch_size)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="the TBX11K folder")
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--out", type=Path, default=Path("results/cnn"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/cnn.pt"))
    parser.add_argument("--epochs", type=int, default=60, help="maximum number of epochs")
    parser.add_argument("--patience", type=int, default=10, help="early stopping patience")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    print("Loading images ...", flush=True)
    x_train, y_train, _, _ = load_split(args.data_root, args.splits / "train.csv")
    x_tune, y_tune, groups_tune, _ = load_split(args.data_root, args.splits / "tune.csv")
    pixels = x_train.float() / 255
    mean, std = pixels.mean().item(), pixels.std().item()
    del pixels

    model = CustomCNN().to(device)
    # Weight TB-positive images by the class ratio (about 10) to counter the imbalance.
    pos_weight = ((y_train == 0).sum() / (y_train == 1).sum()).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)
    print(f"device={device} parameters={sum(p.numel() for p in model.parameters()):,} "
          f"pos_weight={pos_weight.item():.2f}", flush=True)

    history, best_score, best_state, best_epoch = [], -1.0, None, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for index in torch.randperm(len(y_train)).split(args.batch_size):
            if len(index) < 2:  # batch normalisation needs at least two images
                continue
            logits = model(to_input(x_train[index], device, mean, std, train=True))
            loss = loss_fn(logits, y_train[index].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)

        logits = predict(model, x_tune, device, mean, std)
        score = average_precision_score(y_tune, logits.sigmoid())
        tune_loss = loss_fn(logits.to(device), y_tune.to(device)).item()
        history.append({"epoch": epoch, "train_loss": total / len(y_train), "tune_loss": tune_loss,
                        "tune_pr_auc": score, "lr": optimizer.param_groups[0]["lr"]})
        scheduler.step(score)
        print("epoch {epoch:3d}  train_loss {train_loss:.4f}  tune_loss {tune_loss:.4f}  "
              "tune_pr_auc {tune_pr_auc:.4f}".format(**history[-1]), flush=True)

        if score > best_score:
            best_score, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= args.patience:
            print(f"Early stopping: no improvement for {args.patience} epochs.")
            break

    model.load_state_dict(best_state)
    prob = predict(model, x_tune, device, mean, std).sigmoid().numpy()
    threshold = choose_threshold(y_tune.numpy(), prob)
    torch.save({"model": "custom_cnn", "state_dict": best_state, "mean": mean, "std": std,
                "image_size": IMAGE_SIZE, "threshold": threshold}, args.checkpoint)

    with open(args.out / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    report = {
        "best_epoch": best_epoch,
        "minutes": round((time.time() - start) / 60, 1),
        "settings": {"seed": SEED, "batch_size": args.batch_size, "lr": args.lr,
                     "max_epochs": args.epochs, "patience": args.patience},
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__,
                     "gpu": torch.cuda.get_device_name() if device == "cuda" else None},
        "tune": compute_metrics(y_tune.numpy(), prob, threshold, groups_tune),
    }
    (args.out / "tune_metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["tune"], indent=2))
    print(f"Saved best model (epoch {best_epoch}) to {args.checkpoint}")


if __name__ == "__main__":
    main()
