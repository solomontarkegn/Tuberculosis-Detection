"""Model 2: ResNet-18 pre-trained on ImageNet, fine-tuned on TBX11K. Uses train and tune only."""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from data import IMAGE_SIZE, augment, load_split
from inference import DEVICE, build_resnet18, scores, to_input
from metrics import choose_threshold, compute_metrics

SEED = 42


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default="data/TBX11K")
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--out", type=Path, default=Path("results/resnet18"))
    p.add_argument("--checkpoint", type=Path, default=Path("models/resnet18.pt"))
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    args = p.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    args.out.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    print("Loading images ...", flush=True)
    x_train, y_train, _, _ = load_split(args.data_root, args.splits / "train.csv")
    x_tune, y_tune, groups, _ = load_split(args.data_root, args.splits / "tune.csv")

    model = build_resnet18(pretrained=True).to(DEVICE)
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history, best, best_epoch = [], -1.0, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for index in torch.randperm(len(y_train)).split(args.batch_size):
            if len(index) < 2:
                continue
            x = to_input(augment(x_train[index].to(DEVICE).float() / 255) * 255, "resnet18")
            loss = loss_fn(model(x).reshape(-1), y_train[index].to(DEVICE))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
        scheduler.step()

        prob = scores(model, {"model": "resnet18"}, x_tune)
        score = average_precision_score(y_tune, prob)
        history.append({"epoch": epoch, "train_loss": total / len(y_train), "tune_pr_auc": score})
        print(f"epoch {epoch}  train_loss {total / len(y_train):.4f}  tune_pr_auc {score:.4f}  "
              f"minutes {(time.time() - start) / 60:.1f}", flush=True)
        with open(args.out / "history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)

        if score > best:
            best, best_epoch = score, epoch
            threshold = choose_threshold(y_tune.numpy(), prob)
            torch.save({"model": "resnet18", "state_dict": model.state_dict(),
                        "image_size": IMAGE_SIZE, "threshold": threshold}, args.checkpoint)
            report = {"best_epoch": epoch, "settings": {"seed": SEED, "batch_size": args.batch_size,
                      "lr": args.lr, "max_epochs": args.epochs, "patience": args.patience},
                      "versions": {"torch": torch.__version__, "device": DEVICE},
                      "tune": compute_metrics(y_tune.numpy(), prob, threshold, groups)}
        elif epoch - best_epoch >= args.patience:
            print("Early stopping.")
            break

    report["minutes"] = round((time.time() - start) / 60, 1)
    report["epochs_run"] = len(history)
    (args.out / "tune_metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
