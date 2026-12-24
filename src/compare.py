"""Models 3-5 (SVM, Naive Bayes, K-Means), and one final test evaluation of every model.

All settings and thresholds are chosen on the tune split. The test split is scored once, at the end.
"""
import argparse
import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (ConfusionMatrixDisplay, adjusted_rand_score, average_precision_score,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import load_split
from inference import DEVICE, build_resnet18, load, scores, to_input
from metrics import choose_threshold, compute_metrics

SEED = 42


def recalibrate_batchnorm(model, ckpt, images):
    """Recompute batch-norm running statistics from unaugmented training images."""
    model = copy.deepcopy(model)
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None  # plain average over all batches
    model.train()
    with torch.no_grad():
        order = torch.randperm(len(images), generator=torch.Generator().manual_seed(SEED))
        for index in order.split(64):
            model(to_input(images[index].to(DEVICE), ckpt["model"], ckpt.get("mean"), ckpt.get("std")))
    return model.eval()


@torch.no_grad()
def features(model, images):
    """512 values per image from the layer before ResNet-18's classifier."""
    body = torch.nn.Sequential(*list(model.children())[:-1]).eval()
    return torch.cat([body(to_input(b.to(DEVICE), "resnet18")).flatten(1).cpu() for b in images.split(64)]).numpy()


def bootstrap(y, prob, threshold, n=2000):
    """95% intervals from resampling the test images."""
    rng = np.random.default_rng(SEED)
    pred = prob >= threshold
    values = {"sensitivity": [], "specificity": [], "roc_auc": [], "pr_auc": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        values["sensitivity"].append(pred[i][y[i] == 1].mean())
        values["specificity"].append((~pred[i][y[i] == 0]).mean())
        values["roc_auc"].append(roc_auc_score(y[i], prob[i]))
        values["pr_auc"].append(average_precision_score(y[i], prob[i]))
    return {k: [float(q) for q in np.percentile(v, [2.5, 97.5])] for k, v in values.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default="data/TBX11K")
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args()
    out = args.results / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)

    print("Loading images ...", flush=True)
    data = {s: load_split(args.data_root, args.splits / f"{s}.csv") for s in ("train", "tune", "test")}
    y = {s: d[1].numpy().astype(int) for s, d in data.items()}
    groups = {s: np.array(d[2]) for s, d in data.items()}
    results, test_scores = {}, {}

    def record(name, tune_score, test_score, extra=None):
        threshold = choose_threshold(y["tune"], tune_score)
        results[name] = {
            "tune": compute_metrics(y["tune"], tune_score, threshold, groups["tune"]),
            "test": compute_metrics(y["test"], test_score, threshold, groups["test"]),
            "test_ci95": bootstrap(y["test"], test_score, threshold),
            **(extra or {}),
        }
        test_scores[name] = test_score
        t = results[name]["test"]
        print(f"{name:28s} sens {t['sensitivity']:.3f} spec {t['specificity']:.3f} "
              f"roc {t['roc_auc']:.3f} pr {t['pr_auc']:.3f}", flush=True)

    print("Custom CNN ...", flush=True)
    cnn, ck = load(args.models / "cnn.pt")
    record("Custom CNN", scores(cnn, ck, data["tune"][0]), scores(cnn, ck, data["test"][0]))
    fixed = recalibrate_batchnorm(cnn, ck, data["train"][0])
    record("Custom CNN, BN recalibrated", scores(fixed, ck, data["tune"][0]), scores(fixed, ck, data["test"][0]))

    print("ResNet-18 ...", flush=True)
    res, rk = load(args.models / "resnet18.pt")
    record("ResNet-18 fine-tuned", scores(res, rk, data["tune"][0]), scores(res, rk, data["test"][0]))

    for tag, extractor in (("ImageNet", build_resnet18(pretrained=True).to(DEVICE)), ("fine-tuned", res)):
        print(f"Features ({tag}) ...", flush=True)
        f = {s: features(extractor, d[0]) for s, d in data.items()}
        scaler = StandardScaler().fit(f["train"])
        z = {s: scaler.transform(v) for s, v in f.items()}

        candidates = []
        for c in (0.1, 1.0, 10.0):
            svm = SVC(C=c, kernel="rbf", class_weight="balanced", random_state=SEED).fit(z["train"], y["train"])
            candidates.append((average_precision_score(y["tune"], svm.decision_function(z["tune"])), c, svm))
        _, c, svm = max(candidates, key=lambda t: t[0])
        record(f"SVM, {tag} features", svm.decision_function(z["tune"]), svm.decision_function(z["test"]),
               {"C": c})

        candidates = []
        for n in (16, 32, 64, 128):
            nb = make_pipeline(PCA(n, random_state=SEED), GaussianNB()).fit(z["train"], y["train"])
            candidates.append((average_precision_score(y["tune"], nb.predict_proba(z["tune"])[:, 1]), n, nb))
        _, n, nb = max(candidates, key=lambda t: t[0])
        # Log-odds keep the ranking and avoid probabilities that round to exactly 0 or 1.
        logodds = {s: np.diff(nb[-1].predict_joint_log_proba(nb[:-1].transform(z[s])), axis=1)[:, 0]
                   for s in ("tune", "test")}
        record(f"Naive Bayes, {tag} features", logodds["tune"], logodds["test"], {"pca_components": n})

        clusters = {}
        for k in (2, 4):
            km = KMeans(k, n_init=10, random_state=SEED).fit(z["train"])
            assigned = km.predict(z["test"])
            clusters[str(k)] = {
                "adjusted_rand_vs_label": float(adjusted_rand_score(y["test"], assigned)),
                "composition": [{g: int(((assigned == j) & (groups["test"] == g)).sum())
                                 for g in sorted(set(groups["test"]))} for j in range(k)],
            }
            if k == 2:  # labels are used only to decide which cluster to call TB
                tb = int(np.argmax([y["train"][km.labels_ == j].mean() for j in range(k)]))
                pred = (assigned == tb).astype(int)
                clusters["as_classifier"] = {
                    "sensitivity": float(pred[y["test"] == 1].mean()),
                    "specificity": float(1 - pred[y["test"] == 0].mean()),
                }
        results[f"K-Means, {tag} features"] = clusters

    (out / "results.json").write_text(json.dumps(results, indent=2))
    np.savez(out / "test_scores.npz", label=y["test"], **test_scores)

    shown = ["Custom CNN", "ResNet-18 fine-tuned", "SVM, ImageNet features", "Naive Bayes, ImageNet features"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    for name in shown:
        fpr, tpr, _ = roc_curve(y["test"], test_scores[name])
        precision, recall, _ = precision_recall_curve(y["test"], test_scores[name])
        a.plot(fpr, tpr, label=name)
        b.plot(recall, precision, label=name)
    a.set(xlabel="false positive rate", ylabel="sensitivity", title="ROC")
    b.set(xlabel="sensitivity (recall)", ylabel="precision", title="Precision-recall")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "test_curves.png", dpi=200)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    for ax, name in zip(axes, ["Custom CNN", "ResNet-18 fine-tuned"]):
        m = results[name]["test"]
        ConfusionMatrixDisplay(np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]]),
                               display_labels=["non-TB", "TB"]).plot(ax=ax, colorbar=False)
        ax.set_title(name, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "test_confusion.png", dpi=200)
    print("Saved", out)


if __name__ == "__main__":
    main()
