"""Metrics shared by all models, so that their results are comparable."""
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve

TARGET_SENSITIVITY = 0.90  # WHO target for a TB triage test (with specificity of at least 0.70)


def choose_threshold(y, prob, target=TARGET_SENSITIVITY):
    """Highest threshold that reaches the target sensitivity. Use on the tune split only."""
    _, tpr, thresholds = roc_curve(y, prob, drop_intermediate=False)
    return float(thresholds[np.argmax(tpr >= target)])


def compute_metrics(y, prob, threshold, subgroups):
    y, prob = np.asarray(y).astype(int), np.asarray(prob)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    subgroups = np.asarray(subgroups)
    return {
        "threshold": float(threshold),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "accuracy": (tp + tn) / len(y),
        "roc_auc": float(roc_auc_score(y, prob)),
        "pr_auc": float(average_precision_score(y, prob)),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        # Share of each TB subgroup that was detected.
        "recall_by_subgroup": {
            g: float(pred[subgroups == g].mean()) for g in sorted(set(subgroups[y == 1]))
        },
        # Share of each non-TB subgroup wrongly flagged as TB.
        "false_positive_rate_by_subgroup": {
            g: float(pred[subgroups == g].mean()) for g in sorted(set(subgroups[y == 0]))
        },
    }
