"""Innovation: do the Grad-CAM heat maps point at the areas a radiologist boxed?

Measured on the TB-positive test images that have bounding boxes.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import load_split
from inference import grad_cam, load, scores


def box_masks(data_root, paths, size):
    """A boolean mask of the boxed TB areas for each path that has boxes."""
    coco = json.loads((Path(data_root) / "annotations/json/TBX11K_val.json").read_text())
    images = {im["id"]: im for im in coco["images"]}
    boxes = {}
    for a in coco["annotations"]:
        im = images[a["image_id"]]
        boxes.setdefault(Path(im["file_name"]).name, []).append((a["bbox"], im["width"], im["height"]))
    masks = {}
    for path in paths:
        found = boxes.get(Path(path).name)
        if not found:
            continue
        mask = np.zeros((size, size), bool)
        for (x, y, w, h), width, height in found:
            x0, x1 = int(x * size / width), int(np.ceil((x + w) * size / width))
            y0, y1 = int(y * size / height), int(np.ceil((y + h) * size / height))
            mask[max(y0, 0):y1, max(x0, 0):x1] = True
        masks[path] = mask
    return masks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default="data/TBX11K")
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, default=Path("results/gradcam"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    images, labels, groups, paths = load_split(args.data_root, args.splits / "test.csv")
    masks = box_masks(args.data_root, [q for q, l in zip(paths, labels) if l == 1], images.shape[-1])
    index = [i for i, q in enumerate(paths) if q in masks]
    print(f"{len(index)} TB test images with boxes", flush=True)

    results, maps = {}, {}
    for name, file in (("Custom CNN", "cnn.pt"), ("ResNet-18 fine-tuned", "resnet18.pt")):
        model, ck = load(args.models / file)
        detected = scores(model, ck, images[index]) >= ck["threshold"]
        rows = []
        for n, i in enumerate(index):
            cam = grad_cam(model, ck, images[i])
            mask = masks[paths[i]]
            peak = np.unravel_index(cam.argmax(), cam.shape)
            rows.append({"path": paths[i], "detected": int(detected[n]), "box_area": float(mask.mean()),
                         "peak_in_box": int(cam.max() > 0 and mask[peak]),
                         "heat_in_box": float(cam[mask].sum() / cam.sum()) if cam.sum() > 0 else 0.0})
            maps.setdefault(name, {})[i] = cam

        def summary(selected):
            return {"images": len(selected),
                    "peak_in_box": float(np.mean([r["peak_in_box"] for r in selected])),
                    "heat_in_box": float(np.mean([r["heat_in_box"] for r in selected])),
                    # What a heat map placed at random would score on average.
                    "chance": float(np.mean([r["box_area"] for r in selected]))}

        results[name] = {"all": summary(rows), "detected": summary([r for r in rows if r["detected"]])}
        missed = [r for r in rows if not r["detected"]]
        if missed:
            results[name]["missed"] = summary(missed)
        with open(args.out / f"{file[:-3]}_per_image.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(name, json.dumps(results[name]), flush=True)

    (args.out / "localisation.json").write_text(json.dumps(results, indent=2))

    # Examples are picked at random with a fixed seed, not chosen by how good they look.
    chosen = np.random.default_rng(42).choice(index, 4, replace=False)
    fig, axes = plt.subplots(3, 4, figsize=(10, 7.8))
    for col, i in enumerate(chosen):
        for row, name in enumerate(["Radiologist's boxes", "Custom CNN", "ResNet-18 fine-tuned"]):
            ax = axes[row, col]
            ax.imshow(images[i, 0], cmap="gray")
            if row:
                ax.imshow(maps[name][i], cmap="jet", alpha=0.35)
            ax.contour(masks[paths[i]], [0.5], colors="lime", linewidths=1.2)
            ax.set_xticks([]), ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out / "examples.png", dpi=170)


if __name__ == "__main__":
    main()
