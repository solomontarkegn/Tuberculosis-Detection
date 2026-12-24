"""Build the train/tune/test split files for binary TB classification.

train, tune : stratified 85/15 division of the official TBX11K training list
test        : the official validation list (official test labels are not public)
"""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
TUNE_FRACTION = 0.15
FOLDER_LABEL = {"health": 0, "sick": 0, "tb": 1}
# Category ids in the official JSON annotations: 1 = active, 2 = obsolete (latent).
TB_SUBGROUP = {(1,): "active", (2,): "latent", (1, 2): "active_and_latent"}


def read_official(root, name):
    """Return one record per image of an official list (name is 'train' or 'val')."""
    paths = (root / "lists" / f"TBX11K_{name}.txt").read_text().split()
    ann = json.loads((root / "annotations" / "json" / f"TBX11K_{name}.json").read_text())
    file_of = {img["id"]: img["file_name"] for img in ann["images"]}
    categories = defaultdict(set)
    for box in ann["annotations"]:
        categories[file_of[box["image_id"]]].add(box["category_id"])

    records = []
    for path in paths:
        folder = path.split("/")[0]
        label = FOLDER_LABEL[folder]  # fails on any unexpected folder
        if label:
            subgroup = TB_SUBGROUP.get(tuple(sorted(categories[path])), "unannotated")
        else:
            subgroup = folder
        records.append({"path": f"imgs/{path}", "label": label, "subgroup": subgroup})
    return records


def split_train_tune(records):
    """Hold out TUNE_FRACTION of each class, spread proportionally over its subgroups."""
    rng = random.Random(SEED)
    for label in (0, 1):
        groups = defaultdict(list)
        for r in records:
            if r["label"] == label:
                groups[r["subgroup"]].append(r)
        total = round(sum(map(len, groups.values())) * TUNE_FRACTION)
        quota = {g: len(v) * TUNE_FRACTION for g, v in groups.items()}
        take = {g: int(q) for g, q in quota.items()}
        # Largest remainder, so the class total is exact.
        by_remainder = sorted(quota, key=lambda g: (take[g] - quota[g], g))
        for g in by_remainder[: total - sum(take.values())]:
            take[g] += 1
        for g in sorted(groups):
            rng.shuffle(groups[g])
            for i, r in enumerate(groups[g]):
                r["split"] = "tune" if i < take[g] else "train"


def find_duplicates(root, records):
    """Return groups of byte-identical images that appear in different splits."""
    seen = defaultdict(list)
    for r in records:
        seen[hashlib.md5((root / r["path"]).read_bytes()).hexdigest()].append(r)
    return [
        [(r["split"], r["path"]) for r in group]
        for group in seen.values()
        if len({r["split"] for r in group}) > 1
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="the TBX11K folder")
    parser.add_argument("--out", type=Path, default=Path("data/splits"))
    args = parser.parse_args()

    train = read_official(args.data_root, "train")
    test = read_official(args.data_root, "val")
    split_train_tune(train)
    for r in test:
        r["split"] = "test"
    records = train + test

    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "tune", "test"):
        rows = [r for r in records if r["split"] == split]
        with open(args.out / f"{split}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["path", "label", "subgroup"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        labels = Counter(r["label"] for r in rows)
        print(f"{split:5s} total={len(rows):5d} negative={labels[0]:5d} positive={labels[1]:4d}",
              dict(sorted(Counter(r["subgroup"] for r in rows).items())))

    duplicates = find_duplicates(args.data_root, records)
    print(f"Identical images shared between splits: {len(duplicates)}")
    for group in duplicates:
        print("  ", group)


if __name__ == "__main__":
    main()
