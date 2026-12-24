"""Load the split files into memory and augment training batches."""
import csv
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGE_SIZE = 224


def load_split(data_root, csv_path, size=IMAGE_SIZE):
    """Return (images [N,1,size,size] uint8, labels [N] float, subgroups list, paths list).

    All images are read once and kept in RAM (about 50 KB each), so epochs do not wait on disk.
    """
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))

    def read(row):
        with Image.open(Path(data_root) / row["path"]) as img:
            return np.asarray(img.convert("L").resize((size, size), Image.BILINEAR))

    with ThreadPoolExecutor(8) as pool:
        images = torch.from_numpy(np.stack(list(pool.map(read, rows)))).unsqueeze(1)
    labels = torch.tensor([float(r["label"]) for r in rows])
    return images, labels, [r["subgroup"] for r in rows], [r["path"] for r in rows]


def augment(x, degrees=7.0, shift=0.05, scale=0.05, jitter=0.1):
    """Mild random rotation, shift, zoom, brightness and contrast on a batch in [0, 1].

    No flips: a mirrored chest X-ray puts the heart on the wrong side.
    """
    n, device = x.size(0), x.device

    def uniform(limit):
        return (torch.rand(n, device=device) * 2 - 1) * limit

    angle = uniform(degrees * math.pi / 180)
    zoom = 1 + uniform(scale)
    cos, sin = torch.cos(angle) * zoom, torch.sin(angle) * zoom
    # Grid coordinates run from -1 to 1, so a shift of 5% of the width is 0.1.
    theta = torch.stack([cos, -sin, uniform(2 * shift), sin, cos, uniform(2 * shift)], dim=1).view(n, 2, 3)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)

    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * (1 + uniform(jitter)).view(n, 1, 1, 1) + mean + uniform(jitter).view(n, 1, 1, 1)
    return x.clamp(0, 1)
