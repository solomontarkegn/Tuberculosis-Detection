"""Run every experiment after the custom CNN: ResNet-18, comparison with test results, Grad-CAM."""
import subprocess
import sys
from pathlib import Path

root = sys.argv[1] if len(sys.argv) > 1 else "data/TBX11K"
assert Path("models/cnn.pt").is_file(), "models/cnn.pt is missing: train the custom CNN first."
for script in ("train_transfer.py", "compare.py", "gradcam.py"):
    if script == "train_transfer.py" and Path("results/resnet18/tune_metrics.json").is_file():
        print("ResNet-18 already trained, skipping.")
        continue
    print(f"\n=== {script}", flush=True)
    subprocess.run([sys.executable, f"src/{script}", "--data-root", root], check=True)
