"""Offline screening demo: upload a chest X-ray, see the model score and a Grad-CAM heat map.

Research prototype, NOT a diagnostic system. Runs on this computer only (127.0.0.1).
Usage: python demo/app.py [--model models/resnet18.pt]   then open http://127.0.0.1:8000
"""
import argparse
import base64
import io
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inference import grad_cam, load, scores  # noqa: E402

MAX_BYTES = 20_000_000

PAGE = """<!doctype html><meta charset="utf-8"><title>TB screening demo</title>
<style>body{font-family:sans-serif;max-width:860px;margin:2em auto;padding:0 1em}
.warn{background:#fff3cd;padding:.8em;border-radius:6px}img{width:48%;margin-right:1%}
#result{font-size:1.3em;margin:1em 0}</style>
<h1>Tuberculosis screening support (demo)</h1>
<p class="warn"><b>Research prototype, not a diagnosis.</b> A health professional and a laboratory
test must confirm any finding. A negative result does not rule out tuberculosis.</p>
<p>Choose a frontal chest X-ray (PNG or JPEG): <input type="file" id="file" accept="image/png,image/jpeg"></p>
<div id="result"></div><div id="images"></div>
<script>
file.onchange = async () => {
  if (!file.files[0]) return;
  result.textContent = 'Analysing...'; images.innerHTML = '';
  const reply = await fetch('/predict', {method: 'POST', body: file.files[0]});
  const r = await reply.json();
  if (!reply.ok) { result.textContent = r.error; return; }
  result.textContent = (r.flagged ? 'FLAGGED: refer for TB testing. ' : 'Not flagged by the model. ')
    + 'Model score ' + r.score.toFixed(3) + ' (flag threshold ' + r.threshold.toFixed(3) + ').';
  for (const src of [r.original, r.heatmap]) {
    const img = document.createElement('img'); img.src = 'data:image/png;base64,' + src; images.append(img);
  }
};
</script>"""


def png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).resize((448, 448), Image.BILINEAR).save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def analyse(model, ckpt, data):
    size = ckpt["image_size"]
    with Image.open(io.BytesIO(data)) as img:
        gray = np.array(img.convert("L").resize((size, size), Image.BILINEAR))
    tensor = torch.from_numpy(gray)[None]
    score = float(scores(model, ckpt, tensor[None])[0])
    cam = grad_cam(model, ckpt, tensor)
    base = np.repeat(gray[..., None], 3, axis=2).astype(float)
    heat = colormaps["jet"](cam)[..., :3] * 255
    overlay = (0.65 * base + 0.35 * heat).astype(np.uint8)
    return {"score": score, "threshold": ckpt["threshold"], "flagged": score >= ckpt["threshold"],
            "original": png(gray), "heatmap": png(overlay)}


def make_handler(model, ckpt):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, content_type, body):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.send(200, "text/html; charset=utf-8", PAGE.encode())

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            if self.path != "/predict" or not 0 < length <= MAX_BYTES:
                return self.send(400, "application/json", b'{"error": "Send one image under 20 MB."}')
            try:
                reply, status = analyse(model, ckpt, self.rfile.read(length)), 200
            except (OSError, ValueError, Image.DecompressionBombError):
                reply, status = {"error": "That file could not be read as an image."}, 400
            self.send(status, "application/json", json.dumps(reply).encode())

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    default = "models/resnet18.pt" if Path("models/resnet18.pt").is_file() else "models/cnn.pt"
    p.add_argument("--model", default=default)
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    model, ckpt = load(args.model)
    print(f"Model: {args.model}. Open http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    HTTPServer(("127.0.0.1", args.port), make_handler(model, ckpt)).serve_forever()


if __name__ == "__main__":
    main()
