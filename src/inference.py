"""Load a trained network, score images and compute Grad-CAM heat maps."""
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from models import CustomCNN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_resnet18(pretrained=False):
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def to_input(batch, name, mean=None, std=None):
    """Turn uint8 grayscale images [N,1,H,W] into the input a model expects."""
    x = batch.float() / 255
    if name == "custom_cnn":
        return (x - mean) / std
    m = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x.expand(-1, 3, -1, -1) - m) / s


def load(path):
    """Return (model in eval mode, checkpoint dictionary)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = CustomCNN() if ckpt["model"] == "custom_cnn" else build_resnet18()
    model.load_state_dict(ckpt["state_dict"])
    return model.to(DEVICE).eval(), ckpt


@torch.no_grad()
def scores(model, ckpt, images, batch_size=64):
    """Probability-like scores (sigmoid of the logit) for uint8 images."""
    model.eval()
    out = [model(to_input(b.to(DEVICE), ckpt["model"], ckpt.get("mean"), ckpt.get("std"))).reshape(-1)
           for b in images.split(batch_size)]
    return torch.cat(out).sigmoid().cpu().numpy()


def last_conv(model, ckpt):
    return model.features[-1][2] if ckpt["model"] == "custom_cnn" else model.layer4


def grad_cam(model, ckpt, image):
    """Heat map in [0, 1] (H, W) for the TB score of one uint8 image [1,H,W]."""
    store = {}

    def hook(_module, _inputs, output):
        store["features"] = output.clone()
        return store["features"].clone()  # later in-place layers must not change our copy

    handle = last_conv(model, ckpt).register_forward_hook(hook)
    try:
        x = to_input(image[None].to(DEVICE), ckpt["model"], ckpt.get("mean"), ckpt.get("std")).clone().requires_grad_(True)
        logit = model(x).reshape(-1)[0]
        (grad,) = torch.autograd.grad(logit, store["features"])
    finally:
        handle.remove()
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["features"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0].detach().cpu()
    return (cam / cam.max()).numpy() if cam.max() > 0 else cam.numpy()
