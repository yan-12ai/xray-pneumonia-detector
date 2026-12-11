"""Grad-CAM: shows which regions of the X-ray drove the prediction.

Idea: take the last conv layer's feature maps, weight each map by the average
gradient of the target class score w.r.t. that map, sum, ReLU, upsample.
"""
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image


class GradCAM:
    def __init__(self, model, target_layer=None):
        self.model = model.eval()
        self.target_layer = target_layer or model.layer4[-1]
        self.activations = None
        self.gradients = None
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, x, class_idx=None):
        """x: (1, 3, H, W) tensor. Returns (heatmap HxW in [0,1], probs)."""
        self.model.zero_grad()
        logits = self.model(x)
        probs = F.softmax(logits, dim=1)[0]
        if class_idx is None:
            class_idx = int(probs.argmax())
        logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)        # (1, C, 1, 1)
        cam = F.relu((weights * self.activations).sum(dim=1))[0]       # (h, w)
        cam = F.interpolate(cam[None, None], size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy(), probs.detach().cpu().numpy()


def overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.4) -> Image.Image:
    """Blend a jet-coloured heatmap over the original image."""
    img = img.convert("RGB").resize(cam.shape[::-1])
    heat = (colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    blended = (1 - alpha) * np.asarray(img, dtype=np.float32) + alpha * heat
    return Image.fromarray(blended.astype(np.uint8))
