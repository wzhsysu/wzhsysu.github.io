"""Ordinary-noise deployment for an initialized HVI-CIDNet backbone."""

import numpy as np
import torch

from .curve import noise_risk
from .models import forward_rgb
from .modes import agreement, kernel_delta, load_operators


class HVIEditor:
    def __init__(self, net):
        self.net = net
        self.modes = load_operators(net, "HVI-CIDNet")

    @torch.inference_mode()
    def __call__(self, x):
        if (
            self.net.training
            or x.ndim != 4
            or x.shape[:2] != (1, 3)
            or min(x.shape[-2:]) < 24
        ):
            raise ValueError(
                "Use an eval-mode HVI-CIDNet and one RGB image of at least 24 x 24"
            )
        if noise_risk(x) >= 1:
            raise ValueError("High-noise route requires separate calibration")
        intensity = self.net.get_submodule("ID_block0.1")
        chroma = self.net.get_submodule("HVD_block0.1")
        targets = {
            self.net.get_submodule(name): mode for name, mode in self.modes.items()
        }
        params = {
            p: p.clone()
            for layer in [*targets, intensity, chroma]
            for p in layer.parameters(recurse=False)
        }
        confidence = agreement(x)
        seen = set()

        def apply(module, inputs):
            if module not in seen:
                seen.add(module)
                module.weight.add_(
                    kernel_delta(
                        module.weight, targets[module], confidence, 0.18, 0.54, 0.0
                    )
                )

        handles = []
        try:
            gray = (x * x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(
                1, keepdim=True
            ) * 255
            exposure = 0.12 + 0.48 * float(
                np.clip(np.log(45 / (gray.mean().item() + 2)), -0.75, 0.85)
            )
            w = intensity.weight
            w.mul_(1 + 0.29 * exposure)
            for p in (chroma.weight, chroma.bias):
                if p is not None:
                    p.mul_(1 - 0.32)
            w.add_(w - w.mean((-1, -2), keepdim=True), alpha=-0.32 * 0.10)
            for layer in targets:
                handles.append(layer.register_forward_pre_hook(apply))
            return forward_rgb(self.net, "HVI-CIDNet", x)
        finally:
            for handle in handles:
                handle.remove()
            for p, initial in params.items():
                p.copy_(initial)
