"""Inference-only interfaces for the evaluation checkpoints."""

import json
from hashlib import sha256
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class Illumination(nn.Module):
    """One residual stage of SCI with the medium checkpoint."""

    def __init__(self):
        super().__init__()
        self.in_conv = nn.Sequential(nn.Conv2d(3, 3, 3, padding=1), nn.ReLU())
        self.conv = nn.Sequential(
            nn.Conv2d(3, 3, 3, padding=1), nn.BatchNorm2d(3), nn.ReLU()
        )
        self.blocks = nn.ModuleList([self.conv])
        self.out_conv = nn.Sequential(nn.Conv2d(3, 3, 3, padding=1), nn.Sigmoid())

    def forward(self, x):
        features = self.in_conv(x)
        illumination = self.out_conv(features + self.conv(features))
        return (illumination + x).clamp(0.0001, 1)


class Separable(nn.Module):
    def __init__(self, width, outputs):
        super().__init__()
        self.depth_conv = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.point_conv = nn.Conv2d(width, outputs, 1)

    def forward(self, x):
        return self.point_conv(self.depth_conv(x))


class SharedCurve(nn.Module):
    """Zero-DCE++ with the scale-12 inference convention."""

    def __init__(self):
        super().__init__()
        for index, width in enumerate([3, 32, 32, 32, 64, 64, 64], 1):
            self.add_module(f"e_conv{index}", Separable(width, 3 if index == 7 else 32))

    def forward(self, x):
        z = F.interpolate(x, scale_factor=1 / 12, mode="bilinear", align_corners=False)
        skip = []
        for block in (self.e_conv1, self.e_conv2, self.e_conv3, self.e_conv4):
            z = block(z).relu_()
            skip.append(z)
        for block, earlier in zip((self.e_conv5, self.e_conv6), [skip[2], skip[1]]):
            z = block(torch.cat([earlier, z], 1)).relu_()
        curve = self.e_conv7(torch.cat([skip[0], z], 1)).tanh()
        curve = F.interpolate(
            curve, scale_factor=12, mode="bilinear", align_corners=True
        )
        for _ in range(8):
            x = x + curve * (x.pow(2) - x)
        return x, curve


def load_model(name, path, device):
    metadata = Path(__file__).resolve().parents[1] / "results" / "checkpoints.json"
    expected = json.loads(metadata.read_text())[name]["checkpoint"]
    if sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise ValueError(f"{name} checkpoint mismatch. Expected {expected}")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if name == "SCI":
        state = {
            k.removeprefix("enhance."): v
            for k, v in state.items()
            if k.startswith("enhance.")
        }
        model = Illumination()
    elif name == "Zero-DCE++":
        model = SharedCurve()
    else:
        raise ValueError(
            "Supply the initialized model to forward_rgb for other backbones"
        )
    model.load_state_dict(state, strict=True)
    return model.to(device).requires_grad_(False).eval()


def forward_rgb(net, name, x):
    """Return a cropped RGB tensor in [0,1], matching the registered model interface."""
    h, w = x.shape[-2:]
    multiple = (
        8
        if name in ("HVI-CIDNet", "Retinexformer")
        else 12
        if name == "Zero-DCE++"
        else 1
    )
    if multiple != 1:
        x = F.pad(x, (0, -w % multiple, 0, -h % multiple), "reflect")
    output = net(x)
    if name == "SCI":
        result = x / output
    elif name == "Zero-DCE":
        result = output[1]
    elif name == "IAT":
        result = output[2]
    elif name == "PairLIE":
        result = output[0].pow(0.2) * output[1]
    elif name in ("PSENet", "Zero-DCE++", "FourLLIE"):
        result = output[0]
    elif name in ("Retinexformer", "HVI-CIDNet"):
        result = output
    else:
        raise ValueError(f"Unknown model {name}")
    return result[:, :, :h, :w].clamp(0, 1)
