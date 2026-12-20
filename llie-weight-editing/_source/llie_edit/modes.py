"""Cross-frame channel statistics and the filter update from the paper."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CALIBRATION = Path(__file__).resolve().parents[1] / "calibration"


def box(x, k):
    return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)


def aligned_statistics(frames, edge, flat):
    """Return P, R and F for four registered C x H x W feature maps.

    The two H x W masks must be nonnegative, with invalid sites set to zero.
    Frames are collected offline from separate calls to the unedited network.
    """
    if frames.ndim != 4 or frames.shape[0] != 4:
        raise ValueError("Expected four aligned feature maps")

    def covariance(x, y, mask):
        if mask.shape != frames.shape[-2:] or mask.min() < 0 or mask.sum() <= 0:
            raise ValueError("Invalid mask")
        weights = mask.flatten()[None, None, :]
        return ((x.flatten(2) * weights) @ y.flatten(2).mT).mean(
            0
        ) / weights.sum().clamp_min(1.0)

    mid = box(frames, 3) - box(frames, 9)
    high = frames - box(frames, 3)
    innovation = high - high.mean(0)
    power = covariance(mid, mid, edge)
    cross = covariance(mid, (mid.sum(0, keepdim=True) - mid) / 3, edge)
    variance = covariance(innovation, innovation, flat) * (4 / 3)
    return torch.stack([power, 0.5 * (cross + cross.T), variance])


def operators(scenes, groups=1):
    """Map scene x 3 x C x C statistics to native-group right multipliers."""
    t = torch.as_tensor(scenes, device="cpu", dtype=torch.float64)
    if (
        t.ndim != 4
        or t.size(1) != 3
        or t.size(2) != t.size(3)
        or groups < 1
        or t.size(2) % groups
    ):
        raise ValueError("Invalid channel groups or statistics")
    scale = (t[:, 0] + t[:, 2]).diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-11)
    power, repeat, noise = (t / scale[:, None, None, None]).mean(0)
    size = power.size(0) // groups

    def blocks(a):
        return torch.stack(
            [a[i : i + size, i : i + size] for i in range(0, len(a), size)]
        )

    chol = torch.linalg.cholesky(
        blocks(power + noise) + 0.05 * torch.eye(size, dtype=t.dtype)[None]
    )
    inv = torch.linalg.inv(chol)
    white = inv @ blocks(repeat - noise) @ inv.mT
    eigen, basis = torch.linalg.eigh(0.5 * (white + white.mT))
    eigen = eigen.clamp(-1, 1)
    left = chol @ basis
    right = basis.mT @ inv

    def transform(v):
        return (left * v[:, None]) @ right

    return transform(eigen.clamp_min(0)), transform((-eigen).clamp_min(0))


def agreement(rgb):
    """Clipped agreement of two diagonal pairs on an interior luminance grid."""
    y = (rgb * rgb.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(
        1, keepdim=True
    )
    band = box(y, 3) - box(y, 9)
    u = 0.5 * (band + band.roll((-1, -1), (2, 3)))
    v = 0.5 * (band.roll(-1, 2) + band.roll(-1, 3))
    score = box(2 * u * v, 5) / (box(u * u + v * v, 5) + 1e-10)
    return score[:, :, 2:-2:3, 2:-2:3].mean().clamp(0.1, 0.96)


def kernel_delta(weight, modes, confidence, a, b, mix):
    """Edit incoming channels within each group and cap each output row at 18%."""
    positive, negative = (t.to(weight) for t in modes)
    groups = positive.shape[0]
    if (
        weight.ndim != 4
        or weight.shape[-2:] != (3, 3)
        or weight.shape[0] % groups
        or positive.shape[1:] != (weight.size(1),) * 2
    ):
        raise ValueError("Expected a matching grouped 3 x 3 kernel")
    right = a * confidence * positive - b * (1.20 - 0.62 * confidence) * negative
    w = weight.reshape(groups, -1, weight.size(1), 9)
    c = weight.new_tensor([[1, 1, 1], [1, 0, -1], [1, -2, 1]])
    c = c / c.norm(dim=1, keepdim=True)
    protected = (c[:, None, :, None] * c[None, :, None, :]).reshape(9, 9)[[0, 1, 3]]
    residual = w - (w @ protected.T) @ protected
    stencil = w.new_tensor(
        [-0.125, -0.125, -0.125, -0.125, 1.0, -0.125, -0.125, -0.125, -0.125]
    )
    template = (1 - mix) * residual + mix * (w.sum(-1, keepdim=True) * stencil)
    delta = (template.transpose(2, 3) @ right[:, None]).transpose(2, 3).contiguous()
    cap = (
        0.18 * w.flatten(2).norm(dim=2) / delta.flatten(2).norm(dim=2).clamp_min(1e-8)
    ).clamp_max(1.0)
    return (delta * cap[:, :, None, None]).reshape_as(weight)


def scalar_projection(weight, delta):
    """Closest update parallel to a whole layer's original weight."""
    return weight * ((weight * delta).sum() / weight.square().sum().clamp_min(1e-20))


def load_operators(model, name):
    """Load the channel statistics at each recorded layer."""
    with np.load(CALIBRATION / (name + ".npz"), allow_pickle=False) as data:
        return {
            layer: operators(data[layer], model.get_submodule(layer).groups)
            for layer in data.files
        }
