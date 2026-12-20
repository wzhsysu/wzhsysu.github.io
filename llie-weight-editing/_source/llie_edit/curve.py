"""Native pointwise curve edit for ordinary-noise photographs in Zero-DCE++."""

import math

import torch
import torch.nn.functional as F

from .models import forward_rgb


def smooth(x, n):
    return F.avg_pool2d(x, n, 1, n // 2, count_include_pad=False)


def standardize(x):
    return (x - x.mean()) / x.std().clamp_min(0.009)


def noise_risk(x):
    weights = x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]
    y = (x * weights).sum(1, keepdim=True) * 255
    u = smooth(y, 5)
    grad = (u[:, :, 1:-1, 2:] - u[:, :, 1:-1, :-2]).abs() + (
        u[:, :, 2:, 1:-1] - u[:, :, :-2, 1:-1]
    ).abs()
    flat = grad <= grad.quantile(0.35)
    residual = x[:, :, 1:-1, 1:-1] - 0.25 * (
        x[:, :, 1:-1, 2:] + x[:, :, 1:-1, :-2] + x[:, :, 2:, 1:-1] + x[:, :, :-2, 1:-1]
    )
    luminance = (residual * weights).sum(1, keepdim=True)

    def avg(v):
        return (v * flat).sum() / flat.sum()

    brightness = avg(y[:, :, 1:-1, 1:-1])
    chroma = avg((residual - luminance).abs().mean(1, keepdim=True)) * 255
    intensity = avg(luminance.abs()) * 255
    return max(chroma, 0.4 * intensity) / (brightness + 12) / 0.05905850913020012


def adjust(m, features, image):
    """Solve for detail after removing luminance, color and low-frequency directions."""
    w = m.weight
    height, width = min(64, features.shape[-2]), min(80, features.shape[-1])

    def pool(z):
        return F.adaptive_avg_pool2d(z, (height, width))[0].flatten(1)

    active = pool(features)
    rgb = pool(image).clamp(0.002, 0.998)
    lum = rgb.mean(0)
    log_lum = (lum + 0.025).log()
    mean = lum.mean()
    gray = ((log_lum.mean().exp() - 0.025) * 0.40 + mean * 0.60).clamp(0.018, 0.54)
    floor = (0.14 * (mean - 0.17)).clamp(-0.022, 0.038)
    goal = (
        0.41
        + floor
        - 0.38 * lum.gt(0.79).float().mean()
        - 0.055 * (torch.quantile(lum, 0.93) - 0.53).clamp_min(0)
    ).clamp(0.24, 0.47)
    dc = w.sum((-1, -2))
    center = active.mean(1)
    anchor = (dc @ center + m.bias).reshape(-1, 3)
    target = -((torch.logit(goal) - torch.logit(gray)) / 8.0).clamp(0.032, 0.39)
    base = anchor + 0.46 * (target - anchor.mean()).clamp(-0.125, 0.125)
    base = base.lerp(base.mean(1, keepdim=True).expand_as(base), 0.44)
    grid = log_lum.reshape(1, 1, height, width)
    low = smooth(grid, 9)
    mid = smooth(grid, 3) - low
    fine = grid - smooth(grid, 3)
    detail = standardize((mid + 0.32 * fine) * (0.2 + 0.8 * (mid * fine > 0))).flatten()
    centered = active - center[:, None]
    nuisance = torch.stack(
        [standardize(low).flatten(), standardize(lum), standardize(rgb[0] - rgb[2])]
    )
    cov = (nuisance - nuisance.mean(1, keepdim=True)) @ centered.T / lum.numel()
    direction = centered @ detail / lum.numel()
    system = cov @ cov.T + torch.eye(3, device=w.device) * (
        0.008 * cov.square().sum() + 1e-9
    )
    direction = direction - cov.T @ torch.linalg.solve(system, cov @ direction)
    move = (-0.9 * -0.031) * direction / direction.square().sum().clamp_min(1e-9)
    cap = 0.90 * dc.norm() / math.sqrt(len(dc)) + 0.015
    move *= torch.clamp(cap / move.norm().clamp_min(1e-8), max=1.0)
    rows = w.view(-1, 3, *w.shape[1:])
    rows.lerp_(rows.mean(1, keepdim=True).expand_as(rows), 0.44)
    w.mul_(1 - 0.36)
    w.add_(move[None, :, None, None])
    m.bias.copy_(base.flatten() - w.sum((-1, -2)) @ center)


@torch.inference_mode()
def enhance(net, x):
    """Run one ordinary-route call, restoring the head even if a forward hook fails."""
    if net.training or x.shape[:2] != (1, 3) or x.ndim != 4 or min(x.shape[-2:]) < 24:
        raise ValueError(
            "Use an eval-mode Zero-DCE++ network and one RGB input of at least 24 x 24"
        )
    if noise_risk(x) >= 1:
        raise ValueError(
            "High-noise route requires separate calibration. Use recorded edits for registered inputs."
        )
    head = net.e_conv7.point_conv
    original = [(p, p.clone()) for p in head.parameters()]
    handle = head.register_forward_pre_hook(
        lambda layer, args: adjust(layer, args[0], x)
    )
    try:
        for param, _ in original:
            param.lerp_(param.mean(0, keepdim=True).expand_as(param), 0.65)
        return forward_rgb(net, "Zero-DCE++", x)
    finally:
        handle.remove()
        for param, before in original:
            param.copy_(before)
