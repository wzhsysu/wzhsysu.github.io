"""Episodic LLIE transfers: RfR, GainTuning and SPA. All views serve adaptation only."""

import torch
from torch import nn
from torch.nn import functional as F

from .models import forward_rgb


def reference_free(y, x):
    # Zero-DCE Eqs. 4-6 and 8. No curve-map loss for arbitrary RGB networks.
    u, v = [F.avg_pool2d(z.mean(1, True), 4) for z in (y, x)]
    spatial = 0
    for d in (2, 3):
        spatial = spatial + (u.diff(dim=d).abs() - v.diff(dim=d).abs()).square().sum()
    spatial *= 2 / u.numel()
    exposure = (F.avg_pool2d(u, 4) - 0.6).abs().mean()
    m = y.mean((2, 3))
    return spatial + exposure + 0.5 * (m - m.roll(1, 1)).square().sum()


def spa_views(x, g):
    # SPA, Eqs. 4 and 5. Clip to the valid RGB domain of these enhancers.
    h, w = x.shape[-2:]
    mask = x.new_ones(1, 1, h, w)
    mask[
        :, :, h // 2 - h // 10 : h // 2 + h // 10, w // 2 - w // 10 : w // 2 + w // 10
    ] = (
        torch.rand((1, 1, 2 * (h // 10), 2 * (w // 10)), generator=g, device=x.device)
        >= 0.2
    )
    lo = torch.fft.ifft2(
        torch.fft.fft2(x) * torch.fft.ifftshift(mask, dim=(-2, -1))
    ).real
    hi = 0.9 * x + 0.1 * torch.randn(x.shape, generator=g, device=x.device)
    return lo.contiguous().clamp(0, 1), hi.clamp(0, 1)


def attach(module, p):
    # One output multiplier per convolution channel, including any bias.
    module.register_forward_hook(lambda mod, args, out: out * p)


class Adapter:
    def __init__(self, net, k, mode):
        assert mode in ("gain", "rfr", "spa")
        self.net, self.k, self.mode = net, k, mode
        if mode == "gain":
            self.params = []
            for m in net.modules():
                if isinstance(m, nn.Conv2d):
                    p = nn.Parameter(m.weight.new_ones((1, m.out_channels, 1, 1)))
                    self.params.append(p)
                    attach(m, p)
        else:
            self.params = [p for p in net.parameters() if p.is_floating_point()]
            for p in self.params:
                p.requires_grad_(True)
        self.initial = [p.detach().clone() for p in self.params]
        self.lr = {"rfr": 6e-5, "spa": 6e-5, "gain": 1e-3}[mode]
        assert self.params

    @torch.no_grad()
    def __call__(self, x):
        def f(z):
            return forward_rgb(self.net, self.k, z)

        for parameter, initial in zip(self.params, self.initial):
            parameter.copy_(initial)
        g = torch.Generator(device=x.device).manual_seed(20261220)
        optimizer = torch.optim.Adam(self.params, lr=self.lr, foreach=True)
        a = F.interpolate(
            x, (256, 256), mode="bilinear", align_corners=False, antialias=True
        ).clamp(0, 1)
        if self.mode == "rfr":
            target = f(a).detach()
            ratio = (a.mean() / target.mean().clamp_min(1e-5)).clamp(0.02, 1.0)
        repaired = x.new_zeros((), dtype=torch.long)
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            if self.mode == "rfr":
                noise = torch.randn(a.shape, device=a.device, generator=g) * (2 / 255)
                views = [(ratio * target + noise).clamp(0, 1)]
            if self.mode == "spa":
                target = f(a).detach()
                views = spa_views(a, g)
            with torch.enable_grad():
                if self.mode == "gain":
                    reference_free(f(a), a).backward()
                else:
                    for z in views:
                        loss = (
                            F.l1_loss(f(z), target)
                            if self.mode == "spa"
                            else F.mse_loss(f(z), target)
                        )
                        loss.backward()
            grads = [p.grad for p in self.params if p.grad is not None]
            assert grads
            # A singular derivative on black pixels is zeroed and counted, never silently dropped.
            finite = all(bool(torch.isfinite(grad).all()) for grad in grads)
            if not bool(finite):
                for grad in grads:
                    repaired += (~torch.isfinite(grad)).sum()
                    grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        self.audit = {
            "steps": 3,
            "active": sum(p.numel() for p in grads),
            "repaired": int(repaired),
        }
        return f(x)
