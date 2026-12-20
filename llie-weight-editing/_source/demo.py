"""Exercise burst calibration without internet access, photos or model weights."""

import torch

from llie_edit.modes import aligned_statistics, kernel_delta, operators


def experiment():
    gen = torch.Generator().manual_seed(872)
    width = 48
    edge = torch.zeros(width, width)
    edge[:, : width // 2] = 1
    flat = 1 - edge
    fixed = torch.zeros(1, 2, width, width)
    fixed[:, 0] = edge * torch.sin(torch.arange(width) * 0.8)
    frames = (
        fixed
        + torch.randn(4, 2, width, width, generator=gen)
        * torch.tensor([0.01, 0.2])[None, :, None, None]
    )
    stats = aligned_statistics(frames, edge, flat)
    positive, negative = operators(stats[None])
    filters = torch.randn(3, 2, 3, 3, generator=gen)
    delta = kernel_delta(filters, (positive, negative), 0.8, 0.32, 0.46, 0.62)
    print("Repeatable feature power", stats[1].diag().tolist())
    print("Flat-region innovations", stats[2].diag().tolist())
    print("Largest filter-sum drift", delta.sum((-1, -2)).abs().max().item())
    print(
        "Largest relative update",
        (delta.flatten(1).norm(dim=1) / filters.flatten(1).norm(dim=1)).max().item(),
    )
    return stats, filters, delta


if __name__ == "__main__":
    experiment()
