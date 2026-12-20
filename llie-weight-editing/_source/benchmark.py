"""Check an entire registered split against output hashes. Requires user-supplied images."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from llie_edit.curve import enhance
from llie_edit.hvi import HVIEditor
from llie_edit.models import forward_rgb, load_model
from llie_edit.replay import Replay, digest
from verify import MODELS, read_cases


@torch.inference_mode()
def evaluate(net, name, root, mode, archive=None, outputs=None):
    """Run all 236 inputs with an initialized backbone and the registered tensor convention."""
    if net.training or name not in MODELS:
        raise ValueError("Expected one of the nine backbones in eval mode")
    device = next(net.parameters()).device
    if mode == "replay":
        book = Replay(archive)
        if book.index["model"] != name:
            raise ValueError("Wrong archive")
    elif mode == "live":
        if name == "HVI-CIDNet":
            live = HVIEditor(net)
        elif name == "Zero-DCE++":

            def live(x):
                return enhance(net, x)
        else:
            raise ValueError("The live ports support HVI-CIDNet and Zero-DCE++")
    elif mode != "original":
        raise ValueError("Mode must be original, live or replay")
    mismatches = []
    cases = read_cases()
    count = 0
    for (ds, key, model), records in sorted(cases.items()):
        if model != name:
            continue
        rec = records["original" if mode == "original" else "full"]
        path = Path(root) / ds / key
        if Path(key).name != key:
            raise ValueError("Invalid filename")
        with Image.open(path) as im:
            rgb = np.array(im.convert("RGB"))
        if digest(rgb) != rec["source_sha"]:
            raise ValueError(
                f"RGB bytes for {path} differ. Check the split, decoder and resolution."
            )
        x = (
            torch.tensor(rgb, device=device, dtype=torch.float32)
            .permute(2, 0, 1)
            .unsqueeze(0)
            / 255
        )
        if mode == "original":
            y = forward_rgb(net, name, x)
        elif mode == "live":
            y = live(x)
        else:
            with book.apply(net, rgb) as expected:
                if expected != rec["rgb_sha"]:
                    raise ValueError(f"Output metadata mismatch for {path}")
                y = forward_rgb(net, name, x)
        if y.shape != x.shape or not torch.isfinite(y).all():
            raise RuntimeError(f"Invalid output at {path}")
        result = y[0].mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
        if digest(result) != rec["rgb_sha"]:
            mismatches.append((ds, key))
        if outputs:
            dest = Path(outputs) / name / mode / ds / (key + ".png")
            dest.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(result).save(dest)
        count += 1
    print(f"{name} {mode} — {count - len(mismatches)}/{count} identical RGB outputs")
    if mismatches:
        raise RuntimeError(f"First differences {mismatches[:5]}")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["Zero-DCE++", "SCI"], default="Zero-DCE++")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=["live", "original", "replay"], default="live"
    )
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--outputs", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.mode == "replay" and not args.archive:
        parser.error("Specify --archive")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_model(args.model, args.weights, args.device)
    evaluate(model, args.model, args.inputs, args.mode, args.archive, args.outputs)
