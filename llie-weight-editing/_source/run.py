"""Run one photograph through the live curve editor, a baseline or a recorded edit."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from llie_edit import curve
from llie_edit.adaptation import Adapter
from llie_edit.models import forward_rgb, load_model
from llie_edit.replay import Replay, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["Zero-DCE++", "SCI"], default="Zero-DCE++")
    parser.add_argument(
        "--mode",
        choices=["live", "replay", "original", "gain", "rfr", "spa"],
        default="live",
    )
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--archive", type=Path, help="ZIP for a single model from the results bundle"
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if (
        args.output.suffix.lower() != ".png"
        or args.output.resolve() == args.input.resolve()
    ):
        parser.error("Choose a separate PNG output")
    if args.mode == "live" and args.model != "Zero-DCE++":
        parser.error(
            "Live mode here uses Zero-DCE++. SCI supports replay and the baselines."
        )
    if args.mode == "replay" and args.archive is None:
        parser.error("Replay needs --archive")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    network = load_model(args.model, args.weights, args.device)
    with Image.open(args.input) as im:
        rgb = np.array(im.convert("RGB"))
    x = (
        torch.tensor(rgb, device=args.device, dtype=torch.float32)
        .permute(2, 0, 1)
        .unsqueeze(0)
        / 255
    )
    expected = None
    if args.mode == "live":
        y = curve.enhance(network, x)
    elif args.mode == "replay":
        archive = Replay(args.archive)
        if archive.index["model"] != args.model:
            parser.error("Archive belongs to a different model")
        with archive.apply(network, rgb) as expected:
            y = forward_rgb(network, args.model, x)
    elif args.mode == "original":
        with torch.inference_mode():
            y = forward_rgb(network, args.model, x)
    else:
        y = Adapter(network, args.model, args.mode)(x)
    if y.shape != x.shape or not torch.isfinite(y).all():
        raise RuntimeError("Unexpected output")
    output = y[0].mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output).save(args.output)
    print("Input RGB SHA-256 ", digest(rgb))
    print("Output RGB SHA-256", digest(output))
    if expected is not None:
        if digest(output) != expected:
            raise SystemExit(
                f"Output saved but pixels differ. Expected {expected}. Check hardware and library versions."
            )
        print("PASS • reproduced the registered output")


if __name__ == "__main__":
    main()
