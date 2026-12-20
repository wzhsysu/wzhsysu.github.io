"""Re-score RGB files one at a time. Q-Align requires a reviewed local model directory."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from llie_edit.replay import digest


@torch.inference_mode()
def score(paths, device, assets=None, qalign=None):
    import pyiqa

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    predictors = {}
    for key, filename in (
        ("niqe", "niqe_modelparameters.mat"),
        ("musiq", "musiq_koniq_ckpt-e95806b9.pth"),
        ("clipiqa", None),
        ("brisque", None),
    ):
        kwargs = (
            {"pretrained_model_path": str(assets / filename)}
            if assets and filename
            else {}
        )
        predictors[key] = pyiqa.create_metric(key, device=device, **kwargs).eval()
    if qalign:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            str(qalign.resolve()),
            trust_remote_code=True,
            local_files_only=True,
            attn_implementation="eager",
            torch_dtype=torch.float16,
            device_map={"": 0},
        ).eval()
    for path in paths:
        with Image.open(path) as f:
            pic = f.convert("RGB")
        rgb = np.array(pic)
        x = (
            torch.from_numpy(rgb)
            .to(device)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .contiguous()
            .float()
            / 255
        )
        torch.backends.cudnn.deterministic = True
        values = {name: net(x).item() for name, net in predictors.items()}
        if qalign:
            torch.backends.cudnn.deterministic = False
            values["qalign"] = model.score(
                [pic], task_="quality", input_="image"
            ).item()
        if not np.isfinite(list(values.values())).all():
            raise ValueError(f"Invalid score for {path}")
        yield {"file": path.name, "rgb_sha": digest(rgb), **values}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--assets", type=Path, help="Directory with the NIQE and MUSIQ weights"
    )
    parser.add_argument(
        "--trusted-qalign",
        type=Path,
        help="Run the model's own Python code from a trusted local Q-Align directory",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.trusted_qalign and (
        args.device != "cuda" or not args.trusted_qalign.is_dir()
    ):
        parser.error("Q-Align scoring here needs CUDA and a local model directory")
    if args.out.suffix.lower() != ".csv":
        parser.error("Expected --out scores.csv")
    fields = ["file", "rgb_sha", "niqe", "musiq", "clipiqa", "brisque"]
    if args.trusted_qalign:
        fields.append("qalign")
    with args.out.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in score(args.files, args.device, args.assets, args.trusted_qalign):
            writer.writerow(row)
            print("Scored", row["file"], file=sys.stderr)
