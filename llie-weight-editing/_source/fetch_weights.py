"""Fetch only the pinned Zero-DCE++ checkpoint from its authors' repository."""

import json
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
URL = (
    "https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE_extension/"
    "09f202b690f82da939b8e6ec8535960ae97ad8bd/Zero-DCE%2B%2B/"
    "snapshots_Zero_DCE%2B%2B/Epoch99.pth"
)


def main():
    target = ROOT / "weights" / "dceplus.pth"
    original = json.loads((ROOT / "results" / "checkpoints.json").read_text())[
        "Zero-DCE++"
    ]["checkpoint"]
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        data = target.read_bytes()
    else:
        with urlopen(URL, timeout=90) as response:
            data = response.read(1_000_000)
    if sha256(data).hexdigest() != original:
        raise SystemExit("Unexpected checkpoint. No file has been written.")
    if not target.exists():
        target.write_bytes(data)
    print("Verified", target)


if __name__ == "__main__":
    main()
