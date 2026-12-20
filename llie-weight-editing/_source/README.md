# Burst-calibrated weight editing for low-light enhancement

[中文使用说明](README.zh-CN.md) · [Input manifest](results/inputs.csv) · [Per-image scores](results/per_image.csv) · [Data dictionary](results/README.md)

How much can a pretrained enhancer improve by changing its filters during one forward pass? This release contains the numerical evidence, the cross-frame channel operator, two live inference implementations, and a reader for exact recorded edits on nine backbones. A language model helped design the offline experiments. Deployment uses a fixed algorithm. No ground truth, optimizer, language-model call or output filter is used by the editor.

### Start with the measurements

From the extracted directory run the following with Python 3.10 or newer. No installation, GPU or internet connection is needed.

    python verify.py

The command checks release file hashes, 12,744 records, paired input identities, forward counts, signed gains, timing, and an independent burst table. The larger results bundle also verifies the nine edit archives. Errors give a nonzero exit code.

| Policy | Primary gain | Five-score mean | Calls | Mean ms | Mean peak MiB |
|---|---:|---:|---:|---:|---:|
| Original | 0.000% | 0.000% | 1 | 44.57 | 890.87 |
| GainTuning transfer | −0.027% | −0.127% | 4 | 94.80 | 1084.33 |
| Restore from Restored transfer | +0.319% | +0.553% | 5 | 86.11 | 972.22 |
| SPA transfer | −0.573% | −1.159% | 10 | 136.02 | 972.63 |
| One scalar per convolution | +0.048% | +0.471% | 1 | — | — |
| Structured editing | **+3.281%** | **+5.366%** | 1 | 51.71 | 909.89 |

The primary mean uses Q-Align, MUSIQ and reversed NIQE. Adding CLIP-IQA and reversed BRISQUE gives the five-score mean. Excluding BRISQUE gives +3.961% across four metrics. These percentages refer to score changes on this benchmark. They do not measure perceived quality on a ratio scale.

| Metric | Preferred direction | Signed improvement | Paired 99% interval | Winning model–dataset cells |
|---|:---:|---:|---:|---:|
| Q-Align | ↑ | +3.109% | [2.450, 3.780] | 52/63 |
| MUSIQ | ↑ | +2.577% | [2.168, 3.095] | 57/63 |
| NIQE | ↓ | +4.157% | [3.538, 4.799] | 51/63 |
| CLIP-IQA | ↑ | +6.003% | [5.078, 7.120] | 51/63 |
| BRISQUE | ↓ | +10.986% | [8.553, 15.935] | 42/63 |

All five improve on **7/7 pooled datasets**, **24/63 model–dataset cells**, and **422/2,124 individual model–image pairs**. All three primary scores improve in 39/63 cells. These datasets were inspected during development. The scalar control tests the value of structured updates. Attribution to the language model itself would require a matched human-designed control.

### Run the code

Use a fresh environment. The reference versions are in [environment.json](results/environment.json). Install a compatible CUDA build of PyTorch first for GPU inference. CPU inference is supported for the small examples.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python demo.py
    python -m unittest discover -s tests -v
    python uncertainty.py

On Windows, activate the environment with `.venv\Scripts\activate`. The offline demo constructs four simulated feature maps and checks the update size and kernel-sum drift. The uncertainty script recomputes 25 paired intervals using 100,000 draws and requires NumPy only.

### Enhance a photograph

The following commands fetch the [authors’ Zero-DCE++ checkpoint](https://github.com/Li-Chongyi/Zero-DCE_extension/tree/09f202b690f82da939b8e6ec8535960ae97ad8bd), verify its SHA-256 and compute the edit on a new input. Substitute a real path for `photo.png`. The default device is CPU.

    python fetch_weights.py
    python run.py --weights weights/dceplus.pth --input photo.png --output outputs/edited.png
    python run.py --mode original --weights weights/dceplus.pth --input photo.png --output outputs/original.png

Pass `--device cuda` for a GPU. Set `--mode gain`, `rfr`, or `spa` to test a three-step adaptation transfer. Each command starts from the same checkpoint. The three transfers use gradients. For SCI, pass `--model SCI --weights weights/medium.pt` and choose a baseline or replay.

### What can be run on new images?

| Implementation | Applicable inputs | How to use it |
|---|---|---|
| Zero-DCE++ live | Ordinary-noise RGB images | Use the command above. The native pointwise curve head is adjusted before evaluation. |
| HVI-CIDNet live | Ordinary-noise RGB images | Call the Python interface below with the pretrained backbone. Six calibrated layers use the joint operator. |
| All nine backbones | Exact registered inputs | The full results ZIP contains the per-image tensor differences. Provide the matching images and original models. |
| Cross-frame operator | Four aligned feature maps and matching masks | Use [modes.py](llie_edit/modes.py) or the offline demo. |

The two live implementations computed the recorded RGB results on 236/236 cases each on the reference GPU. They reject inputs on the separately calibrated high-noise route. The remaining seven backbones support registered replay. Their complete new-image routing pipelines and the original offline rule search are outside this release. No dataset images or third-party checkpoints are bundled.

```python
from llie_edit.hvi import HVIEditor

# net is the original HVI-CIDNet loaded with Generalization.safetensors.
# x is FP32 RGB in [0, 1] with shape [1, 3, H, W] on the same device.
editor = HVIEditor(net.eval())
enhanced = editor(x)
```

The editor restores parameters and removes its hooks even on an exception. Use one model instance per concurrent call. The [channel operator](llie_edit/modes.py) estimates mid-band cross-frame covariance and flat-area temporal innovation, whitens each native group and separates positive and negative eigenmodes. The rowwise update bound is 18%. The isolated operator preserves the constant and two first-order spatial modes. Exposure edits can still change brightness.

### Reproduce the registered images

Use the results bundle with its nine inner ZIP files left intact under `edits/`. Supply images under `inputs/<dataset>/<key>` with the exact RGB bytes and dimensions in the [manifest](results/inputs.csv). A different decoder, resizing or JPEG recompression can change the hash. SICE uses the registered long-edge-960 files. Do not upscale or re-encode a test file to force a match.

    python run.py --mode replay --model SCI --weights weights/medium.pt --archive edits/SCI.zip --input inputs/lsrw/Huawei_2059.png --output outputs/sci.png --device cuda
    python benchmark.py --weights weights/dceplus.pth --inputs inputs --mode live --device cuda
    python benchmark.py --weights weights/dceplus.pth --inputs inputs --mode replay --archive edits/Zero-DCE++.zip --device cuda

For any supported original model initialized by its own repository, use the batch interface below. The archive records only changed tensors as lossless differences. Each parameter must match its original and edited hashes. The context manager restores the network after a single prediction. Replay timing includes file handling and cannot reproduce deployment latency.

```python
from benchmark import evaluate

evaluate(net.eval(), "PairLIE", "inputs", mode="replay", archive="edits/PairLIE.zip")
```

See [checkpoint sources and scoring](PROTOCOL.md) for exact filenames, input conventions, adaptation losses, resampling and independent evaluation. The SHA-256 file covers the original release bytes. Keep an untouched extraction for verification if you modify the code.
