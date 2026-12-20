# Reproduction protocol

## Registered inputs

The test split comprises LSRW Eval (30 Huawei and 20 Nikon), SICE test (58), NPE (8), MEF (17), DICM (69), LIME (10) and VV (24). These are all 236 registered images. See [inputs.csv](results/inputs.csv) for the exact keys and dimensions. A key identifies the file within a split. The raw RGB digest is the definitive identity. Store each image as H × W × 3 uint8 RGB in row-major order when computing SHA-256. Hashing a PNG file itself produces a different value. SICE uses the long-edge-960 test export. The small benchmarks use their registered resolutions. No normal-light targets enter the comparison.

### Backbones

Use the authors' weights under their own terms. Verify the file bytes against [checkpoints.json](results/checkpoints.json) before loading. Both curve backbones have a file called Epoch99.pth. Their hashes differ.

| Backbone | Checkpoint | RGB interface |
|---|---|---|
| [Zero-DCE](https://github.com/Li-Chongyi/Zero-DCE) | Epoch99.pth | second output |
| [SCI](https://github.com/vis-opt-group/SCI) | medium.pt | divide input by illumination |
| [IAT](https://github.com/cuiziteng/Illumination-Adaptive-Transformer) | best_Epoch_lol_v1.pth | third output |
| [Retinexformer](https://github.com/caiyuanhao1998/Retinexformer) | LOL_v2_real.pth | reflect-pad to multiple of 8 |
| [HVI-CIDNet](https://github.com/Fediory/HVI-CIDNet) | Generalization.safetensors | reflect-pad to multiple of 8 |
| [PairLIE](https://github.com/zhenqifu/PairLIE/tree/3fd5c1586aa5f8f0736382de36d5bf46a4e208c2) | PairLIE.pth | illumination to power 0.2 times reflectance |
| [Zero-DCE++](https://github.com/Li-Chongyi/Zero-DCE_extension/tree/09f202b690f82da939b8e6ec8535960ae97ad8bd) | Epoch99.pth | reflect-pad to multiple of 12, scale 12 |
| [PSENet](https://github.com/VinAIResearch/PSENet-Image-Enhancement) | afifi.pth | first output |
| [FourLLIE](https://github.com/wangchx67/FourLLIE) | lol2-real.pth | first output, nf = 16 |

Feed one FP32 RGB photograph in [0,1] and crop any model padding. Clamp the native RGB result to [0,1], multiply by 255, round and cast to uint8. There is no external image fusion, denoising or tone mapping. The evaluation concerns adaptation of pretrained checkpoints. Some of the underlying models have seen related datasets during their original training.

### Adaptation controls

Every iterative control starts from the same model and a new Adam optimizer on every image. Three steps use one antialiased bilinear 256 × 256 view. The final prediction uses the registered dimensions. The three implementations in [adaptation.py](llie_edit/adaptation.py) transfer the published ideas into one low-light evaluation setting. Their update budget and losses differ from some of the authors' original evaluations.

* [GainTuning](https://proceedings.neurips.cc/paper/2021/file/c7558e9d1f956b016d1fdba7ea132378-Paper.pdf) optimizes one unit-initialized multiplier per convolution output. The [Zero-DCE](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf) spatial, exposure and color terms use target 0.6 and color coefficient 0.5. The learning rate is 0.001.
* [Restore from Restored](https://arxiv.org/abs/2003.04721) forms a detached target once. It darkens the target by the input-to-target mean ratio clipped to [0.02,1], adds Gaussian noise with standard deviation 2/255 and minimizes mean squared error. The learning rate is 0.00006.
* [SPA](https://proceedings.mlr.press/v267/niu25a.html) refreshes the detached target at each step and uses two L1 losses. The first view masks 20% of a central low-frequency region covering one fifth of each spatial axis. The second uses 0.9 times the input plus 0.1 times standard Gaussian noise. The learning rate is 0.00006.

The scalar control replaces each proposed convolutional update D with W times the inner product of D and W divided by the squared norm of W, floored at 1e−20. Downstream activations are recomputed in that same forward pass. Biases and non-convolutional edits keep their normal rules. Only the full method has archived weight differences.

### Independent scoring

The audit runs without a quality network. For optional fresh evaluation, install the separate dependencies in a clean environment. PyIQA may fetch its metric weights at first use. Use the pinned model files when exact comparisons matter. Supply a directory containing niqe_modelparameters.mat and musiq_koniq_ckpt-e95806b9.pth via the optional `--assets` argument.

    python -m pip install -r requirements-scores.txt
    python score_outputs.py --device cuda --out scores.csv outputs/edited.png

For all five metrics, use the [Q-Align model revision](https://huggingface.co/q-future/one-align/tree/dcc603b95aa0ebd82afa696d4a1e20d11fc80ddb). Its custom Python code runs in the scoring process. Review the local model code before using the explicit trust option. Cache its tokenizer and image processor as well as the weights. Model loading uses local files. The authors' tokenizer and processor can use the Hugging Face cache. An isolated import directory keeps Q-Align's Transformers version separate from PyIQA's package requirement.

    python -m pip install --no-deps --target .qa transformers==4.36.1 tokenizers==0.15.2
    PYTHONPATH=.qa HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python score_outputs.py --device cuda --trusted-qalign /path/to/one-align --out five.csv outputs/edited.png

Use fresh output names. The scoring script refuses to overwrite existing tables. Q-Align uses the quality task, image input, FP16 and eager attention on CUDA. The paper used batches of 12 for Q-Align and same-size batches of up to 6 for other scorers, reduced to 3 above 1.5 megapixels. The convenience command scores each file separately. On two registered files, single-image BRISQUE differed by 0.001953125 and Q-Align matched. See [scorer_smoke.csv](results/scorer_smoke.csv). Match rows by RGB hash.

### Statistics and timing

For each dataset and metric, average over all photographs and nine models first. Subtract the comparator, divide by the magnitude of the original model mean, multiply by 100, and reverse NIQE and BRISQUE. Average the seven dataset values equally. Differences between two edited strategies use this same original denominator. Model-only numbers recompute the denominator for that model.

Resample whole photographs with replacement within dataset and, on LSRW, within camera. Keep models and methods paired. Each five-score comparison uses two-sided 99% percentile intervals from 100,000 draws with seed 8803. Bonferroni coverage applies to the five scores of a specified comparison. The exploratory comparisons share data and do not correct for the earlier search over policies.

The reference GPU used FP32, batch one, TF32 off, three warm-ups, and CUDA synchronization before and after each measured call. Peak memory is the maximum allocated PyTorch memory for each photo including resident tensors. Model loading, decoding, encoding, scoring and unallocated cache space are excluded. The 51.71 ms and 909.89 MiB values are means, not guarantees on other hardware. Maximum observed peak for full editing was 9,692.50 MiB. A fixed-resolution check used a lower-median-luminance image from each dataset, 512 × 384, three timed repeats. The iterative baselines can vary slightly on CUDA. On the Huawei_2059.png check for Zero-DCE++, 4, 7 and 8 RGB entries differed by one level on repeated GainTuning, RfR and SPA runs, respectively.

### Bursts

Each archive in [calibration](calibration/) contains one array per measured layer. The 45 arrays together cover nine architectures. Dimensions are scene × 3 × channels × channels. The second axis stores total mid-band power, symmetric cross-frame power and fine-band innovation, computed on 18 development scenes. The four frames of each scene are processed independently and registered for the probe. Only statistics are stored. The eight separate check scenes also use four exposures each. Lower relative noise is favorable. Greater repeatable amplitude indicates a stronger persistent signal and may also reflect sharpening. The average noise decrease of 19.50% and structure increase of 5.71% accompany a 3.82% decrease in mean luminance. These are high-noise burst diagnostics, separate from the seven-dataset scores.
