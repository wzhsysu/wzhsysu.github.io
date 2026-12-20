# Reading the evidence

Use [per_image.csv](per_image.csv) as the primary table. Its unique key is (dataset, key, model, method). Rows use the original score directions. The reference for every image is its unedited output. No clean image is needed.

| Field | Meaning |
|---|---|
| dataset, key, h, w | Split, registered filename, height and width |
| model, method | Pretrained backbone and policy |
| source_sha, rgb_sha | SHA-256 of decoded input or predicted RGB8 bytes |
| calls | Number of backbone forward calls, including adaptation |
| qalign, musiq, clipiqa | Higher is better |
| niqe, brisque | Lower is better |
| ms, peak_mib | Synchronized elapsed milliseconds and peak allocated MiB. Blank on the scalar control |
| repaired | Number of nonfinite gradient entries replaced during adaptation, when recorded |

Policy names are original (unedited), gain (GainTuning transfer), rfr (Restore from Restored transfer), spa (SPA transfer), scalar (projected convolution edits) and full (structured edits).

* **inputs.csv** lists all 236 photos. **checkpoints.json** identifies original weights, per-model archives and the tested replay reader. **environment.json** records the reference setup.
* **overall.csv**, **by_dataset.csv**, **by_model.csv** and **by_cell.csv** refer to the five timed policies. The scalar control was evaluated separately. The all_up field in these tables uses the three primary metrics.
* **full_vs_controls_comparisons.csv** lists paired confidence intervals, cell counts and one-dataset-omitted sensitivity. **full_vs_controls_domain.csv** and **full_vs_controls_cells.csv** give signed differences against each control. Here all_up means all five measures. All differences use the original denominator.
* **paired.csv** contains the timed-policy contrasts and the 95% intervals from 10,000 paired draws. **fixed_all.csv**, **fixed_summary.csv** and **fixed_consistency.csv** cover the separate fixed-size repeat experiment.
* **burst_records.csv** and **burst_stats.csv** concern the eight burst check scenes and five timed policies. Each row in the first table summarizes four frames. Noise and structure are proxies.
* **rescore_check.csv** contains 126 additional score checks. **scorer_smoke.csv** holds two independent re-evaluations by the public script.

The larger results bundle adds an edits directory. Each model ZIP contains index.json and deduplicated NumPy arrays. The index maps input hashes to layer names, expected tensor hashes, array locations and output RGB hashes. Float64 differences reconstruct the exact modified FP32 tensors from the corresponding checkpoint. Input photos, prediction images, checkpoints, author credentials and server paths are omitted.
