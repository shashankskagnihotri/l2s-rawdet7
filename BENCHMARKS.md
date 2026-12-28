# RAWDet-7 benchmark notes

## Which results are included?

[Fatima et al., TMLR 2026](https://openreview.net/pdf?id=UHTJrsYieo) report detection, captioning and human comparisons. This kit indexes **detection**. The authors' [plotting notebook](https://github.com/Mishalfatima/RawDet-7/blob/1e025fdfcb4e8d537ea64abdf91a3dcd652c5e8d/neurips_paper_plotting.ipynb) identifies the original result files. The source columns and precision are preserved in [results](rawdet7/results).

| `--source` | Rows | Origin |
|---|---:|---|
| `combined` | 361 | results_summary_combined.csv, trained on pooled RAWDet-7 |
| `individual` | 88 | results_summary_individual.csv, trained on each indicated source |
| `table2` | 19 | All published MM-Grounding-DINO Swin-T rows, transcribed at paper precision |
| `table4` | 6 | All published Faster R-CNN three/four-plane rows, transcribed at paper precision |
| `gdino_csv` | 17 | all_zero_shot.csv from the authors' notebook. These 17 also appear in Table 2, matching to 3 decimals |

One blank delimiter row in each conventional detector CSV is ignored. The 491 source records include overlapping conditions. Use one source at a time for a comparison. The table 4 three-channel rows and some pooled gamma rows have different numbers for nominally identical settings. They retain separate provenance. No AP95 value is imputed when the source has none. Historical detector summaries lack individual prediction files and complete run metadata. They are unsuitable as official challenge scores.

Use `--input raw`, `--input rggb` (four planes), or `--input srgb`. A three-channel image derived from a mosaic counts as raw. Filters `--train` and `--val` accept `combined`, `praw`, `nikon`, `sony`, `raod` and `zurich`. Frozen zero-shot models have `--train frozen`. Classifier IDs follow the release, with class zero reserved for background.

## Re-run a comparison

Use Linux x86-64, Python 3.11 and a CUDA 12.1 compatible driver. The optional environment pins the official MMCV wheel for Torch 2.1, stock MMDetection 3.3 and MMEngine 0.10.6. Use a fresh environment. The training scripts never set GPU visibility.

```bash
python3.11 -m venv .venv-mm
source .venv-mm/bin/activate
python -m pip install -r requirements-mmdet.txt

# Plan all pooled experiments for one setting.
python benchmark.py --data "$DATA" --out experiments --source combined --bits 4 --method loggamma

# Execute all selected runs and print measured metrics beside their historical records.
python benchmark.py --data "$DATA" --out experiments --source combined \
  --bits 4 --method loggamma --model frcnn --execute
```

With no filters the plan covers 162 training configurations, 462 trained-model evaluations and 9 frozen-model evaluations. Only `--execute` runs them. The plan groups overlapping historical rows for a single re-run of each nominal condition while preserving every source value. For parallel execution use different training conditions on separate devices. A pooled checkpoint can evaluate on any subset.

```bash
python -m rawdet7 validate --data "$DATA" --source nikon \
  --checkpoint experiments/frcnn-combined-4-loggamma/train/latest.pt --out runs/nikon
python -m rawdet7 zero-shot --data "$DATA" --bits 8 --mode srgb --out runs/gdino-srgb
```

## Input protocol

See the [original quantizer](https://github.com/Mishalfatima/RawDet-7/blob/1e025fdfcb4e8d537ea64abdf91a3dcd652c5e8d/mmengine/mmengine/model/base_model/base_model.py) and [sensor loader](https://github.com/Mishalfatima/RawDet-7/blob/1e025fdfcb4e8d537ea64abdf91a3dcd652c5e8d/mmcv/mmcv/transforms/loading.py). We use the release's directory names NIKON and SONY, and the full rawpy mosaic, including the margins. RAOD is packed little-endian uint24. Zurich uses the single-channel PNG. The nominal black level is zero. White is `2**N - 1`. No ISP, per-photo auto-levels, black subtraction or white balance are inserted. Sony values are clipped to 14 bits.

| Source | N | CFA |
|---|---:|---|
| PASCAL RAW | 12 | RGGB |
| Nikon, Sony | 14 | RGGB |
| RAOD | 24 | RGGB |
| Zurich | 10 | RGBG |

Let `u = x / (2**N - 1)` and `v = log(float32(x) + 1) / log(float32(2**N))`. The gain is one. For each sensor site, compute `floor(z * (2**bits - 1))` using these maps.

| Mode | z |
|---|---|
| `linear` | u |
| `log` | v |
| `gamma1` | u raised to one learned exponent |
| `gamma2` | u raised to a learned day/night exponent |
| `gamma5` | u raised to a learned exponent for the source sensor |
| `loggamma` | v raised to one learned exponent |
| `rggb` | gamma1 with all four output planes retained |
| `challenge` | baseline log + gamma or [custom thresholds](README.md#choose-a-quantizer) |

Learned exponents start at 1, use ReLU and propagate gradients through floor by a straight-through estimator. In the three-channel representation green is the floor of the average of the two integer green codes. Divide RGB by the largest target code. For memory efficiency the loader selects nearest-neighbor samples from each aligned CFA plane before applying the pointwise map. This selects exactly the sites used by quantizing first and resizing the resulting RGB image. In challenge mode an integer-indexed lookup table fixes the bins independently of GPU logarithm and power implementations.

## Frozen challenge calibration

The paper learns gamma with the detector. The default challenge baseline uses a fixed exponent. Our separate calibration uses the original public training mosaics only. For each of the 24,864 images, give its pixels equal mass totaling one per image. With native depth N and code x, find the smallest value m of `log2(1 + x) / N` whose cumulative mass reaches 12,432. Set the shared exponent to `float32(log(0.5) / log(m))`. Thus the median transformed sensor value reaches half scale before floor. The [calibration record](rawdet7/calibration.json) preserves the training annotation digest, mosaic counts and seven weighted percentiles. The measured training median was 0.47973864983135156 (24-bit code 2923). The resulting provisional exponent is 0.9436815977096558. There is no model fit, label use, or held-out calibration.

The supplied `rawdet7/lut.json` records the first native sensor code mapping to each output code or higher, plus the SHA-256 digest of every expanded uint8 table. This represents all codes losslessly and avoids platform-dependent bin changes. `python -m rawdet7 lut --gamma-file gamma.json` verifies the expanded tables and reports differences from your local CPU implementation. To recompute the transition lists with your installed Torch, run `python build_lut.py --gamma-file gamma.json --out local-lut.json`. Keep the official file in place for challenge comparisons.

## Reproduction limits and deliberate choices

- The stock MMDetection models are Faster R-CNN (`frcnn`), PAA (`paa`) and RetinaNet (`retina`), all with ResNet-50 FPN. Each backbone receives ImageNet-1K V1 tensors with a strict load after removing the two classification-layer tensors. For the four-plane ablation, half the pretrained green kernel is assigned to each green channel. The paper does not specify this initialization.
- The [published recipe](https://openreview.net/pdf?id=UHTJrsYieo) and [repository scheduler](https://github.com/Mishalfatima/RawDet-7/blob/1e025fdfcb4e8d537ea64abdf91a3dcd652c5e8d/configs/_base_/schedules/schedule_1x.py) differ. We follow the paper's 140 epochs, batch size 16, Nesterov, warmup and multistep LR, with milestones from the repository's earlier schedule. The active upstream schedule uses cosine decay and a different warmup. Per-model repo LRs also differ. This is a declared reimplementation. Exact recovery of the original runs would require the original resolved configurations and trained checkpoints.
- For `gdino`, we specify [MM-Grounding-DINO Swin-T, O365 + GoldG](https://github.com/open-mmlab/mmdetection/tree/v3.3.0/configs/mm_grounding_dino), checkpoint SHA-256 `4ea751cecb6741437290a1352a1561af365084672ffea1b2115070b07bcce134`, BERT revision `86b5e0934494bd15c9632b12f734a8a67f723594`. The exact pretraining variant is unspecified in the paper. We use the ordered seven class names as custom entities, Pillow bilinear sRGB resizing with a short edge of 800 and a long-edge cap of 1333, and a 100-detection cap. Only the gamma parameter trains in calibrated comparisons. We use AdamW without decay at 1e-5 for 50 epochs. The optimizer is a reimplementation choice. `srgb` uses the image directly. For the paper's extra `srgb-gamma` and `srgb-loggamma` rows, the mapping is applied to RGB values without a second ADC floor.
- Use measured validation AP from the current run. No published RAWDet-7 validation row gives the separate held-out sRGB denominator.
