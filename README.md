# RAWDet-7 · Learning to Sense 2.0

Train on the public RAW mosaics, evaluate locally on all public validation images and export one detector per input depth. The challenge uses **4, 6 and 8 bits** with a single frozen log + gamma transform. The paper experiments that learn gamma are separate baselines.

- [Dataset](https://huggingface.co/datasets/shashankskagnihotri/RawDet-7) · [Paper](https://openreview.net/pdf?id=UHTJrsYieo) · [Authors' code](https://github.com/Mishalfatima/RawDet-7/tree/1e025fdfcb4e8d537ea64abdf91a3dcd652c5e8d)
- [Benchmark notes](BENCHMARKS.md) · [Submission guide](SUBMISSION.md)

[Workshop and challenge](https://shashankskagnihotri.github.io/l2s-cvpr-2027/). **Provisional protocol.** The released exponent 0.9436815977096558 maps the image-weighted median of public training log intensities to 0.5. We have no released jointly trained exponent from the paper. Entries are closed for now.

## Look up previous results

Run from the repository root with Python 3.11. This step uses only the standard library.

```bash
python -m rawdet7 results --model frcnn --method loggamma --train combined --val combined
python -m rawdet7 results --source table2 --input raw --format csv
python -m rawdet7 results --format json > history.json
```

The history includes the authors' detector summary files and Tables 2 and 4. A source is a record of what was reported. Some records refer to the same experiment. See [the provenance and differences](BENCHMARKS.md) before comparing numbers.

## Get the public data

Install 7-Zip (`7z` or `7zz`) and [the Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) separately from the training environment. The extraction script needs Python 3.11.4 or newer for secure tar extraction. Keep all 69 volumes together. Plan for about 717 GB of downloads plus 861 GB extracted. The official extractor also applies the path and label-file corrections supplied with that release.

```bash
hf download shashankskagnihotri/RawDet-7 --repo-type dataset \
  --revision 765b16fd2e8aa90b65f2ea04d52716fb2c17758a --local-dir RawDet-7-hub
python RawDet-7-hub/scripts/extract_rawdet7.py \
  --repo-root RawDet-7-hub --output-dir ./datasets

export DATA="$PWD/datasets/RawDet-7"
python -m rawdet7 audit --data "$DATA"
```

Use a new empty extraction destination. The loader needs `annotations_coco/{train,val}_combined.json`, `combined_raw` and `combined_sRGB`. The hub's public **test** split is the 7,688-image **validation** split used here. It contains labels. Challenge scoring uses separate scenes.

| Split | Image pairs | Boxes |
|---|---:|---:|
| Train | 24,864 | 201,602 |
| Validation | 7,688 | 49,566 |

The audit checks annotation identities, categories, confidence, geometry, split separation by sensor and stem, and nonempty RAW/sRGB files. It does not decode or hash every photo. The loader checks mosaic shape and range during use. The original annotation coordinates, including partly off-frame boxes, stay intact for COCO evaluation. Training clips to the visible image after scaling.

## Private evaluation

Use the public validation split for local evaluation. Submit three detectors, one per depth. The organizers evaluate them on the same held-out scenes with a separate offline runtime for each depth. Each detector receives only the RGB values at its assigned depth, normalized by 15, 63 or 255. The server applies the challenge transform before inference. Do not apply it a second time.

Test inputs and annotations are private. Do not train or tune on evaluation scenes, search for matching scenes, use stored predictions or pass information between detectors. See the [submission guide](SUBMISSION.md) for the file format and scoring rule.

## Train and validate

The exportable starter is Torchvision Faster R-CNN with a ResNet-50 FPN and ImageNet-1K V1 backbone. Install in a new Linux environment. An NVIDIA GPU with a CUDA 12.1 compatible driver is recommended for training.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The supplied `gamma.json` holds the provisional training-set calibration **0.9436815977096558** at 4, 6 and 8 bits. Run `python -m rawdet7 lut --gamma-file gamma.json` to reconstruct and verify every integer mapping. Use `--gamma VALUE` only for explicitly labeled local experiments. Changing the exponent changes the input distribution. A value of 1 gives ordinary log scaling.

```bash
set -e
for b in 4 6 8; do
  python -m rawdet7 train --data "$DATA" --bits "$b" --gamma-file gamma.json \
    --out "runs/train-$b"
  python -m rawdet7 validate --data "$DATA" --checkpoint "runs/train-$b/latest.pt" \
    --out "runs/val-$b"
  python -m rawdet7 export --data "$DATA" --checkpoint "runs/train-$b/latest.pt" \
    --out "runs/models/$b.onnx"
done
```

Training defaults to one device, batch size 16, 140 epochs, seed 42, SGD with Nesterov momentum 0.9 and weight decay 0.001. The LR ramps from 0.001 to 0.0025 over 1,000 steps, then decays tenfold at epochs 88 and 120. The short-edge choice ranges from 480 to 800 in increments of 32 with a 1,333-pixel long-edge cap. Validation uses 800. No horizontal flips. Set `--device`, `--workers`, `--batch`, `--epochs` or `--seed` explicitly when needed. Use a new run directory for changed settings.

Rerunning the same command resumes the last completed epoch. Each epoch uses a seed derived from its index for the model, shuffle and worker RNG streams. Checkpoints include the model, quantizer, optimizer, resolved configuration and completed epoch. The schedule follows the epoch and iteration index. An interrupted epoch is replayed. A specific `--resume FILE` takes precedence. Keep `previous.pt` for recovery. Bitwise reproducibility across environments is not guaranteed.

The validation directory includes a resumable `predictions.jsonl`, `detections.json` in original annotation coordinates, `coverage.json`, `run.json` and `metrics.json`. Scores use pycocotools bbox AP over ten IoUs from 0.50 through 0.95. All expected image IDs, including empty detections, must be present. Keep the extracted image tree immutable when resuming.

## Implement a detector

1. Replace `starter(pretrained)` in [models.py](rawdet7/models.py) with a factory returning a PyTorch module. Build exactly the same architecture for initialization and checkpoint restoration. The default transform already skips the detector's internal resize.
2. Training calls `model(images, targets)` with a list of CHW float32 RGB tensors in [0, 1] and per-image dictionaries. Boxes are `N x 4` float32 absolute `xyxy` in the resized image. Labels are int64 IDs 1 through 7. Return a dictionary of scalar losses.
3. Evaluation calls `model(images)`. Return one dictionary per image with `boxes`, `scores` and `labels` on the same grid. Emit empty tensors with shapes `(0,4)`, `(0,)`, `(0,)` when appropriate.
4. [ExportAdapter](rawdet7/submission.py) resizes a native image with nearest-neighbor sampling and maps predicted boxes back. Adapt it if your detector handles geometry internally. Use standard ONNX operators, one dynamic float32 RGB input of shape `1 x 3 x H x W` and one float32 output of shape `N x 6`. Each row is `x1 y1 x2 y2 score category_id` in original input pixels. Validate the exported model with real images before submitting. Shape checking alone cannot establish prediction parity.

| ID | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Label | car | truck | tram | person | bicycle | motorcycle | bus |

Write `metadata.json` with exactly four nonempty, printable strings named `method`, `training_data`, `pretrained` and `compute`. Declare all external data and weights.

```bash
python -m rawdet7 package --models runs/models --metadata metadata.json --out runs/entry.zip
```

The packager includes only those fields and the three ONNX files, even if the directory contains other artifacts. The server supplies one bit depth per model and only pixel values. The test image filenames, reference scores and labels are unnecessary for inference.

## Score the exported models locally

The optional command below runs ONNX Runtime over the entire public validation set. It uses the same normalized, native-size RGB input and output checks as server inference. Compare the resulting metrics with your PyTorch validation metrics.

```bash
for b in 4 6 8; do
  python -m rawdet7 validate-onnx --data "$DATA" --bits "$b" --gamma-file gamma.json \
    --onnx "runs/models/$b.onnx" --out "runs/onnx-$b"
done
```

With the [optional MMDetection dependencies](BENCHMARKS.md), compute the zero-shot sRGB reference and local L2S score. The comparison requires the same public validation IDs, annotation digest and calibrated challenge settings across the three evaluations.

```bash
python -m rawdet7 zero-shot --data "$DATA" --bits 8 --mode srgb --out runs/gdino-srgb
python -m rawdet7 compare --reference runs/gdino-srgb \
  --runs runs/onnx-4 runs/onnx-6 runs/onnx-8
```

You can substitute `runs/val-4 runs/val-6 runs/val-8` for the ONNX directories. The local score is for model development. Leaderboard ranking uses the organizer's separate evaluation scenes.
