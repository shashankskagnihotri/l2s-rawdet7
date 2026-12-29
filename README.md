# RAWDet-7 · Learning to Sense 2.0

Train and validate on public RAW mosaics. For the **4-, 6- and 8-bit** challenge, choose a pointwise RAW quantizer. Log + gamma is the default. Run test inference independently at each depth. The leaderboard automatically scores your predictions against private labels. Organizers may rerun any submitted version using its code and weights.

- [Dataset](https://huggingface.co/datasets/shashankskagnihotri/RawDet-7) · [Paper](https://openreview.net/pdf?id=UHTJrsYieo) · [Authors' code](https://github.com/Mishalfatima/RawDet-7/tree/1e025fdfcb4e8d537ea64abdf91a3dcd652c5e8d)
- [Benchmark notes](BENCHMARKS.md) · [Submission guide](SUBMISSION.md)

[Register a team](https://l2s-workshop.github.io/cvpr2027/team-registration.html) · [Team dashboard](https://l2s-workshop.github.io/cvpr2027/team-registration.html?mode=login) · [Rules](https://l2s-workshop.github.io/cvpr2027/#rules) · [Deadlines](https://l2s-workshop.github.io/cvpr2027/#dates) · [Leaderboard](https://l2s-workshop.github.io/cvpr2027/#leaderboard)

**One entry has two files.** Submit `predictions.zip` for scoring and `reproduction.zip` for later checks. The [team dashboard](https://l2s-workshop.github.io/cvpr2027/team-registration.html?mode=login) shows current availability.

[Set up Python](#set-up-python-311) · [Download public data](#get-the-public-data) · [Choose a quantizer](#choose-a-quantizer) · [Train and validate](#train-and-validate) · [Pack your submission](#pack-your-submission) · [Upload both ZIPs](#upload-and-share-on-google-drive)

## Set up Python 3.11

Run the commands from the repository root on Linux. Choose **one** option. The starter uses Python 3.11 and the public data extractor needs at least 3.11.4.

**Conda** installs Python in a new environment, even if your system has a different Python version.

```bash
conda create -n l2s python=3.11 pip -y &&
conda activate l2s &&
python -m pip install -r requirements.txt
```

If Bash asks you to initialize Conda, run `source "$(conda info --base)/etc/profile.d/conda.sh"` in that shell, then retry from `conda activate l2s`.

**venv** uses an existing Python 3.11 installation. If `python3.11 --version` fails, use the Conda option above.

```bash
python3.11 -m venv .venv &&
source .venv/bin/activate &&
python -m pip install -r requirements.txt
```

Check the installation with `python --version` and `python -m pip check`. In a new shell, reactivate your environment with `conda activate l2s` or `source .venv/bin/activate`.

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
  --revision 9d0dbb8a38b7dc6333e10a4d67266e5768141a29 --local-dir RawDet-7-hub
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

## Challenge inputs and local inference

1. The primary contact [creates a team account](https://l2s-workshop.github.io/cvpr2027/team-registration.html) with an email and password, lists all members, accepts the [rules](https://l2s-workshop.github.io/cvpr2027/#rules) and verifies the email. Confirm the roster and select **Register team**. Save the permanent team ID for all three bit depths.
2. The primary contact [requests the unlabeled challenge images](https://huggingface.co/datasets/shashankskagnihotri/l2s-private-test-images) with that ID and the same verified email. Organizers review each request. Keep the images within your registered team.
3. [Download and verify the native RAW inputs](SUBMISSION.md#2-request-the-unlabeled-images) for local inference only. The optional baseline PNGs already include log + gamma and quantization. Use separate runs at each depth. Never transfer test information across depths.

The public training loader uses sensor specifications in [data.py](rawdet7/data.py). The test reader returns the native depth with each anonymized mosaic. Always use that value. A storage dtype or observed image maximum cannot determine a sensor's full range.

## Choose a quantizer

Omit `--quantizer` to use the [official baseline bins](rawdet7/lut.json). The log + gamma curve uses native code x, native bit depth n and target depth b.

```text
floor((2**b - 1) * (log2(1 + x) / n)**0.9436815977096558)
```

The supplied integer boundaries define the exact baseline. Recomputing the curve in a different floating-point precision can move a boundary by one or more sensor codes. For example, 24-bit code 1,615,019 maps to 13 at 4 bits. Use the supplied tables to reproduce the organizer's results.

The exponent comes from public training statistics. The paper's learned gamma experiments are separate. See [calibration](BENCHMARKS.md#frozen-challenge-calibration).

To replace log + gamma, define an integer-valued nondecreasing function of a vector of sensor codes, native bit depth and target bit depth. You can learn its thresholds using public training data and then freeze them. This complete example uses uniform truncation.

```bash
python - <<'PYTHON'
from rawdet7.codec import export_quantizer

def truncate(x, n, b):
    return x >> (n - b)

export_quantizer(truncate, "uniform.json")
PYTHON
```

Use the same file with `--quantizer uniform.json` on **train**, **validate-onnx**, **compare** and **package**. **validate**, **export** and **predict.py** use the checkpoint's saved mapping. Choose new output paths for each configuration. The user function runs locally when exporting. Include the exact mapping and all custom preprocessing in your reproduction materials.

The [codec](rawdet7/codec.py) compiles all 12 combinations of native depth (10, 12, 14 or 24) and target depth (4, 6 or 8). The JSON has exactly one field, `first_code`, with keys such as `"12-4"`. Each array contains `2**b` nondecreasing integers, beginning at 0 and bounded by `2**n`. Entry k is the first native code mapped to level k or higher. Equal boundaries skip levels. The maximum JSON size is 64 KiB.

One table applies to every pixel and color at the same n and b. No per-image parameters, spatial operations, auxiliary outputs or detector code run before quantization. The starter quantizes each site of the aligned 2×2 Bayer cell and forms RGB as `(R, (G1 + G2) // 2, B)` in integer codes. The detector receives only that depth's RGB divided by 15, 63 or 255. Learned processing after this step can be part of the detector.

## Pack your submission

First [generate predictions](SUBMISSION.md#3-local-inference) for all 7,313 IDs at each depth. Choose one command below. Both use the Python standard library. Run from this repository's root and use a new output directory for each entry.

**Starter** with the training and inference folders shown in this guide

```bash
python submit.py --runs runs --out entries/v1
```

**Custom method** with your three [prediction files](SUBMISSION.md#your-own-detector) and a [prepared snapshot](SUBMISSION.md#custom-snapshot)

```bash
python submit.py --predictions predictions --reproduction snapshot --out entries/v1
```

| File in `entries/v1/` | Purpose |
|---|---|
| `predictions.zip` | Automated scoring of all 21,939 records. Only `4.jsonl`, `6.jsonl` and `8.jsonl` belong here. Maximum 3 GiB. |
| `reproduction.zip` | Replay of this exact entry. Includes source, checkpoints, settings, dependencies, commands and the associated prediction checksum. ONNX is optional. |
| `SHA256SUMS` | Local record of the two SHA-256 checksums. Upload only the two ZIPs. |

`submit.py` prints both checksums and saves them in `entries/v1/SHA256SUMS`. Keep all three files together. To verify both ZIPs on Linux, run the following from the repository root and check that both filenames report `OK`.

```bash
(cd entries/v1 && sha256sum -c SHA256SUMS)
```

For an older entry without `SHA256SUMS`, run `sha256sum entries/v1/*.zip` to recover its hashes without repacking.

Inspect both archives before sharing. Checkpoints may contain local paths or other metadata. Never include credentials, participant contact details, dataset images, annotations or private download links. See [the full packaging guide](SUBMISSION.md#4-package-the-exact-run).

### Upload and share on Google Drive

Open the [team dashboard](https://l2s-workshop.github.io/cvpr2027/team-registration.html?mode=login) and [Google Drive](https://drive.google.com/drive/my-drive) in separate tabs. Use a desktop browser. You do not need a Google API key or any extra software.

1. **Copy the organizer email** shown under **RAWDet-7 entries → Submit predictions and code** on the dashboard. Use that exact address for Drive access. The workshop contact address is for questions.
2. **Check the Drive account.** Click your Google profile picture. The email must match the primary contact or another member on your registered roster. Use that account's **My Drive**. Files in a shared drive lack the individual owner the evaluator checks.
3. **Upload both ZIPs.** In a private, unshared folder in My Drive, select **New → File upload** and choose `predictions.zip` and `reproduction.zip`. Wait for both uploads to finish. Use a separate private folder for each attempt so a new upload cannot replace an earlier entry.
4. **Share each ZIP separately.** For each uploaded file, right-click and select **Share**. Set **General access** to **Restricted**. Add the organizer email from step 1 and select **Viewer**. Clear **Notify people** to skip the extra email, then click **Share** or **Send**.
5. **Allow copying.** Reopen **Share** and click **Settings** (the gear). Under the download, copy and print permissions, keep the option for viewers and commenters checked. This lets the evaluator save a private copy without Editor access.
6. **Verify access.** Return to **Share** and compare the settings with the table below. Click **Copy link** on each ZIP itself. Leave both files unchanged and accessible through scoring and final reproducibility checks.

| Check in Drive | Correct setting |
|---|---|
| File | One direct file link per ZIP, never a folder or shortcut |
| Owner | One registered team member whose Drive email matches the roster |
| Organizer email from the dashboard | **Viewer** on each ZIP only |
| General access | **Restricted**. Do not select **Anyone with the link** |
| Viewer permissions | Downloading and copying allowed |

If a work or school account blocks external sharing or copying, use another registered member's account that permits both. Keep the file restricted. See Google Drive Help for [file uploads](https://support.google.com/drive/answer/2424368?hl=en) and [sharing settings](https://support.google.com/drive/answer/2494822?hl=en).

### Submit on the team dashboard

Return to **Submit predictions and code** on the [dashboard](https://l2s-workshop.github.io/cvpr2027/team-registration.html?mode=login). The **?** beside each field opens an example. Use the details of your own run.

| Field | What to enter |
|---|---|
| Google Drive file link or ID | Enter each link under its matching filename. The ID between `/d/` and `/view` in `https://drive.google.com/file/d/FILE_ID/view` also works. |
| SHA-256 checksum | Paste both lines of `SHA256SUMS` into either checksum field to fill both by filename. Clear both fields before switching to a different pair. For one ZIP, enter its 64-character hash or paste the full matching checksum line printed by `submit.py`. |
| Method | Name the detector and your main change in up to 160 characters. |
| Training data | List datasets, versions and splits, including external or synthetic data. |
| Pretrained weights | Give the checkpoint source, version and pretraining dataset. Enter `None` if you trained from scratch. |
| Computing resources | Give hardware type, count and approximate training and inference times. Specify per-depth or total time. |
| Private comment for organizers (optional) | Leave blank or give up to 1,000 characters of context for this entry. |

Training data, pretrained weights and computing resources allow 400 characters each. **Public** leaderboard entries include team ID, team name, scores, method, training data and pretrained weights. Omit personal details, credentials and internal paths. Drive links, checksums, computing resources, private comments, roster and contact details stay off the public leaderboard.

**Check both links, both hashes and both sets of permissions before selecting Submit entry.** Each team has five submissions in any rolling 30 days. A receipt uses one slot immediately, even if the file is later rejected. Drafts and repeat attempts with the same prediction checksum use no additional slot. A different reproduction ZIP alone cannot create a new entry.

- Select **Submit entry**, then **Refresh entries** to confirm the receipt. The automatic scorer evaluates the predictions against private labels. Entries flagged for review can take longer. The primary contact receives the results by email. Wait for scoring or rejection before submitting again.
- **If sharing fails**, correct the file permissions. If a receipt already exists, [contact the challenge organizers](mailto:shashank.agnihotri@uni-mannheim.de) with your team ID, receipt time and both checksums. Moving the same predictions to another link cannot start a second evaluation. Keep both links out of public issues.
- **Before the [deadline](https://l2s-workshop.github.io/cvpr2027/#dates)**, choose one scored entry and select **Freeze this entry**. This permanently ends submissions. [Submit a four-page Challenge Extended Abstract](https://l2s-workshop.github.io/cvpr2027/#abstracts) in the [CVPR 2027 paper format](https://cvpr.thecvf.com/Conferences/2027/AuthorGuidelines) with the team ID and registered team name in the abstract. Keep both ZIPs, both checksums, code, configurations, checkpoints and [reproduction records](SUBMISSION.md#what-to-keep-for-reproducibility-checks) for each entry.

## Train and validate

The exportable starter is Torchvision Faster R-CNN with a ResNet-50 FPN and ImageNet-1K V1 backbone. [Set up Python 3.11 with Conda or venv](#set-up-python-311), then [prepare the public data and set `DATA`](#get-the-public-data). An NVIDIA GPU with a CUDA 12.1 compatible driver is recommended for training.

The starter saves the integer bin boundaries with the model. Use the default mapping below or add `--quantizer PATH` to the training command. `--gamma` and `--gamma-file` remain available for local scalar experiments. For a submission with a custom mapping, export the matching thresholds and use the same JSON throughout.

```bash
set -e
for b in 4 6 8; do
  python -m rawdet7 train --data "$DATA" --bits "$b" \
    --out "runs/train-$b"
  python -m rawdet7 validate --data "$DATA" --checkpoint "runs/train-$b/latest.pt" \
    --out "runs/val-$b"
done
```

Training defaults to one device, batch size 16, 140 epochs, seed 42, SGD with Nesterov momentum 0.9 and weight decay 0.001. The LR ramps from 0.001 to 0.0025 over 1,000 steps, then decays tenfold at epochs 88 and 120. The short-edge choice ranges from 480 to 800 in increments of 32 with a 1,333-pixel long-edge cap. Validation uses 800. No horizontal flips. Set `--device`, `--workers`, `--batch`, `--epochs` or `--seed` explicitly when needed. Use a new run directory for changed settings.

Rerunning the same command resumes the last completed epoch. Each epoch uses a seed derived from its index for the model, shuffle and worker RNG streams. Checkpoints include the model, quantizer, optimizer, resolved configuration and completed epoch. The schedule follows the epoch and iteration index. An interrupted epoch is replayed. A specific `--resume FILE` takes precedence. Keep `previous.pt` for recovery. Bitwise reproducibility across environments is not guaranteed.

The validation directory includes a resumable `predictions.jsonl`, `detections.json` in original annotation coordinates, `coverage.json`, `run.json` and `metrics.json`. Scores use pycocotools bbox AP over ten IoUs from 0.50 through 0.95. All expected image IDs, including empty detections, must be present. Keep the extracted image tree immutable when resuming.

With trained checkpoints for all three depths and approved access, [run local inference](SUBMISSION.md#3-local-inference). The public validation outputs use a different image set.

## Implement a detector

1. Replace `starter(pretrained)` in [models.py](rawdet7/models.py) with a factory returning a PyTorch module. Build exactly the same architecture for initialization and checkpoint restoration. The default transform already skips the detector's internal resize.
2. Training calls `model(images, targets)` with a list of CHW float32 RGB tensors in [0, 1] and per-image dictionaries. Boxes are `N x 4` float32 absolute `xyxy` in the resized image. Labels are int64 IDs 1 through 7. Return a dictionary of scalar losses.
3. Evaluation calls `model(images)`. Return one dictionary per image with `boxes`, `scores` and `labels` on the same grid. Emit empty tensors with shapes `(0,4)`, `(0,)`, `(0,)` when appropriate.
4. For ONNX export, [ExportAdapter](rawdet7/submission.py) resizes a native image with nearest-neighbor sampling and maps predicted boxes back. Adapt it if your detector handles geometry internally. Use standard ONNX operators, one dynamic float32 RGB input of shape `1 x 3 x H x W` and one float32 output of shape `N x 6`. Each row is `x1 y1 x2 y2 score category_id` in original input pixels. Validate the exported model on public validation images. Shape checking alone cannot establish prediction parity.

| ID | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Label | car | truck | tram | person | bicycle | motorcycle | bus |

## Export and check ONNX models

ONNX is optional. The starter exporter writes one graph per depth with its quantizer settings. Compare ONNX Runtime and PyTorch metrics on the complete public validation split. Add `--quantizer PATH` to each `validate-onnx` command for custom mappings.

```bash
set -e
for b in 4 6 8; do
  python -m rawdet7 export --data "$DATA" --checkpoint "runs/train-$b/latest.pt" \
    --out "runs/models/$b.onnx"
  python -m rawdet7 validate-onnx --data "$DATA" --bits "$b" \
    --onnx "runs/models/$b.onnx" --out "runs/onnx-$b"
done
```

For local ONNX archiving, `python -m rawdet7 package --models runs/models --metadata metadata.json --out local-onnx.zip` bundles the graphs with their quantizer and four text fields (`method`, `training_data`, `pretrained`, `compute`). Add `--quantizer PATH` for custom bins. Dashboard submissions need no `metadata.json`. Use [submit.py](#pack-your-submission) with the actual inference model files and source.

With the [optional MMDetection dependencies](BENCHMARKS.md), compute the zero-shot sRGB reference and local L2S score. The comparison requires the same public validation IDs, annotation digest and quantizer settings across the three evaluations.

```bash
python -m rawdet7 zero-shot --data "$DATA" --bits 8 --mode srgb --out runs/gdino-srgb
python -m rawdet7 compare --reference runs/gdino-srgb \
  --runs runs/onnx-4 runs/onnx-6 runs/onnx-8
```

You can substitute `runs/val-4 runs/val-6 runs/val-8` for the ONNX directories. The local score is for model development. Leaderboard ranking uses the organizer's separate evaluation scenes.
