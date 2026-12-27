# RAWDet-7 · Learning to Sense 2.0

Train on the public RAW mosaics, evaluate on public validation images and package detections for the RAWDet-7 challenge at CVPR 2027. The challenge uses **4, 6 and 8 bits** with a single frozen log + gamma transform. The paper experiments that learn gamma are separate baselines.

- [Dataset](https://huggingface.co/datasets/shashankskagnihotri/RawDet-7) · [Paper](https://openreview.net/pdf?id=UHTJrsYieo) · [Authors' code](https://github.com/Mishalfatima/RawDet-7/tree/1e025fdfcb4e8d537ea64abdf91a3dcd652c5e8d)
- [Benchmark notes](BENCHMARKS.md) · [Submission guide](SUBMISSION.md)

**Team registration and prediction submissions are open.** [Register a team](https://l2s-workshop.github.io/cvpr2027/team-registration.html) · [Sign in to submit](https://l2s-workshop.github.io/cvpr2027/team-registration.html?mode=login) · [Rules](https://l2s-workshop.github.io/cvpr2027/#rules) · [Deadlines](https://l2s-workshop.github.io/cvpr2027/#dates) · [Leaderboard](https://l2s-workshop.github.io/cvpr2027/#leaderboard)

**Already have `predictions.zip`?** [Upload and share on Google Drive](#upload-and-share-on-google-drive), then [submit the file link and checksum](#submit-on-the-team-dashboard). Uploading a file to Drive alone does not start evaluation.

**Getting started?** [Download the public data](#get-the-public-data) · [Train and validate](#train-and-validate) · [Get the challenge inputs](#challenge-inputs-and-predictions) · [Pack your predictions](#pack-your-predictions)

The provisional challenge exponent 0.9436815977096558 maps the image-weighted median of public training log intensities to 0.5. We have no released jointly trained exponent from the paper.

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
  --revision 8146969abb267a066b306b17628b67196f481f59 --local-dir RawDet-7-hub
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

## Challenge inputs and predictions

1. The primary contact [creates a team account](https://l2s-workshop.github.io/cvpr2027/team-registration.html) with an email and password, lists all members, accepts the [rules](https://l2s-workshop.github.io/cvpr2027/#rules) and verifies the email. Confirm the roster and select **Register team**. Save the permanent team ID for all three bit depths.
2. The primary contact [requests the unlabeled challenge images](https://huggingface.co/datasets/shashankskagnihotri/l2s-private-test-images) with that ID and the same verified email. Organizers review each request. Keep the images within your registered team.
3. [Generate predictions](SUBMISSION.md#3-generate-predictions) for all 7,313 scenes at each depth. Use the test images for inference only. Run each depth independently. **Transferring test images, features or predictions between bit depths results in disqualification.**

### Pack your predictions

From the repository root, choose the command that matches your files. Both commands use the same local packer and print the next steps. If you already ran `prediction_zip.py` in the [submission guide](SUBMISSION.md), use that ZIP and its checksum.

**Starter model** with the output directories from the [inference instructions](SUBMISSION.md#3-generate-predictions)

```bash
python submit.py --four runs/predict-4/4.jsonl \
  --six runs/predict-6/6.jsonl --eight runs/predict-8/8.jsonl \
  --out predictions.zip
```

**Your own detector** with [prediction files](SUBMISSION.md#your-own-detector) named `predictions/4.jsonl`, `predictions/6.jsonl` and `predictions/8.jsonl`

```bash
python submit.py --predictions predictions --out predictions.zip
```

The packer checks 21,939 records, including images with no detections. It creates one ZIP of at most 3 GiB with only the three JSONL files at the root. It refuses to overwrite an existing ZIP. **Save the 64 characters printed between `SHA-256` and the filename.** Keep the original ZIP intact. Recompressing it can change the checksum and archive layout.

If you lost the checksum, read it again from the exact file you uploaded without repacking it.

```bash
python -c "from prediction_zip import sha; print(sha('predictions.zip'))"
```

### Upload and share on Google Drive

Open the [team dashboard](https://l2s-workshop.github.io/cvpr2027/team-registration.html?mode=login) and [Google Drive](https://drive.google.com/drive/my-drive) in separate tabs. Use a desktop browser. You do not need a Google API key or any extra software.

1. **Copy the organizer email** shown under **RAWDet-7 entries → Submit predictions** on the dashboard. Use that exact address for Drive access. The workshop contact address is for questions.
2. **Check the Drive account.** Click your Google profile picture. The email must match the primary contact or another member on your registered roster. Use that account's **My Drive**. Files in a shared drive lack the individual owner the evaluator checks.
3. **Upload the ZIP.** In a private, unshared folder in My Drive, select **New → File upload** and choose `predictions.zip`. Wait for the upload to finish. Use a separate private folder for each attempt so a new upload cannot replace an earlier entry.
4. **Share only the ZIP.** Right-click the uploaded file and select **Share**. Set **General access** to **Restricted**. Add the organizer email from step 1 and select **Viewer**. Clear **Notify people** to skip the extra email, then click **Share** or **Send**.
5. **Allow copying.** Reopen **Share** and click **Settings** (the gear). Under the download, copy and print permissions, keep the option for viewers and commenters checked. This lets the evaluator save a private copy without Editor access.
6. **Verify access.** Return to **Share** and compare the settings with the table below. Click **Copy link** on the ZIP itself. Leave the file unchanged and accessible until scoring finishes.

| Check in Drive | Correct setting |
|---|---|
| File | The original `predictions.zip` file, never a folder or shortcut |
| Owner | One registered team member whose Drive email matches the roster |
| Organizer email from the dashboard | **Viewer** on the ZIP only |
| General access | **Restricted**. Do not select **Anyone with the link** |
| Viewer permissions | Downloading and copying allowed |

If a work or school account blocks external sharing or copying, use another registered member's account that permits both. Keep the file restricted. See Google Drive Help for [file uploads](https://support.google.com/drive/answer/2424368?hl=en) and [sharing settings](https://support.google.com/drive/answer/2494822?hl=en).

### Submit on the team dashboard

Return to **Submit predictions** on the [dashboard](https://l2s-workshop.github.io/cvpr2027/team-registration.html?mode=login). The **?** beside each field opens an example. Use the details of your own run.

| Field | What to enter |
|---|---|
| Google Drive file link or ID | Paste the copied file link, or just the ID between `/d/` and `/view` in `https://drive.google.com/file/d/FILE_ID/view`. |
| SHA-256 checksum | Paste all 64 characters from the packer for this exact ZIP. Omit the label and filename. |
| Method | Name the detector and your main change in up to 160 characters. |
| Training data | List datasets, versions and splits, including external or synthetic data. |
| Pretrained weights | Give the checkpoint source, version and pretraining dataset. Enter `None` if you trained from scratch. |
| Computing resources | Give hardware type, count and approximate training and inference times. Specify per-depth or total time. |

The last three fields allow 400 characters each. **Public** leaderboard entries include team ID, team name, scores, method, training data and pretrained weights. Omit personal details, credentials and internal paths. Only organizers see your computing resources, roster and contact details.

**Check the link and permissions before selecting Submit predictions.** Each team has five submissions in any rolling 30 days. A receipt uses one slot immediately, even if the file is later rejected. Drafts and duplicate attempts with the same checksum use no additional slot.

- Select **Submit predictions**, then **Refresh entries** to confirm the receipt. The queue checks for new entries every five minutes. The primary contact receives the results by email. Wait for scoring or rejection before submitting again.
- **If sharing fails**, correct the file permissions. If a receipt already exists, [contact the challenge organizers](mailto:shashank.agnihotri@uni-mannheim.de) with your team ID, receipt time and SHA-256. Moving the same ZIP to another link cannot start a second evaluation. Keep prediction links out of public issues.
- **Before the [deadline](https://l2s-workshop.github.io/cvpr2027/#dates)**, choose one scored entry and select **Freeze this entry**. This permanently ends submissions. [Submit a four-page Challenge Extended Abstract](https://l2s-workshop.github.io/cvpr2027/#abstracts) in the [CVPR 2027 paper format](https://cvpr.thecvf.com/Conferences/2027/AuthorGuidelines) with the team ID and registered team name in the abstract. Keep the ZIP, checksum, code, configurations, checkpoints and [reproduction records](SUBMISSION.md#what-to-keep-for-reproducibility-checks) for each entry.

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
done
```

Training defaults to one device, batch size 16, 140 epochs, seed 42, SGD with Nesterov momentum 0.9 and weight decay 0.001. The LR ramps from 0.001 to 0.0025 over 1,000 steps, then decays tenfold at epochs 88 and 120. The short-edge choice ranges from 480 to 800 in increments of 32 with a 1,333-pixel long-edge cap. Validation uses 800. No horizontal flips. Set `--device`, `--workers`, `--batch`, `--epochs` or `--seed` explicitly when needed. Use a new run directory for changed settings.

Rerunning the same command resumes the last completed epoch. Each epoch uses a seed derived from its index for the model, shuffle and worker RNG streams. Checkpoints include the model, quantizer, optimizer, resolved configuration and completed epoch. The schedule follows the epoch and iteration index. An interrupted epoch is replayed. A specific `--resume FILE` takes precedence. Keep `previous.pt` for recovery. Bitwise reproducibility across environments is not guaranteed.

The validation directory includes a resumable `predictions.jsonl`, `detections.json` in original annotation coordinates, `coverage.json`, `run.json` and `metrics.json`. Scores use pycocotools bbox AP over ten IoUs from 0.50 through 0.95. All expected image IDs, including empty detections, must be present. Keep the extracted image tree immutable when resuming.

With trained checkpoints for all three depths and approved access, [generate challenge predictions](SUBMISSION.md#3-generate-predictions). The public validation outputs use a different image set.

## Implement a detector

1. Replace `starter(pretrained)` in [models.py](rawdet7/models.py) with a factory returning a PyTorch module. Build exactly the same architecture for initialization and checkpoint restoration. The default transform already skips the detector's internal resize.
2. Training calls `model(images, targets)` with a list of CHW float32 RGB tensors in [0, 1] and per-image dictionaries. Boxes are `N x 4` float32 absolute `xyxy` in the resized image. Labels are int64 IDs 1 through 7. Return a dictionary of scalar losses.
3. Evaluation calls `model(images)`. Return one dictionary per image with `boxes`, `scores` and `labels` on the same grid. Emit empty tensors with shapes `(0,4)`, `(0,)`, `(0,)` when appropriate.
4. For optional local ONNX export, [ExportAdapter](rawdet7/submission.py) resizes a native image with nearest-neighbor sampling and maps predicted boxes back. Adapt it if your detector handles geometry internally. Use standard ONNX operators, one dynamic float32 RGB input of shape `1 x 3 x H x W` and one float32 output of shape `N x 6`. Each row is `x1 y1 x2 y2 score category_id` in original input pixels. Validate the exported model on public validation images. Shape checking alone cannot establish prediction parity.

| ID | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Label | car | truck | tram | person | bicycle | motorcycle | bus |

## Optional local ONNX evaluation

You can export the starter and run ONNX Runtime over the entire public validation set. Compare the resulting metrics with your PyTorch validation metrics. The legacy `python -m rawdet7 package` command bundles models for local use only. Challenge entries contain predictions.

```bash
set -e
for b in 4 6 8; do
  python -m rawdet7 export --data "$DATA" --checkpoint "runs/train-$b/latest.pt" \
    --out "runs/models/$b.onnx"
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
