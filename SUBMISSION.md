# Submit RAWDet-7 models

**Registration is open. Model submissions are paused.** This guide supersedes any email instructions to upload predictions. The dashboard will accept a single `models.zip` containing three ONNX detectors, a quantizer and method details.

Organizers generate all detections on the 7,313 evaluation scenes and score them against withheld annotations. See the [challenge rules](https://l2s-workshop.github.io/cvpr2027/#rules) and [deadlines](https://l2s-workshop.github.io/cvpr2027/#dates).

## 1. Register your team

1. On [Create account](https://l2s-workshop.github.io/cvpr2027/team-registration.html), enter your team name, primary contact email and each member's full name, email and affiliation. Include the primary contact. Choose a password of 12 to 128 characters. Confirm your team membership and accept the challenge rules.
2. Keep the workshop tab open. Follow the link in your verification email and select **Complete verification**. Return to the workshop tab, select **I have verified my email**, check the roster and select **Register team**.
3. Save the permanent ID displayed on your dashboard. IDs use `L2S-` followed by a number, assigned in order of completed registrations. [Sign in](https://l2s-workshop.github.io/cvpr2027/team-registration.html?mode=login) with the primary address and password to manage the team.

## 2. Request the unlabeled images

The **primary contact** should open the [L2S private test images](https://huggingface.co/datasets/shashankskagnihotri/l2s-private-test-images) using a Hugging Face account with the same verified email as the team registration. Enter the exact team ID and agree to keep the images within your registered team. Organizers manually review requests against completed registrations.

After approval, use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) with the approved account. The lossless RAW data occupy about 114.24 GiB. The download filter skips the optional prequantized PNGs.

```bash
hf auth login
hf download shashankskagnihotri/l2s-private-test-images \
  --repo-type dataset --local-dir l2s-inputs \
  --include 'raw/*' raw_index.json raw.sha256 read_raw.py
```

Keep these images within your registered team. Train and tune only on development data. Never match test scenes to other releases, search for annotations, encode test answers in your model or calibrate on the test set. **Cross-depth information transfer results in disqualification.**

## 3. Local inference

The reader exposes `(image_id, mosaic, native_bits)` in ID order, with unsigned native RGGB sensor values. Use the supplied bit depth for each mosaic. File dtype and image maxima do not determine the sensor range. One 2×2 cell yields one RGB pixel. Boxes use this half-width, half-height RGB grid.

For a [trained starter](README.md#train-and-validate), the following runs inference independently at each depth. Local inference is optional. It can resume using the same output directory and checkpoint.

```bash
set -e
for b in 4 6 8; do
  python predict.py --raw-root l2s-inputs --bits "$b" \
    --checkpoint "runs/train-$b/latest.pt" --out "runs/predict-$b"
done
```

To use the precomputed log + gamma baseline instead, download `4bit/*`, `6bit/*`, `8bit/*`, `images.json`, `shards.sha256` and `read_images.py`. Omit `--raw-root` and set `PYTHONPATH="$PWD/l2s-inputs"`. Do not requantize these RGB PNGs. The baseline uses 8-bit containers holding integer values from 0 to 15, 63 or 255.

### Your own detector

[Choose a quantizer](README.md#choose-a-quantizer) and [pack your models](README.md#pack-your-models). The organizer applies the tables before invoking any submitted model. The isolated CPU worker receives one ONNX detector and the RGB codes for its own depth. Neither a RAW mosaic nor a sample ID is a detector input.

- Use a single float32 tensor `[1, 3, H, W]` in RGB order with dynamic spatial dimensions and values in [0, 1]. Include resizing and all downstream preprocessing in the detector.
- Return one float32 tensor `[N, 6]` with up to 700 finite rows. Each row is `x1, y1, x2, y2, score, category_id` on the input RGB grid. Boxes must have positive area and stay inside the frame. Scores are in [0, 1]. Return shape `[0, 6]` for no detections.
- Use standard ONNX inference operators with self-contained weights. External tensors, custom operators and functions are unsupported. The runtime has no network access.
- Each CPU worker runs a single model with one inference thread. The worker and the organizer's preprocessing share 12 GiB of RAM. Allow up to 180 seconds for model loading, 180 seconds for any one frame and four hours in total for a group of up to 320 frames. The group limit includes loading and preprocessing.
- Keep the three depths independent. Retain the exact source, training manifests and checkpoints for organizer review. Similar predictions across depths may trigger a review.

| Category ID | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Class | car | truck | tram | person | bicycle | motorcycle | bus |

## 4. Submit through your team dashboard

1. When model submissions open, follow the [Google Drive upload and sharing checklist](README.md#upload-and-share-on-google-drive). Upload the original `models.zip` to a registered team member's **My Drive**. The owner email must match the roster. Keep general access **Restricted** and share only the file with the organizer address shown on the dashboard. Give the organizer **Viewer** access with downloading and copying enabled. Leave the file unchanged and accessible until scoring finishes.
2. In [your dashboard](https://l2s-workshop.github.io/cvpr2027/team-registration.html?mode=login), paste the Drive file link or file ID and the 64-character SHA-256 printed by the packer. Follow the [field guide](README.md#submit-on-the-team-dashboard) and copy the four values from your packaged `metadata.json` exactly. Keep contact details, credentials and internal paths out of these descriptions.
3. Select **Submit model bundle**. Use **Refresh entries** to check the status. The primary contact receives an email when scoring finishes. Wait until the current entry is scored or rejected before submitting another entry or freezing your final choice.

**Each team gets five submissions in any rolling 30 days.** A distinct receipt counts immediately, including a file later rejected. Drafts and duplicate attempts with the same ZIP digest do not consume additional slots. Each slot reopens exactly 30 days after its receipt. The dashboard shows remaining slots and the next release time.

If Drive access fails after you receive a receipt, fix the permissions and [contact the organizers](mailto:shashank.agnihotri@uni-mannheim.de) with your team ID, receipt time and SHA-256. Uploading the same ZIP to a different link cannot trigger a new evaluation.

## 5. Freeze your final entry and submit a Challenge Extended Abstract

The [development leaderboard](https://l2s-workshop.github.io/cvpr2027/#leaderboard) shows each team's best score, team ID, name, method, training data and pretrained weights. Rosters and contact details stay private. Allow time for scoring before the deadline. On the dashboard, select **Freeze this entry** for the scored entry you want us to rank. This choice is permanent and ends further submissions.

Submit a four-page [Challenge Extended Abstract](https://l2s-workshop.github.io/cvpr2027/#abstracts) on OpenReview describing the frozen entry. Use the [CVPR 2027 paper format](https://cvpr.thecvf.com/Conferences/2027/AuthorGuidelines), list all authors and include your exact team ID and registered team name in the abstract.

## What to keep for reproducibility checks

Retain the following for **each submission** and provide it privately to the organizers on request.

- Exact inference code, including preprocessing and postprocessing, configurations and model checkpoints for each depth.
- Training code, logs, settings, dataset versions and pretrained weight versions.
- Software environment and dependency versions, random seeds and commands to reproduce training and run each depth independently.
- The submitted `models.zip` and its SHA-256 checksum.

Keep the code, configurations, checkpoints and training records outside the ZIP.

## Ranking

Compute COCO bounding-box AP at IoU 0.50 to 0.95 in increments of 0.05, independently for each depth. Let R be the fixed positive sRGB reference AP on those same scenes. For each b in {4,6,8}, g_b = 1 − AP_b/R and q_b = max(AP_b/R, 0.000001). Report the three APs and gaps. Higher L2S scores are better.

    L2S = 600 / (3/q_4 + 2/q_6 + 1/q_8)

A model matching the reference at every depth scores 100. Paper results on public validation cannot be substituted for the challenge reference.
