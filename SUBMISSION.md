# Submit a RAWDet-7 entry

Each submission pairs two private files. The automatic leaderboard scorer reads `predictions.zip` and compares its detections with the organizers' private labels. The organizers can select any submission for a later rerun using the matching `reproduction.zip`. You can use PyTorch, ONNX or another framework.

Check the [team dashboard](https://l2s-workshop.github.io/cvpr2027/team-registration.html?mode=login) for availability and see the [rules](https://l2s-workshop.github.io/cvpr2027/#rules) and [deadlines](https://l2s-workshop.github.io/cvpr2027/#dates).

## 1. Register your team

1. On [Create account](https://l2s-workshop.github.io/cvpr2027/team-registration.html), enter your team name, primary contact email and each member's full name, email and affiliation. Include the primary contact. Choose a password of 12 to 128 characters. Confirm your team membership and accept the challenge rules.
2. Keep the workshop tab open. Follow the link in your verification email and select **Complete verification**. Return to the workshop tab, select **I have verified my email**, check the roster and select **Register team**.
3. Save the permanent ID displayed on your dashboard. IDs use `L2S-` followed by a number, assigned in order of completed registrations. [Sign in](https://l2s-workshop.github.io/cvpr2027/team-registration.html?mode=login) with the primary address and password to manage the team.

## 2. Request the unlabeled images

The **primary contact** should open the [L2S private test images](https://huggingface.co/datasets/shashankskagnihotri/l2s-private-test-images) using a Hugging Face account with the same verified email as the team registration. Enter the exact team ID and agree to keep the images within your registered team. Organizers manually review requests against completed registrations.

After approval, sign in with the approved account using the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). The command downloads **115 RAW archives (114.24 GiB)** and five small files. Use a separate `--include` for every pattern and filename. Bare filenames can cause the CLI to ignore the archive pattern.

```bash
hf auth login
hf download shashankskagnihotri/l2s-private-test-images \
  --repo-type dataset --local-dir l2s-inputs \
  --include 'raw/*' --include raw_index.json --include raw.sha256 \
  --include read_raw.py --include codec.py --include lut.json
```

If you previously got only the index, checksums and reader, rerun the corrected command in the same directory. You can keep the files you already downloaded. Look for `l2s-inputs/raw/part-0000.tar` through `part-0114.tar`. The reader streams the mosaics directly from these archives. No extraction is needed.

Verify the full download from the parent directory. Skip the first line if you already installed the [starter environment](README.md#set-up-python-311).

```bash
python -m pip install numpy zstandard==0.25.0
python -B l2s-inputs/read_raw.py l2s-inputs
```

The last line should read `Verified 7313 RAW mosaics in 115 archives.`

Keep these images within your registered team. Train and tune only on development data. Never match test scenes to other releases, search for annotations, encode test answers in your model or calibrate on the test set. **Sharing test information between depths results in disqualification.**

## 3. Local inference

The reader exposes `(image_id, mosaic, native_bits)` in ID order, with unsigned native RGGB sensor values. Use the supplied bit depth for each mosaic. File dtype and image maxima do not determine the sensor range. One 2×2 cell yields one RGB pixel. Boxes use this half-width, half-height RGB grid.

Apply the [baseline or your own quantizer](README.md#choose-a-quantizer) before detection. At each depth, the detector may use only the corresponding quantized RGB image. Never run detection on full-precision mosaics. Keep preprocessing, features, outputs and state separate across the three runs. Similar predictions may prompt a reproducibility review.

For a [trained starter](README.md#train-and-validate), run the following from the repository root. The default device is CUDA. Add `--device cpu` for CPU inference. Repeat the command with the same checkpoint and directory to resume.

```bash
set -e
for b in 4 6 8; do
  python predict.py --raw-root l2s-inputs --bits "$b" \
    --checkpoint "runs/train-$b/latest.pt" --out "runs/predict-$b"
done
```

To use the optional precomputed log + gamma baseline instead, [download the 174 PNG archives and reader](https://huggingface.co/datasets/shashankskagnihotri/l2s-private-test-images#optional-baseline-images). Omit `--raw-root` and set `PYTHONPATH="$PWD/l2s-inputs"`. Do not requantize these RGB PNGs. The baseline uses 8-bit containers holding integer values from 0 to 15, 63 or 255.

### Your own detector

Write three UTF-8 files named `4.jsonl`, `6.jsonl` and `8.jsonl` in a `predictions/` directory. Each file needs exactly one JSON object per image ID from 1 through 7,313. These two examples illustrate the format.

```jsonl
{"image_id":1,"detections":[{"image_id":1,"category_id":3,"score":0.86,"bbox":[20,14,73,55]}]}
{"image_id":2,"detections":[]}
```

- Each detection repeats its row's integer `image_id`. Use a numeric confidence in [0, 1] and integer `category_id` from the table.
- `bbox` is `[left, top, width, height]` in the RGB grid's original pixel coordinates. Use finite values, positive width and height, and keep boxes entirely inside the frame. The scorer checks the actual image dimensions.
- Include at most 700 detections per image. Keep the line length, including the newline, within 256 KiB and each file within 1 GiB.

| Category ID | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Class | car | truck | tram | person | bicycle | motorcycle | bus |

## 4. Package the exact run

Use Python 3.11 or later. Pick one of the following options and choose a new output directory for each submission. Both commands validate all 21,939 rows, print the two SHA-256 checksums and save them in `SHA256SUMS` beside the ZIPs. They do not upload files.

### Starter runs

If you followed the training and inference commands in this kit, use this command.

```bash
python submit.py --runs runs --out entries/v1
```

For 4 bits, the packer reads `runs/train-4/latest.pt`, `runs/train-4/run.json`, `runs/predict-4/4.jsonl` and `runs/predict-4/run.json`. It reads the corresponding files for 6 and 8 bits. It checks the inference source and checkpoint hashes against that prediction run. Package before resuming training or changing the code. The checkpoint includes the quantizer and resolved training settings. The archive also includes the starter source, run records, dependencies and generated replay commands.

Use the custom option if you added modules outside the starter, need extra dependencies, changed the paths or used other checkpoint names.

### Custom snapshot

Create a clean `snapshot/` directory with the files below. Include all files each run requires under the appropriate depth. Use actual files, with no symbolic links or nested ZIPs.

```text
snapshot/
  code/               training and inference source, including preprocessing and postprocessing
  config/             resolved settings, class mappings, quantizer or learned thresholds
  models/
    4/                weights or checkpoint files for the 4-bit detector
    6/                weights or checkpoint files for the 6-bit detector
    8/                weights or checkpoint files for the 8-bit detector
  requirements.txt    exact dependency versions or installation instructions for your stack
  REPRODUCE.md        environment, seeds, input format and commands for each depth
```

Give self-contained commands from the unpacked directory to regenerate `4.jsonl`, `6.jsonl` and `8.jsonl` using the approved test inputs. State how to supply the input path, which hardware and software versions you used and any expected numerical differences. Freeze the code and all model files at the revision that produced these predictions. A link to a changing branch or checkpoint cannot reproduce that version.

```bash
python submit.py --predictions predictions --reproduction snapshot --out entries/v1
```

### Check the pair

On Linux, run `(cd entries/v1 && sha256sum -c SHA256SUMS)` from the repository root. Both ZIPs should report `OK`. Keep `SHA256SUMS` locally and upload only the ZIPs.

- `entries/v1/predictions.zip` contains exactly three JSONL files at the root and must fit in 3 GiB. You can also run `python prediction_zip.py --predictions predictions --out predictions.zip` to validate predictions alone.
- `entries/v1/reproduction.zip` begins with the uncompressed `predictions.sha256` for the matching prediction archive. Its `manifest.json` identifies that same checksum, the files for each detector and the byte count and SHA-256 of each payload file. **Use `submit.py` even for custom methods.** Repacking either ZIP can invalidate this pairing.
- Inspect the files before sharing. Leave out images, annotations, credentials, personal information, caches and unrelated data. Check model metadata as well as text files. Automatic filename checks cannot detect every secret.
- Keep the original ZIPs, links and both checksums together with the receipt. For a requested rerun, use the exact submitted version for that receipt, even if a newer entry scores higher.

## 5. Submit through your team dashboard

1. Follow the [Google Drive upload and sharing checklist](README.md#upload-and-share-on-google-drive). Upload `predictions.zip` and `reproduction.zip` to a registered team member's **My Drive**. Keep both files **Restricted**. Share each file privately with the organizer email shown on the dashboard as a **Viewer** with downloading and copying enabled. Leave both files unchanged and accessible through scoring and final reproducibility checks.
2. Open **Submit predictions and code** on [your dashboard](https://l2s-workshop.github.io/cvpr2027/team-registration.html?mode=login). Under each filename, paste its own Drive file link or file ID. Paste both lines of `entries/v1/SHA256SUMS` into either checksum field. The dashboard fills both fields by filename. Clear both fields before switching to a different pair. To fill one field, enter the ZIP's 64-character hash or paste its full checksum line from `submit.py`. Describe your method, training data, pretrained weights and computing resources using the [field guide](README.md#submit-on-the-team-dashboard). Keep contact details, credentials and internal paths out of the descriptions.
3. If there is anything you want the organizers to know about this entry, add a **Private comment for organizers** (optional, up to 1,000 characters). It stays off the leaderboard and does not change scoring or review.
4. Select **Submit entry** once for the pair. Use **Refresh entries** to confirm the receipt and follow the automatic scoring process. The primary contact receives an email when scoring finishes. Wait for scoring or rejection before submitting another entry or freezing your final choice.

**Each team gets five submissions in any rolling 30 days.** A distinct receipt counts immediately, including a file later rejected. Drafts and duplicate attempts with the same prediction checksum do not consume additional slots. Each slot reopens exactly 30 days after its receipt. The dashboard shows remaining slots and the next release time.

**If submission is interrupted**, wait for the dashboard to check for a receipt. It can retry once. Select **Refresh entries** and compare the two checksums in your history with `SHA256SUMS`. If both match, your entry was received. If only the predictions checksum matches, contact the organizers before taking further action. If access still fails, save your draft before signing out, sign back in and check your history before trying again.

If Drive access fails after a receipt, fix the permissions and [contact the organizers](mailto:shashank.agnihotri@uni-mannheim.de) with your team ID, receipt time and both checksums. Uploading the same predictions to a new link or changing only the reproduction file cannot trigger another evaluation.

## 6. Freeze your final entry and submit a Challenge Extended Abstract

The [development leaderboard](https://l2s-workshop.github.io/cvpr2027/#leaderboard) shows each team's best score, team ID, name, method, training data and pretrained weights. Rosters and contact details stay private. Allow time for scoring before the deadline. On the dashboard, select **Freeze this entry** for the scored entry you want us to rank. This choice is permanent and ends further submissions.

Submit a four-page [Challenge Extended Abstract](https://l2s-workshop.github.io/cvpr2027/#abstracts) on OpenReview describing the frozen entry. Use the [CVPR 2027 paper format](https://cvpr.thecvf.com/Conferences/2027/AuthorGuidelines), list all authors and include your exact team ID and registered team name in the abstract.

## What to keep for reproducibility checks

Retain the following for **each submission** and provide it privately to the organizers on request.

- Exact inference code, including preprocessing and postprocessing, configurations and model checkpoints for each depth.
- Training code, logs, settings, dataset versions and pretrained weight versions.
- Software environment and dependency versions, random seeds and commands to reproduce training and run each depth independently.
- The submitted `predictions.zip` and `reproduction.zip`, their SHA-256 checksums and the dashboard receipt.

## Ranking

Compute COCO bounding-box AP at IoU 0.50 to 0.95 in increments of 0.05, independently for each depth. Let R be the fixed positive sRGB reference AP on those same scenes. For each b in {4,6,8}, g_b = 1 − AP_b/R and q_b = max(AP_b/R, 0.000001). Report the three APs and gaps. Higher L2S scores are better.

    L2S = 600 / (3/q_4 + 2/q_6 + 1/q_8)

A model matching the reference at every depth scores 100. Paper results on public validation cannot be substituted for the challenge reference.
