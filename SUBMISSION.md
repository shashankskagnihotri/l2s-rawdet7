# Submit RAWDet-7 predictions

**Team registration and prediction submissions are open.** Each submission consists of one `predictions.zip` covering all three bit depths. The organizers score the detections against withheld annotations. See the [workshop deadlines](https://l2s-workshop.github.io/cvpr2027/#dates). Paper submissions will open soon on OpenReview.

Read the [Rules of the Challenge](https://l2s-workshop.github.io/cvpr2027/#rules) before entering. Use one team account for all three bit depths. If you have already packed your predictions, follow the [Google Drive upload and sharing checklist](README.md#upload-and-share-on-google-drive).

## 1. Register your team

1. On [Create account](https://l2s-workshop.github.io/cvpr2027/team-registration.html), enter your team name, primary contact email and each member's full name, email and affiliation. Include the primary contact. Choose a password of 12 to 128 characters. Confirm your team membership and accept the challenge rules.
2. Keep the workshop tab open. Follow the link in your verification email and select **Complete verification**. Return to the workshop tab, select **I have verified my email**, check the roster and select **Register team**.
3. Save the permanent ID displayed on your dashboard. IDs use `L2S-` followed by a number, assigned in order of completed registrations. [Sign in](https://l2s-workshop.github.io/cvpr2027/team-registration.html?mode=login) with the primary address and password to manage the team.

## 2. Request the unlabeled images

The **primary contact** should open the [L2S private test images](https://huggingface.co/datasets/shashankskagnihotri/l2s-private-test-images) using a Hugging Face account with the same verified email as the team registration. Enter the exact team ID and agree to keep the images within your registered team. Organizers manually review requests against completed registrations.

After approval, use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) with the approved account. From the starter repository root, allow about 69 GiB for 174 archives.

```bash
hf auth login
hf download shashankskagnihotri/l2s-private-test-images \
  --repo-type dataset --local-dir l2s-inputs
```

Use these images for inference only. Train and tune on [public training and validation data](README.md#get-the-public-data). Keep the challenge inputs within your team. Do not match them to other releases, search for annotations or memorize scene-specific answers.

**Cross-depth information transfer results in disqualification.** Run each depth independently. For example, generate 4-bit predictions using only the 4-bit test images. Never pass test images, features, boxes, labels, confidence scores or other test information between depths.

Duplicate predictions or unusually similar bounding boxes, categories and confidence scores across depths may trigger organizer review. Similarity alone does not establish a violation. The organizers may ask you to reproduce each run with only its assigned bit depth available.

## 3. Generate predictions

Each depth contains the same 7,313 scenes. The dataset's `read_images.py` verifies the archives and yields `(image_id, rgb)` from `iter_images(root, bits)`. Preserve every numeric ID from `images.json`, including images with identical pixels or no detections. The RGB PNGs already include the challenge transform. For normalized input, divide the unsigned 8-bit RGB codes by 15, 63 or 255 for 4, 6 or 8 bits respectively. Use only the assigned depth for each prediction.

For the [trained PyTorch starter](README.md#train-and-validate), run the following in the training environment from the repository root. Set `PYTHONPATH` to the approved download so the script can import its reader.

```bash
set -e
for b in 4 6 8; do
  PYTHONPATH="$PWD/l2s-inputs" python predict.py --bits "$b" \
    --checkpoint "runs/train-$b/latest.pt" --out "runs/predict-$b"
done
python prediction_zip.py --four runs/predict-4/4.jsonl \
  --six runs/predict-6/6.jsonl --eight runs/predict-8/8.jsonl \
  --out predictions.zip
```

The starter defaults to CUDA. Use `--device cpu` for CPU inference. Repeat the same prediction command to resume. Choose a fresh output directory for a changed checkpoint or configuration. The packer prints the ZIP's SHA-256 and refuses to overwrite an existing ZIP.

### Your own detector

Write three UTF-8 files named `4.jsonl`, `6.jsonl` and `8.jsonl` in a `predictions/` directory. Each file needs exactly one JSON object per image ID from 1 through 7,313. These two examples illustrate the format.

```jsonl
{"image_id":1,"detections":[{"image_id":1,"category_id":3,"score":0.86,"bbox":[20,14,73,55]}]}
{"image_id":2,"detections":[]}
```

- Each detection repeats its row's integer `image_id`. Use a numeric confidence in [0, 1] and integer `category_id` from the table.
- `bbox` is `[left, top, width, height]` in the original PNG's pixel coordinates. Use finite values, positive width and height, and keep boxes entirely inside the frame. The scorer checks the actual image dimensions.
- Include at most 700 detections per image. Keep the line length, including the newline, within 256 KiB and each file within 1 GiB.

| Category ID | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Class | car | truck | tram | person | bicycle | motorcycle | bus |

Run the standard-library packer. It checks all 21,939 records and creates a ZIP of at most 3 GiB containing only the three JSONL files at the root.

```bash
python prediction_zip.py --predictions predictions --out predictions.zip
```

The optional [ONNX tools](README.md#optional-local-onnx-evaluation) are for local development. Keep model files, source code, images and metadata outside the prediction ZIP.

## 4. Submit through your team dashboard

1. Follow the [Google Drive upload and sharing checklist](README.md#upload-and-share-on-google-drive). Upload the original `predictions.zip` to a registered team member's **My Drive**. The owner email must match the roster. Keep general access **Restricted** and share only the file with the organizer address shown on the dashboard. Give the organizer **Viewer** access with downloading and copying enabled. Leave the file unchanged and accessible until scoring finishes.
2. In [your dashboard](https://l2s-workshop.github.io/cvpr2027/team-registration.html?mode=login), paste the Drive file link or file ID and the 64-character SHA-256 printed by the packer. Follow the [field guide](README.md#submit-on-the-team-dashboard) to describe your method, training data, pretrained weights and computing resources. Keep contact details, credentials and internal paths out of these descriptions.
3. Select **Submit predictions**. Use **Refresh entries** to check the status. The primary contact receives an email when scoring finishes. Wait until the current entry is scored or rejected before submitting another entry or freezing your final choice.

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
- The submitted `predictions.zip` and its SHA-256 checksum.

Keep the code, configurations, checkpoints and training records outside the ZIP.

## Ranking

Compute COCO bounding-box AP at IoU 0.50 to 0.95 in increments of 0.05, independently for each depth. Let R be the fixed positive sRGB reference AP on those same scenes. For each b in {4,6,8}, g_b = 1 − AP_b/R and q_b = max(AP_b/R, 0.000001). Report the three APs and gaps. Higher L2S scores are better.

    L2S = 600 / (3/q_4 + 2/q_6 + 1/q_8)

A model matching the reference at every depth scores 100. Paper results on public validation cannot be substituted for the challenge reference.
