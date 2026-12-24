# Submitting a detector

Registration and the official HTTPS endpoint are pending. Use only the URL announced on the [workshop site](https://shashankskagnihotri.github.io/l2s-cvpr-2027/). The following is the proposed submission interface.

## Team account

[Preview the registration page](https://shashankskagnihotri.github.io/l2s-cvpr-2027/team-registration.html). One registration covers 4, 6 and 8 bits together. Once accounts open, list each member’s name, email and affiliation. You must be on the roster. Select a primary email belonging to a listed team member.

The team receives a permanent L2S ID and a temporary password at the primary address. Sign in, choose a new password of 12 to 128 characters and sign in again. Manage your roster and team name through the dashboard. The ID and primary address stay fixed. Only the team ID and name appear on the board with the method details and scores. Individual names, emails and affiliations remain private.

## Command-line upload

When submissions open, request a one-hour token in the dashboard. A fresh token replaces your team’s previous one. Use the token only with the announced WiFO endpoint. Never give the submission client your account password. Keep the token out of notebooks, logs, repository files and ZIPs. The same quota applies across renamed accounts. Install the Python package `requests` for the client.

```bash
read -r -p 'Official HTTPS API base URL: ' L2S_API
export L2S_API
python submit.py status
read -rs -p 'Team token: ' L2S_TOKEN
export L2S_TOKEN
python submit.py upload runs/entry.zip
python submit.py entries
python submit.py leaderboard
unset L2S_TOKEN
```

Upload sends a SHA-256 digest and the ZIP as the request body. If the connection drops, look up your entry before retrying. Re-uploading identical bytes returns the same ID. Each team gets five quantitative submissions per calendar month, using Anywhere on Earth (UTC−12). After scoring, `python submit.py freeze ENTRY_ID` **permanently** selects one entry and prevents further submissions.

## File contract

One ZIP (stored or deflated, at most 3 GiB compressed and uncompressed) contains exactly four regular files at its root. Use no external weights, symlinks, encryption, or code. Each model uses standard ONNX operators with no custom functions, accepts one dynamic float32 RGB tensor [1,3,H,W] in [0,1] and returns one float32 [N,6] tensor. A row is [left, top, right, bottom, confidence, class]. Coordinates are absolute in the supplied image. The right and bottom edges may equal width and height. Scores are in [0,1]. Return finite, positive-area boxes inside the frame, at most 700 per image, or shape [0,6] if no objects were detected.

| File | Purpose |
| --- | --- |
| 4.onnx | Detector for 16 codes per channel |
| 6.onnx | Detector for 64 codes per channel |
| 8.onnx | Detector for 256 codes per channel |
| metadata.json | UTF-8 object with four nonempty, single-line string fields, 16 KiB maximum |

The metadata keys are `method`, `training_data`, `pretrained` and `compute`. Declare all datasets and pretrained checkpoints, including versions. The leaderboard publishes your team ID, name, method, training data and pretrained weights. Use public descriptions and keep credentials, internal paths and contact information out of these fields. Class IDs in order from 1 through 7 are car, truck, tram, person, bicycle, motorcycle and bus.

The server supplies only one depth to a fresh offline worker. It divides the integer codes by 15, 63 or 255 respectively. The model must perform its own resizing and return boxes in original input coordinates. Each depth is scored on the same scenes. Do not match against stored images, use test data for fitting, embed answers or substitute outputs from another depth. Final verification includes training data and source review.

## Ranking

Compute COCO bounding-box AP at IoU 0.50 to 0.95 in increments of 0.05, independently for each depth. Let R be the fixed positive sRGB reference AP on those same scenes. For each b in {4,6,8}, g_b = 1 − AP_b/R and q_b = max(AP_b/R, 0.000001). Report the three APs and gaps. Higher L2S scores are better.

    L2S = 600 / (3/q_4 + 2/q_6 + 1/q_8)

A model matching the reference at every depth scores 100. Paper results on public validation cannot be substituted for the private reference.
