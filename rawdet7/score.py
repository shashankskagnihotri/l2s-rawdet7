"""COCO metrics and explicit evaluation coverage, including empty detections."""
import json
import math
import os
from pathlib import Path


def save(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w") as f:
        json.dump(data, f, allow_nan=False)
    os.replace(temp, path)


def detections(pred, im, size):
    h, w = size
    rows = []
    for box, score, label in zip(pred["boxes"].tolist(), pred["scores"].tolist(),
                                 pred["labels"].tolist(), strict=True):
        if not (all(math.isfinite(z) for z in box) and 0 <= score <= 1 and label in range(1, 8)):
            raise ValueError(f"Invalid prediction for image {im['id']}")
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError(f"Invalid box for image {im['id']}: {box}, frame {w}x{h}")
        sx, sy = im["width"] / w, im["height"] / h
        rows.append(dict(image_id=im["id"], category_id=int(label), score=score,
                         bbox=[x1 * sx, y1 * sy, (x2-x1) * sx, (y2-y1) * sy]))
    return rows


def evaluate(ground_truth, per_image, out):
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    ids = [im["id"] for im in ground_truth["images"]]
    if len(set(ids)) != len(ids) or set(per_image) != set(ids):
        raise ValueError("Predictions must cover every unique ground truth image ID")
    rows = [dt for k in ids for dt in per_image[k]]
    save(out / "detections.json", rows)
    save(out / "coverage.json", [{"image_id": k, "detections": len(per_image[k])} for k in ids])
    gt = COCO()
    gt.dataset = ground_truth
    gt.createIndex()
    if rows:
        dt = gt.loadRes(rows)
    else:
        dt = COCO()
        dt.dataset = {**ground_truth, "annotations": []}
        dt.createIndex()
    evaluator = COCOeval(gt, dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    p95 = evaluator.eval["precision"][-1, :, :, 0, -1]
    result = dict(mAP=float(evaluator.stats[0]), AP50=float(evaluator.stats[1]),
                  AP75=float(evaluator.stats[2]), AP95=float(p95[p95 >= 0].mean()),
                  expected=len(ids), completed=len(per_image), detections=len(rows),
                  no_detections=sum(not x for x in per_image.values()))
    if not all(np.isfinite(result[k]) and 0 <= result[k] <= 1 for k in ("mAP", "AP50", "AP75", "AP95")):
        raise ValueError(f"Undefined COCO evaluation: {result}")
    save(out / "metrics.json", result)
    print(json.dumps(result, indent=2))
    return result


def compare(args):
    """Compute a local three-depth score only on matching public validation runs."""
    import hashlib
    from . import codec
    from .data import SPLITS

    count, _ = SPLITS["val"]
    gamma = json.loads((Path(__file__).parent / "lut.json").read_text())["gamma"]
    expected = codec.load_quantizer(args.quantizer)
    weights = {4: 3, 6: 2, 8: 1}
    aps = {}
    anchor = None
    for bits, path in zip((None, *weights), (args.reference, *args.runs), strict=True):
        cfg = json.loads((path / "run.json").read_text())
        metrics = json.loads((path / "metrics.json").read_text())
        coverage = json.loads((path / "coverage.json").read_text())
        ids = {x["image_id"] for x in coverage}
        if (len(coverage) != count or len(ids) != count or metrics["expected"] != count or
                metrics["completed"] != count or cfg.get("source") != "combined" or
                sum(im["detections"] for im in coverage) != metrics["detections"]):
            raise ValueError(f"{path}: incomplete public validation run")
        ap = metrics["mAP"]
        if not 0 <= ap <= 1:
            raise ValueError(f"{path}: invalid AP")
        if bits is None:
            if (cfg["model"] != "gdino" or cfg["mode"] != "srgb" or cfg["bits"] != 8
                    or cfg["checkpoint"] is not None or ap <= 0):
                raise ValueError("Expected a positive frozen GDINO sRGB reference AP")
            reference = ap
            anchor = (cfg["val_sha256"], ids)
        else:
            if (anchor != (cfg["val_sha256"], ids) or cfg["mode"] != "challenge" or
                    cfg["bits"] != bits):
                raise ValueError(f"{path}: mismatched validation data, depth or mode")
            recorded = cfg.get("first_code")
            if recorded is None:
                # Legacy records tracked only the released scalar exponent.
                if args.quantizer is not None or cfg["gamma"] != gamma[str(bits)]:
                    raise ValueError(f"{path}: missing quantizer provenance")
            else:
                codec.validate(recorded)
                if any(recorded[k] != expected[k] for k in expected if k.endswith(f"-{bits}")):
                    raise ValueError(f"{path}: validation used a different quantizer")
            aps[bits] = ap
    gaps = {b: 1 - aps[b] / reference for b in weights}
    score = 100 * sum(weights.values()) / sum(w / max(aps[b] / reference, 1e-6) for b, w in weights.items())
    print(json.dumps({"split": "public validation", "reference": reference, "AP": aps,
                      "quantizer_sha256": hashlib.sha256(codec.dumps_quantizer(expected)).hexdigest(),
                      "gaps": gaps, "local_L2S": score}, indent=2))
