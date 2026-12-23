"""Public RAWDet-7 paths and COCO bounding boxes in the annotation grid."""
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ("car", "truck", "tram", "person", "bicycle", "motorcycle", "bus")
# (directory, file suffix, native bit depth, CFA)
SENSORS = {
    "praw": ("PASCAL_RAW", ".nef", 12, "RGGB"),
    "raod": ("RAOD", ".raw", 24, "RGGB"),
    "nikon": ("NIKON", ".NEF", 14, "RGGB"),
    "sony": ("SONY", ".ARW", 14, "RGGB"),
    "zurich": ("ZURICH", ".png", 10, "RGBG"),
}
SPLITS = {"train": (24864, 201602), "val": (7688, 49566)}


def files(root, split, im):
    folder, ext, *_ = SENSORS[im["data"]]
    name = Path(im["file_name"])
    if name.name != str(name) or name.name in ("", ".", ".."):
        raise ValueError(f"Unexpected image path {name}")
    return (root / "combined_raw" / split / folder / name.with_suffix(ext),
            root / "combined_sRGB" / split / folder / name)


def identity(im):
    return im["data"], Path(im["file_name"]).stem


class PublicSplit:
    """Keep global image IDs, including when evaluating a single camera."""
    def __init__(self, root, split, source="combined"):
        self.root, self.split = Path(root), split
        if source != "combined" and source not in SENSORS:
            raise ValueError(source)
        path = self.root / "annotations_coco" / f"{split}_combined.json"
        raw = path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        doc = json.loads(raw)
        del raw
        images, labels = doc["images"], doc["annotations"]
        if (len(images), len(labels)) != SPLITS[split]:
            raise ValueError(f"{path}: expected {SPLITS[split]}, got {(len(images), len(labels))}")
        self.categories = doc["categories"]
        categories = {c["id"]: c["name"] for c in self.categories}
        if categories != dict(enumerate(CLASSES, 1)) or len(self.categories) != 7:
            raise ValueError(f"Unexpected categories {categories}")
        all_images = {im["id"]: im for im in images}
        if len(all_images) != len(images) or len({identity(im) for im in images}) != len(images):
            raise ValueError(f"Duplicate image identity in {path}")
        self.images = [im for im in images if source in ("combined", im["data"])]
        if not self.images or any(im["data"] not in SENSORS or min(im["width"], im["height"]) <= 0
                                  for im in images):
            raise ValueError(f"Invalid source or image dimensions in {path}")
        self.boxes = defaultdict(list)
        counts, seen = Counter(), set()
        for ann in labels:
            im = all_images[ann["image_id"]]
            if ann["id"] in seen or ann["category_id"] not in categories:
                raise ValueError(f"Duplicate annotation or invalid category in {path}, id {ann['id']}")
            seen.add(ann["id"])
            if source not in ("combined", im["data"]):
                continue
            score = ann["score"]
            if isinstance(score, list):
                score, = score
            x, y, w, h = ann["bbox"]
            if not all(math.isfinite(z) for z in (x, y, w, h, score)) or not 0 <= score <= 1:
                raise ValueError(f"Invalid values in {path}, id {ann['id']}")
            if ann.get("ignore", False) or score < 0.8:
                counts["ignored_or_low_confidence"] += 1
                continue
            if (w < 1 or h < 1 or x >= im["width"] or y >= im["height"] or x + w <= 0 or y + h <= 0):
                counts["invalid_geometry"] += 1
                continue
            if x < 0 or y < 0 or x + w > im["width"] or y + h > im["height"]:
                counts["partially_outside"] += 1
            counts["kept"] += 1
            self.boxes[im["id"]].append({
                "id": ann["id"], "image_id": im["id"], "category_id": ann["category_id"],
                "bbox": [x, y, w, h], "area": w * h, "iscrowd": int(ann.get("iscrowd", 0)),
            })
        counts["empty_images"] = sum(not self.boxes[im["id"]] for im in self.images)
        self.summary = dict(split=split, images=len(self.images), annotations=counts,
                            sources=Counter(im["data"] for im in self.images), sha256=self.sha256)

    def coco(self):
        return dict(images=self.images, categories=self.categories, info={},
                    annotations=[a for im in self.images for a in self.boxes[im["id"]]])


def audit(root):
    seen = set()
    for split in SPLITS:
        dataset = PublicSplit(root, split)
        missing = []
        for im in dataset.images:
            key = identity(im)
            if key in seen:
                raise ValueError(f"Image in both train and val: {key}")
            seen.add(key)
            for path in files(dataset.root, split, im):
                if not path.is_file() or path.stat().st_size == 0:
                    missing.append(str(path))
        print(json.dumps({**dataset.summary, "missing_or_empty": missing}), flush=True)
        if missing:
            raise FileNotFoundError(f"{len(missing)} files absent from {split}")
