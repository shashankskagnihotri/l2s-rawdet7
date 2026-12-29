"""Pack the three official prediction files for automatic leaderboard scoring.
For a complete entry including the reproduction ZIP, run python submit.py --help.

Run: python prediction_zip.py --predictions DIR --out predictions.zip
DIR contains 4.jsonl, 6.jsonl and 8.jsonl. Each file has 7,313 JSON objects,
one per line, one per image ID, including empty detections. Records have
image_id and detections. Each detection has the same image_id, category_id
(1..7), score (0..1) and bbox [left, top, width, height] in original pixels.
The private scorer additionally checks each box against the actual frame.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import zipfile

DEPTHS = ("4", "6", "8")
N_IMAGES = 7313
MAX_DETECTIONS = 700
MAX_LINE = 256 * 1024
MAX_MEMBER = 1024**3
MAX_ZIP = 3 * MAX_MEMBER


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unique_object(items):
    result = dict(items)
    require(len(result) == len(items), "duplicate JSON key")
    return result


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate(row, sizes):
    require(type(row) is dict and row.keys() == {"image_id", "detections"}, "wrong record keys")
    i, detections = row["image_id"], row["detections"]
    require(type(i) is int and 1 <= i <= N_IMAGES, "invalid image ID")
    require(type(detections) is list and len(detections) <= MAX_DETECTIONS, "invalid detection list")
    for d in detections:
        require(type(d) is dict and d.keys() == {"image_id", "category_id", "score", "bbox"},
                "wrong detection keys")
        require(type(d["image_id"]) is int and d["image_id"] == i, "misaligned image ID")
        require(type(d["category_id"]) is int and 1 <= d["category_id"] <= 7,
                "invalid category ID")
        require(numeric(d["score"]) and 0 <= d["score"] <= 1, "invalid confidence")
        box = d["bbox"]
        require(type(box) is list and len(box) == 4 and all(map(numeric, box)), "invalid bbox")
        x, y, w, h = box
        require(0 <= x < x + w and 0 <= y < y + h and math.isfinite(x + w)
                and math.isfinite(y + h), "expected positive finite xywh")
        if sizes is not None:
            width, height = sizes[i]
            require(x + w <= width and y + h <= height, "box outside image")
    return i, detections


def records(stream, depth, sizes=None):
    """Bound each read and validate every row, including empty frames."""
    seen = set()
    total = 0
    while line := stream.readline(MAX_LINE + 1):
        total += len(line)
        location = f"{depth}.jsonl line {len(seen) + 1}"
        require(len(line) <= MAX_LINE and total <= MAX_MEMBER, location + ": size limit exceeded")
        try:
            row = json.loads(line.decode("utf-8"), object_pairs_hook=unique_object)
            i, detections = validate(row, sizes)
            require(i not in seen, "duplicate image ID")
        except (ValueError, RecursionError, OverflowError) as error:
            raise ValueError(f"{location}: {error}") from None
        seen.add(i)
        yield i, detections
    require(len(seen) == N_IMAGES, f"{depth}.jsonl contains {len(seen)} of {N_IMAGES} images")


def pack(paths, out):
    """paths maps each depth to one JSONL file. Never replace an existing ZIP."""
    out = Path(out)
    paths = {str(b): Path(path) for b, path in paths.items()}
    require(set(paths) == set(DEPTHS), "expected 4, 6 and 8 bits")
    for b, path in paths.items():
        require(path.is_file() and 0 < path.stat().st_size <= MAX_MEMBER,
                f"expected a nonempty {b}-bit file of at most 1 GiB")
    out.parent.mkdir(parents=True, exist_ok=True)
    file = out.open("xb")
    try:
        with file, zipfile.ZipFile(file, "w") as archive:
            for b in DEPTHS:
                info = zipfile.ZipInfo(b + ".jsonl")
                info.create_system = 3
                info.external_attr = 0o100600 << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                size = 0
                with paths[b].open("rb") as stream, archive.open(info, "w") as member:
                    for i, detections in records(stream, b):
                        line = json.dumps(dict(image_id=i, detections=detections),
                                          separators=(",", ":"), allow_nan=False).encode() + b"\n"
                        size += len(line)
                        require(len(line) <= MAX_LINE and size <= MAX_MEMBER,
                                f"encoded {b}-bit predictions exceed the size limit")
                        member.write(line)
        require(out.stat().st_size <= MAX_ZIP, "ZIP exceeds 3 GiB")
    except BaseException:
        out.unlink()
        raise
    return sha(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, help="directory with 4.jsonl, 6.jsonl, 8.jsonl")
    for name in ("four", "six", "eight"):
        parser.add_argument("--" + name, type=Path, help="individual prediction file")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = (args.four, args.six, args.eight)
    if args.predictions and not any(files):
        paths = {b: args.predictions / (b + ".jsonl") for b in DEPTHS}
    elif not args.predictions and all(files):
        paths = dict(zip(DEPTHS, files))
    else:
        parser.error("supply either --predictions DIR or all of --four, --six, --eight")
    print("SHA-256", pack(paths, args.out), args.out)


if __name__ == "__main__":
    main()
