"""Run a trained starter on one depth of the approved, unlabeled L2S images."""
import argparse
import json
from pathlib import Path

import prediction_zip as wire


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, required=True, choices=(4, 6, 8))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Run directory for this depth")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch
    from torch.nn import functional as F
    from rawdet7.imaging import output_size
    from rawdet7.models import sha256
    from rawdet7.run import initialize, provenance, restore, run_dir, seed_all
    from rawdet7.score import detections

    # Use the reader and matching manifests from the same approved download.
    import read_images
    reader = Path(read_images.__file__).resolve()
    root = reader.parent
    images, _ = read_images.index(root)
    sizes = {im["image_id"]: (im["width"], im["height"]) for im in images}
    wire.require(set(sizes) == set(range(1, wire.N_IMAGES + 1)), "Unexpected image IDs")

    seed_all(42)
    digest = sha256(args.checkpoint)
    state = restore(args.checkpoint)
    cfg = state["config"]
    wire.require(sha256(args.checkpoint) == digest, "Checkpoint changed while loading")
    wire.require(cfg["mode"] == "challenge" and cfg["model"] == "starter"
                 and cfg["bits"] == args.bits, "Expected a matching challenge-mode starter checkpoint")
    metadata = dict(provenance("starter", args.device), bits=args.bits, checkpoint=digest,
                    predictor=sha256(__file__), packer=sha256(wire.__file__), seed=42,
                    inputs={p.name: sha256(p) for p in (reader, root / "images.json",
                                                        root / "shards.sha256")})
    with run_dir(args.out, metadata), torch.inference_mode():
        path = args.out / f"{args.bits}.jsonl"
        partial = path.with_suffix(".partial")
        if not path.exists():
            model, _ = initialize(cfg, state, args.device)
            model.eval()
            del state
            with partial.open("a+b") as output:
                output.seek(0)
                for image_id, rgb in read_images.iter_images(root, args.bits):
                    old = output.readline(wire.MAX_LINE + 1)
                    if old:
                        wire.require(len(old) <= wire.MAX_LINE, "Oversized prediction record")
                        if old.endswith(b"\n"):
                            record = json.loads(old, object_pairs_hook=wire.unique_object)
                            wire.require(wire.validate(record, sizes)[0] == image_id,
                                         "Unexpected image ID in partial predictions")
                            continue
                        # Only an unfinished last line can be replayed.
                        output.truncate(output.tell() - len(old))
                        output.seek(0, 2)

                    width, height = sizes[image_id]
                    wire.require(rgb.shape == (height, width, 3), "Image dimensions differ from manifest")
                    h, w = output_size(height, width)
                    x = torch.tensor(rgb, dtype=torch.float32).permute(2, 0, 1)
                    x = F.interpolate(x[None], size=(h, w), mode="nearest")[0]
                    x = x.to(args.device) / ((1 << args.bits) - 1)
                    pred, = model([x])
                    # Scale xyxy once, before converting to xywh, so a right or bottom
                    # edge on the frame stays exact. Pass native (H, W) to detections
                    # because it otherwise rescales from the supplied grid to im.
                    boxes = pred["boxes"]
                    pred["boxes"] = (boxes / boxes.new_tensor([w, h, w, h])
                                     * boxes.new_tensor([width, height, width, height]))
                    im = dict(id=image_id, width=width, height=height)
                    row = dict(image_id=image_id, detections=detections(pred, im, (height, width)))
                    wire.validate(row, sizes)
                    line = json.dumps(row, separators=(",", ":"), allow_nan=False).encode() + b"\n"
                    wire.require(len(line) <= wire.MAX_LINE, "Oversized prediction record")
                    output.write(line)
                    output.flush()
                    if image_id % 100 == 0:
                        print(f"{image_id}/{wire.N_IMAGES}", flush=True)

        source = path if path.exists() else partial
        with source.open("rb") as stream:
            count = sum(1 for _ in wire.records(stream, args.bits, sizes))
        if source == partial:
            partial.rename(path)
        print(f"{path}: {count} images")


if __name__ == "__main__":
    main()
