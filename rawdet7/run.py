"""One-device training, complete validation and a fixed sRGB reference."""
import contextlib
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
import random
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .data import CLASSES, PublicSplit
from .imaging import Frames, Quantizer, challenge_config, read_srgb, target
from .models import BERT_REVISION, CONFIGS, GDINO_SHA256, build, sha256
from .score import detections, evaluate, save


@contextlib.contextmanager
def run_dir(out, config):
    out.mkdir(exist_ok=True, parents=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = out / "run.json"
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError(f"{path} belongs to another configuration. Choose a new output directory.")
        if not path.exists():
            if any(p.name != ".lock" for p in out.iterdir()):
                raise FileExistsError(f"Unidentified artifacts in {out}")
            save(path, config)
        yield


def provenance(model, device):
    deps = ["torch", "torchvision", "numpy", "pillow", "pycocotools", "rawpy"]
    if model in CONFIGS:
        deps += ["mmcv", "mmengine", "mmdet"]
    if model == "gdino":
        deps += ["transformers", "huggingface-hub"]
    return dict(model=model, classes=list(CLASSES), config=CONFIGS.get(model),
                gdino_sha256=GDINO_SHA256 if model == "gdino" else None,
                bert_revision=BERT_REVISION if model == "gdino" else None,
                dependencies={k: version(k) for k in deps},
                device=torch.cuda.get_device_name(device) if str(device).startswith("cuda") else "cpu",
                code={p.name: sha256(p) for p in Path(__file__).parent.iterdir()
                      if p.suffix in (".json", ".py")})


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False


def train_epoch(dataset, model, quantizer, optimizer, cfg, epoch):
    # Re-seeding each epoch also restarts worker augmentation streams on resume.
    seed_all(cfg["seed"] + epoch)
    model.train()
    loader = torch.utils.data.DataLoader(
        Frames(dataset, cfg["mode"], cfg["model"] == "gdino"), batch_size=cfg["batch"],
        collate_fn=list, shuffle=True, num_workers=cfg["workers"], drop_last=False)
    seen = set()
    for i, batch in enumerate(loader):
        step = epoch * len(loader) + i
        if cfg["model"] != "gdino":
            warmup = min(step / 1000, 1)
            rate = (0.001 + warmup * (cfg["lr"] - 0.001)) * 0.1 ** sum(epoch >= m for m in (88, 120))
            for group in optimizer.param_groups:
                group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        images, targets = [], []
        for x, im in batch:
            if im["id"] in seen:
                raise ValueError(f"Duplicate training sample {im['id']}")
            seen.add(im["id"])
            x = quantizer(x.to(cfg["device"]), im)
            images.append(x)
            targets.append(target(dataset, im, x))
        losses = model(images, targets)
        loss = torch.stack(list(losses.values())).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"step {step}, images {[im['id'] for _, im in batch]}, {losses}")
        loss.backward()
        if any(p.grad is None for p in quantizer.parameters()):
            # A source-specific parameter can be absent from an entire batch.
            if not any(p.grad is not None for p in quantizer.parameters()):
                raise RuntimeError(f"No gradient reached the learned quantizer at step {step}")
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for g in optimizer.param_groups for p in g["params"]], math.inf, error_if_nonfinite=True)
        optimizer.step()
        if i % 100 == 0:
            print(f"epoch {epoch + 1} step {step} loss {loss.item():.6g} grad norm {grad_norm.item():.6g}",
                  flush=True)
    if len(seen) != len(dataset.images):
        raise ValueError("Incomplete training epoch")


def checkpoint(out, model, quantizer, optimizer, epoch, cfg):
    f = out / "latest.pt"
    tmp = out / "latest.tmp"
    torch.save(dict(model=model.state_dict(), quantizer=quantizer.state_dict(), epoch=epoch,
                    optimizer=optimizer.state_dict(), config=cfg), tmp)
    if f.exists():
        os.replace(f, out / "previous.pt")
    os.replace(tmp, f)


def restore(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return torch.load(path, map_location="cpu", weights_only=True)


def initialize(cfg, state=None, device=None):
    device = device or cfg["device"]
    model = build(cfg["model"], cfg["mode"], initialize=state is None)
    quantizer = Quantizer.from_config(cfg)
    if state is not None:
        model.load_state_dict(state["model"], strict=True)
        quantizer.load_state_dict(state["quantizer"], strict=True)
    return model.to(device), quantizer.to(device)


def train(args):
    gdino = args.model == "gdino"
    if args.mode == "rggb" and args.model != "frcnn":
        raise ValueError("The four-plane ablation uses MMDetection Faster R-CNN")
    if args.mode.startswith("srgb") and args.bits != 8:
        raise ValueError("sRGB input is 8-bit")
    if gdino and args.mode not in ("loggamma", "gamma1", "srgb-gamma", "srgb-loggamma"):
        raise ValueError("Use zero-shot for GDINO without a trainable scalar")
    if args.mode == "challenge":
        encoding = challenge_config(args)
    else:
        if any(v is not None for v in (args.quantizer, args.gamma, args.gamma_file)):
            raise ValueError("--quantizer, --gamma and --gamma-file require challenge mode")
        encoding = dict(gamma=None)
    if min(args.epochs, args.batch) <= 0 or args.workers < 0:
        raise ValueError("Invalid training settings")
    seed_all(args.seed)
    data = PublicSplit(args.data, "train", args.source)
    cfg = dict(**provenance(args.model, args.device), data=str(args.data.resolve()),
               train_sha256=data.sha256, source=args.source, bits=args.bits, mode=args.mode,
               **encoding, epochs=args.epochs, batch=args.batch, device_arg=args.device,
               workers=args.workers, seed=args.seed, lr=1e-5 if gdino else 0.0025,
               optimizer="AdamW, wd=0" if gdino else "SGD, Nesterov=0.9, wd=0.001")
    cfg["hardware"] = cfg.pop("device")
    cfg["device"] = cfg.pop("device_arg")
    out = args.out
    with run_dir(out, cfg):
        path = args.resume or out / "latest.pt"
        if args.resume is not None and (out / "latest.pt").exists() and path.resolve() != (out / "latest.pt").resolve():
            raise FileExistsError("Use a new --out when branching from a checkpoint")
        if not path.exists() and args.resume is None and (out / "previous.pt").exists():
            path = out / "previous.pt"
        state = restore(path) if path.exists() or args.resume is not None else None
        if state is not None and cfg != state["config"]:
            raise ValueError("Checkpoint metadata mismatch")
        start = state["epoch"] if state else 0
        if start == args.epochs and path.resolve() == (out / "latest.pt").resolve():
            print(f"Already trained for {start} epochs: {path}")
            return
        model, quantizer = initialize(cfg, state)
        params = [p for m in (model, quantizer) for p in m.parameters() if p.requires_grad]
        if gdino:
            optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0)
        else:
            optimizer = torch.optim.SGD(params, lr=cfg["lr"], momentum=0.9, weight_decay=0.001, nesterov=True)
        if state is not None:
            optimizer.load_state_dict(state["optimizer"])
        del state
        if start == args.epochs:
            checkpoint(out, model, quantizer, optimizer, start, cfg)
        for epoch in range(start, args.epochs):
            train_epoch(data, model, quantizer, optimizer, cfg, epoch)
            checkpoint(out, model, quantizer, optimizer, epoch + 1, cfg)
            print("Quantizer", {k: v.item() for k, v in quantizer.state_dict().items()}, flush=True)


def _init_worker(model, quantizer, frame, device):
    global _worker
    _worker = (model, quantizer, frame, device)


@torch.inference_mode()
def _predict_one(task):
    index, im = task
    model, quantizer, frame, device = _worker
    x = quantizer(frame(index, im).to(device), im)
    pred, = model([x])
    return im["id"], detections(pred, im, x.shape[-2:])


def predict(gt, frames, model, quantizer, device, out, workers=1):
    """Reuse complete records only, retaining explicit empty predictions."""
    model.eval()
    journal = out / "predictions.jsonl"
    per_image = {}
    if journal.exists():
        with journal.open("rb+") as f:
            while line := f.readline():
                if not line.endswith(b"\n"):
                    f.truncate(f.tell() - len(line))
                    break
                record = json.loads(line)
                k, rows = record["image_id"], record["detections"]
                if k in per_image or any(dt["image_id"] != k for dt in rows):
                    raise ValueError(f"Corrupt journal identity {k}")
                per_image[k] = rows
    tasks = [(i, im) for i, im in enumerate(gt["images"]) if im["id"] not in per_image]
    print(f"{len(tasks)} remaining images, {workers} worker(s)", flush=True)
    with contextlib.ExitStack() as stack:
        writer = stack.enter_context(journal.open("a"))
        init = (model, quantizer, frames, device)
        if workers == 1:
            _init_worker(*init)
            stream = map(_predict_one, tasks)
        else:
            pool = stack.enter_context(mp.get_context("fork").Pool(
                workers, initializer=_init_worker, initargs=init))
            stream = pool.imap_unordered(_predict_one, tasks)
        for k, rows in stream:
            if k in per_image:
                raise ValueError(f"Duplicate prediction for {k}")
            writer.write(json.dumps(dict(image_id=k, detections=rows), allow_nan=False) + "\n")
            writer.flush()
            per_image[k] = rows
            if len(per_image) % 100 == 0:
                print(f"{len(per_image)} / {len(gt['images'])} images", flush=True)
    evaluate(gt, per_image, out)


def validate(args):
    seed_all(42)
    if args.checkpoint:
        state = restore(args.checkpoint)
        cfg = state["config"]
        ckpt = sha256(args.checkpoint)
    else:
        state, ckpt = None, None
        if args.mode == "srgb" and args.bits != 8:
            raise ValueError("sRGB input is 8-bit")
        cfg = dict(model="gdino", mode=args.mode, bits=args.bits, gamma=None)
    dataset = PublicSplit(args.data, "val", args.source)
    run = dict(**provenance(cfg["model"], args.device), mode=cfg["mode"], bits=cfg["bits"],
               checkpoint=ckpt, gamma=cfg["gamma"], first_code=cfg.get("first_code"),
               data=str(args.data.resolve()),
               val_sha256=dataset.sha256, source=args.source)
    with run_dir(args.out, run):
        model, quantizer = initialize(cfg, state, args.device)
        del state
        frames = Frames(dataset, cfg["mode"], cfg["model"] == "gdino")
        predict(dataset.coco(), lambda i, im: frames[i][0], model, quantizer, args.device, args.out)


def reference(args):
    if args.workers != 1:
        if args.workers < 1 or args.device != "cpu" or "fork" not in mp.get_all_start_methods():
            raise ValueError("Multiple reference workers require a Linux CPU process")
        torch.set_num_threads(1)
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
    seed_all(42)
    gt = json.loads(args.coco.read_bytes())
    mapping = json.loads(args.mapping.read_bytes())
    if ({c["id"]: c["name"] for c in gt["categories"]} != dict(enumerate(CLASSES, 1)) or
            len(gt["categories"]) != 7):
        raise ValueError("Category IDs or names differ from RAWDet-7")
    if set(mapping) != {str(im["id"]) for im in gt["images"]} or len(mapping) != len(gt["images"]):
        raise ValueError("An exact, one-to-one image ID mapping is required")
    root = args.srgb_dir.resolve()
    paths = {k: (root / v).resolve(strict=True) for k, v in mapping.items()}
    if len(set(paths.values())) != len(paths) or any(root not in p.parents for p in paths.values()):
        raise ValueError("Duplicate input or path outside --srgb-dir")
    print(f"Checking {len(paths)} source images", flush=True)
    with ThreadPoolExecutor(max_workers=min(16, args.workers)) as executor:
        hashes = dict(zip(paths, executor.map(sha256, paths.values()), strict=True))
    run = dict(**provenance("gdino", args.device), mode="srgb", bits=8, workers=args.workers,
               gt_sha256=sha256(args.coco), map_sha256=sha256(args.mapping),
               images=hashes)
    with run_dir(args.out, run):
        model = build("gdino", "srgb", True).to(args.device)
        def frame(i, im):
            return read_srgb(paths[str(im["id"])], gdino=True)
        predict(gt, frame, model, Quantizer("srgb", 8), args.device, args.out, args.workers)
