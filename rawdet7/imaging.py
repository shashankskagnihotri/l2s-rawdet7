"""Sensor decoding, RAWDet-7 scaling and nearest-neighbour CFA sampling."""
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from . import codec
from .data import SENSORS, files


def decode(path, im):
    source = im["data"]
    if source == "raod":
        # Three little-endian bytes per pixel, no header or row padding.
        v = np.fromfile(path, dtype=np.uint8).reshape(im["height"], im["width"], 3)
        raw = v[:, :, 2].astype(np.uint32)
        raw = ((raw << 8) | v[:, :, 1]) << 8 | v[:, :, 0]
    elif source == "zurich":
        with Image.open(path) as image:
            raw = np.asarray(image)
    else:
        import rawpy
        with rawpy.imread(str(path)) as image:
            # Same full mosaic as the original loader, including margins.
            raw = image.raw_image.copy()
    if raw.ndim != 2 or any(dim % 2 for dim in raw.shape):
        raise ValueError(f"{path}: expected an even-sized mosaic, got {raw.shape}")
    maximum = 2 ** SENSORS[source][2] - 1
    if source == "sony":
        raw = np.minimum(raw, maximum)
    if raw.min() < 0 or raw.max() > maximum:
        raise ValueError(f"{path}: sensor values outside [0,{maximum}]")
    return torch.from_numpy(raw.astype(np.float32))


def output_size(h, w, edge=800, *, truncate=False):
    ratio = min(edge / min(h, w), 1333 / max(h, w))
    offset = 0 if truncate else 0.5
    return int(h * ratio + offset), int(w * ratio + offset)


def planes(raw, source, size=None):
    """Return R,G1,G2,B. Nearest selection commutes with the pointwise quantizer."""
    r, g1 = raw[0::2, 0::2], raw[0::2, 1::2]
    g2, b = raw[1::2, 0::2], raw[1::2, 1::2]
    if SENSORS[source][3] == "RGBG":
        g2, b = b, g2
    if size is not None:
        return torch.cat([F.interpolate(c[None, None], size=size, mode="nearest")[0]
                          for c in (r, g1, g2, b)])
    return torch.stack((r, g1, g2, b))


def floor_ste(x):
    return x + (x.floor() - x).detach()


class Quantizer(nn.Module):
    """Inputs in native sensor units. Output normalized to [0,1] in RGB order."""
    def __init__(self, mode, bits, gamma=None, *, first_code=None):
        super().__init__()
        self.mode, self.bits = mode, bits
        self.first_code = first_code
        if first_code is not None and (gamma is not None or mode != "challenge"):
            raise ValueError("Custom bins require challenge mode without a gamma override")
        if mode == "challenge":
            if bits not in codec.DEPTHS:
                raise ValueError("Challenge mode requires 4, 6 or 8 bits")
            if first_code is not None:
                codec.validate(first_code)
            elif gamma is None:
                self.first_code = codec.load_quantizer()
            else:
                exponent = torch.tensor(float(gamma), dtype=torch.float32)
                if not math.isfinite(exponent.item()) or exponent.item() <= 0:
                    raise ValueError("Expected a finite positive gamma")
                self.register_buffer("exponent", exponent)
            self.tables = {}
        elif "gamma" in mode or mode == "rggb":
            keys = {"gamma2": ("day", "night"), "gamma5": tuple(SENSORS)}.get(mode, ("global",))
            self.gammas = nn.ParameterDict({k: nn.Parameter(torch.tensor(1.0)) for k in keys})

    @classmethod
    def from_config(cls, cfg):
        # New challenge checkpoints store the exact integer mapping in the config.
        # Older ones store a scalar exponent in the module state.
        if cfg.get("first_code") is not None:
            return cls(cfg["mode"], cfg["bits"], first_code=cfg["first_code"])
        return cls(cfg["mode"], cfg["bits"], cfg["gamma"])

    def boundaries(self):
        """Recover the bin boundaries used at this depth, including legacy exponents."""
        if self.first_code is not None:
            return self.first_code
        tables = codec.load_quantizer()
        for n in codec.NATIVE_BITS:
            values = self.table(n).numpy()
            starts = np.searchsorted(values, np.arange(1 << self.bits, dtype=np.uint8))
            tables[f"{n}-{self.bits}"] = starts.tolist()
        return tables

    def formula(self, nbits):
        values = torch.arange(2 ** nbits, dtype=torch.float32)
        transformed = torch.log(values + 1) / torch.log(torch.tensor(2 ** nbits))
        q = (transformed ** self.exponent.cpu() * (2 ** self.bits - 1)).floor()
        if not (torch.isfinite(q).all() and q[0] == 0 and q[-1] == (1 << self.bits) - 1 and
                torch.all(q[1:] >= q[:-1])):
            raise ValueError(f"Bad {nbits} to {self.bits} table")
        return q.to(torch.uint8)

    def table(self, nbits):
        if self.first_code is not None:
            return torch.from_numpy(codec.lookup(self.first_code, nbits, self.bits))
        # Reconstruct the organizer's lossless bin boundaries, including exact
        # values on floating-point thresholds. Custom exponents use the formula.
        path = Path(__file__).with_name("lut.json")
        spec = json.loads(path.read_text())
        if self.exponent.item() != spec["gamma"][str(self.bits)]:
            return self.formula(nbits)
        key = f"{nbits}-{self.bits}"
        starts = spec["first_code"][key]
        counts = np.diff([*starts, 1 << nbits])
        table = np.repeat(np.arange(1 << self.bits, dtype=np.uint8), counts)
        if table.size != 1 << nbits or hashlib.sha256(table.tobytes()).hexdigest() != spec["sha256"][key]:
            raise ValueError(f"Corrupt challenge table {key}")
        return torch.from_numpy(table)

    def forward(self, x, im):
        if self.mode == "srgb":
            return x / 255
        srgb = self.mode.startswith("srgb-")
        nbits = 8 if srgb else SENSORS[im["data"]][2]
        if self.mode == "challenge":
            # Use one float32 CPU lookup table per native bit depth, as in the
            # organizer's precomputed PNGs. Moving it to CUDA preserves the bin IDs.
            if nbits not in self.tables:
                self.tables[nbits] = self.table(nbits).to(device=x.device)
            q = self.tables[nbits].to(x.device)[x.long()].float()
            green = ((q[1] + q[2]) / 2).floor()
            return torch.stack((q[0], green, q[3])) / (2 ** self.bits - 1)
        if "log" in self.mode:
            scaled = torch.log(x + 1) / torch.log(x.new_tensor(2 ** nbits))
        else:
            scaled = x / (2 ** nbits - 1)
        if hasattr(self, "gammas"):
            key = "global"
            if self.mode == "gamma5":
                key = im["data"]
            elif self.mode == "gamma2":
                key = {"praw": "day", "zurich": "day", "nikon": "night", "sony": "night",
                       "raod": im["file_name"].split("-")[0]}[im["data"]]
            scaled = scaled ** F.relu(self.gammas[key])
        if srgb:
            return scaled
        levels = 2 ** self.bits - 1
        q = floor_ste(scaled * levels)
        if self.mode == "rggb":
            return q / levels
        green = floor_ste((q[1] + q[2]) / 2)
        return torch.stack((q[0], green, q[3])) / levels


def challenge_config(args):
    """Freeze the complete mapping so resume and inference need no external file."""
    if args.bits not in codec.DEPTHS:
        raise ValueError("Challenge mode requires 4, 6 or 8 bits")
    if args.quantizer is not None:
        return dict(gamma=None, first_code=codec.load_quantizer(args.quantizer))
    gamma = args.gamma
    if args.gamma_file is not None:
        gamma = float(json.loads(args.gamma_file.read_text())[str(args.bits)])
    baseline = json.loads(Path(__file__).with_name("lut.json").read_text())["gamma"][str(args.bits)]
    if gamma is None or gamma == baseline:
        return dict(gamma=baseline, first_code=codec.load_quantizer())
    quantizer = Quantizer("challenge", args.bits, gamma)
    return dict(gamma=quantizer.exponent.item(), first_code=quantizer.boundaries())


def read_srgb(path, edge=800, *, gdino=False):
    with Image.open(path) as image:
        h, w = output_size(image.height, image.width, edge, truncate=gdino)
        image = image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(image)).permute(2, 0, 1).float()


class Frames(torch.utils.data.Dataset):
    def __init__(self, dataset, mode, gdino=False):
        self.dataset, self.mode, self.gdino = dataset, mode, gdino

    def __len__(self):
        return len(self.dataset.images)

    def __getitem__(self, index):
        d = self.dataset
        im = d.images[index]
        edge = random.choice(range(480, 801, 32)) if d.split == "train" else 800
        raw_path, srgb_path = files(d.root, d.split, im)
        if self.mode.startswith("srgb"):
            x = read_srgb(srgb_path, edge, gdino=self.gdino)
        else:
            raw = decode(raw_path, im)
            x = planes(raw, im["data"], output_size(*raw.shape, edge))
        return x, im


def target(dataset, im, x):
    """Scale labels from annotation dimensions, independent of RAW margins."""
    h, w = x.shape[-2:]
    anns = [a for a in dataset.boxes[im["id"]] if not a["iscrowd"]]
    boxes = x.new_tensor([a["bbox"] for a in anns]).reshape(-1, 4)
    boxes[:, 2:] += boxes[:, :2]
    boxes[:, ::2].mul_(w / im["width"]).clamp_(0, w)
    boxes[:, 1::2].mul_(h / im["height"]).clamp_(0, h)
    if (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError(f"Collapsed training box in image {im['id']}")
    return dict(boxes=boxes, labels=torch.tensor([a["category_id"] for a in anns],
                                                 device=x.device, dtype=torch.int64))


def verify_lut(gamma_file):
    """Compare every native sensor code with the published challenge tables."""
    gamma = json.loads(gamma_file.read_text())
    spec = json.loads(Path(__file__).with_name("lut.json").read_text())
    if gamma != spec["gamma"]:
        raise ValueError("Expected the challenge gamma.json")
    for q in (4, 6, 8):
        quantizer = Quantizer("challenge", q, gamma[str(q)])
        for n in (10, 12, 14, 24):
            table = quantizer.table(n)
            differences = int((table != quantizer.formula(n)).sum())
            key = f"{n}-{q}"
            print(f"{key}  {spec['sha256'][key]}  local formula differences {differences}")
    print("All 12 baseline tables reconstructed.")
