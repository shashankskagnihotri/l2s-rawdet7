"""Generate lossless transition codes from a calibrated three-depth gamma file."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rawdet7.imaging import Quantizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamma-file", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    gamma = json.loads(args.gamma_file.read_text())
    spec = dict(gamma={}, torch=str(torch.__version__), first_code={}, sha256={})
    torch.set_num_threads(1)
    for q in (4, 6, 8):
        quantizer = Quantizer("challenge", q, gamma[str(q)])
        spec["gamma"][str(q)] = quantizer.exponent.item()
        for n in (10, 12, 14, 24):
            key = f"{n}-{q}"
            values = quantizer.formula(n).numpy()
            starts = np.searchsorted(values, np.arange(1 << q, dtype=np.uint8))
            spec["first_code"][key] = starts.tolist()
            spec["sha256"][key] = hashlib.sha256(values.tobytes()).hexdigest()
    with args.out.open("x") as f:
        json.dump(spec, f, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
