"""CLI entry point. Querying the paper results only needs Python."""
import argparse
from pathlib import Path

from . import history
from .data import SENSORS


def main():
    parser = argparse.ArgumentParser(prog="python -m rawdet7")
    subs = parser.add_subparsers(dest="cmd", required=True)
    history.configure(subs.add_parser("results"))
    compare = subs.add_parser("compare")
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument("--runs", nargs=3, type=Path, required=True, metavar=("VAL4", "VAL6", "VAL8"))
    compare.add_argument("--quantizer", type=Path, help="Require these exact bins (default: log + gamma)")
    for name in ("audit", "train", "validate", "zero-shot", "reference", "export", "package", "validate-onnx", "lut"):
        p = subs.add_parser(name)
        if name in ("audit", "train", "validate", "zero-shot", "export", "validate-onnx"):
            p.add_argument("--data", type=Path, required=True, help="Extracted RawDet-7 root")
        if name not in ("audit", "lut"):
            p.add_argument("--out", type=Path, required=True)
        if name in ("train", "validate", "zero-shot", "reference"):
            p.add_argument("--device", default="cuda")
        if name in ("train", "validate", "zero-shot"):
            p.add_argument("--source", choices=["combined", *SENSORS], default="combined")
        if name in ("validate", "export"):
            p.add_argument("--checkpoint", type=Path, required=True)
        if name in ("train", "zero-shot"):
            p.add_argument("--bits", type=int, choices=[4, 6, 8, 12], required=True)
        if name in ("train", "validate-onnx"):
            g = p.add_mutually_exclusive_group()
            g.add_argument("--quantizer", type=Path, help="Custom bin boundaries (default: log + gamma)")
            g.add_argument("--gamma-file", type=Path)
            g.add_argument("--gamma", type=float)
        if name == "validate-onnx":
            p.add_argument("--onnx", type=Path, required=True)
            p.add_argument("--bits", type=int, choices=[4, 6, 8], required=True)
        elif name == "lut":
            p.add_argument("--gamma-file", type=Path, required=True)
        elif name == "train":
            p.add_argument("--mode", default="challenge", choices=[
                "challenge", "linear", "log", "gamma1", "gamma2", "gamma5", "loggamma",
                "rggb", "srgb", "srgb-gamma", "srgb-loggamma"])
            p.add_argument("--model", default="starter", choices=["starter", "frcnn", "paa", "retina", "gdino"])
            p.add_argument("--batch", type=int, default=16)
            p.add_argument("--epochs", type=int)
            p.add_argument("--workers", type=int, default=4)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--resume", type=Path)
        elif name == "zero-shot":
            p.add_argument("--mode", choices=["srgb", "linear", "log"], required=True)
            p.set_defaults(checkpoint=None)
        elif name == "reference":
            p.add_argument("--coco", type=Path, required=True)
            p.add_argument("--srgb-dir", type=Path, required=True)
            p.add_argument("--mapping", type=Path, required=True)
            p.add_argument("--workers", type=int, default=1)
        elif name == "package":
            p.add_argument("--models", type=Path, required=True)
            p.add_argument("--metadata", type=Path, required=True)
            p.add_argument("--quantizer", type=Path, help="Custom bin boundaries (default: log + gamma)")
    args = parser.parse_args()
    if args.cmd == "results":
        return args.run(args)
    if args.cmd == "compare":
        from .score import compare
        return compare(args)
    if args.cmd == "audit":
        from .data import audit
        return audit(args.data)
    if args.cmd == "lut":
        from .imaging import verify_lut
        return verify_lut(args.gamma_file)
    if args.cmd == "validate-onnx":
        from .submission import validate_onnx
        return validate_onnx(args)
    if args.cmd in ("export", "package"):
        from . import submission
        return getattr(submission, args.cmd)(args)
    from . import run
    if args.cmd == "train" and args.epochs is None:
        args.epochs = 50 if args.model == "gdino" else 140
    return getattr(run, "validate" if args.cmd == "zero-shot" else args.cmd)(args)


if __name__ == "__main__":
    main()
