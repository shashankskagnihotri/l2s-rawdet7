"""Generate or execute a deduplicated historical benchmark plan."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from rawdet7.history import records


def plan(args):
    groups = {}
    for row in records():
        if any(value is not None and value != row[field] for field, value in vars(args).items()
               if field in ("model", "input", "source", "train", "val", "bits", "method")):
            continue
        model, mode = row["model"], row["method"]
        if row["input"] == "rggb":
            mode = "rggb"
        if row["input"] == "srgb" and mode != "srgb":
            mode = "srgb-" + mode.removesuffix("1")
        key = (model, row["train"], row["bits"], mode)
        groups.setdefault(key, {}).setdefault(row["val"], []).append(row)
    if not groups:
        raise SystemExit("No historical records match the requested filters.")
    for (model, train, bits, mode), evaluations in groups.items():
        name = f"{model}-{train}-{bits}-{mode}"
        run = args.out / name
        common = ["--device", args.device, "--data", str(args.data)]
        condition = ["--bits", str(bits), "--mode", mode]
        commands = []
        if train != "frozen":
            commands.append(["train", *condition, "--model", model, "--source", train,
                             "--out", str(run / "train"), *common])
        for val in sorted(evaluations):
            evaluate = (["zero-shot", *condition] if train == "frozen" else
                        ["validate", "--checkpoint", str(run / "train" / "latest.pt")])
            commands.append([*evaluate, "--source", val, "--out", str(run / f"val-{val}"), *common])
        yield name, commands, evaluations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--execute", action="store_true", help="Run the full matching selection")
    for field in ("model", "input", "source", "train", "val", "bits", "method"):
        parser.add_argument("--" + field, type=int if field == "bits" else str)
    args = parser.parse_args()
    for name, commands, evaluations in plan(args):
        for command in commands:
            invoke = [sys.executable, "-m", "rawdet7", *command]
            print(shlex.join(invoke), flush=True)
            if args.execute:
                subprocess.run(invoke, check=True)
        if args.execute:
            for val, baselines in evaluations.items():
                metrics = json.loads((args.out / name / f"val-{val}" / "metrics.json").read_text())
                print(json.dumps({"run": name, "val": val, "measured": metrics,
                                  "historical_records": baselines}), flush=True)


if __name__ == "__main__":
    main()
