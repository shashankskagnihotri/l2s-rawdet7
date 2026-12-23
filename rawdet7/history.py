"""Published detection metrics and the authors' plotting data. No ML dependencies."""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent / "results"
FIELDS = "source model train val input bits method mAP AP50 AP75 AP95".split()


def read_csv(name):
    with (ROOT / name).open(newline="", encoding="utf-8-sig") as file:
        yield from csv.DictReader(file)


def record(row, source, model, train, val, modality, bits, method):
    metrics = [float(row[k]) if k in row else None for k in FIELDS[7:]]
    if any(v is not None and not 0 <= v <= 1 for v in metrics):
        raise ValueError(f"Bad metric in {source}: {row}")
    return dict(zip(FIELDS, [source, model, train, val, modality, int(bits), method, *metrics], strict=True))


def records():
    methods = {None: "linear", "1_gamma": "gamma1", "2_gamma": "gamma2",
               "5_gamma": "gamma5", "log": "log", "log_gamma": "loggamma"}
    for kind in ("combined", "individual"):
        for row in read_csv(f"results_summary_{kind}.csv"):
            if not any(row.values()):  # both source files have one empty line of delimiters
                continue
            match = re.fullmatch(r"(frcnn|paa|retina)_(\w+?)_(?:srgb|(\d+)_bit(?:_(.+))?)",
                                 row["name"].lower())
            if not match:
                raise ValueError(row)
            model, val, bits, method = match.groups()
            yield record(row, kind, model, val if kind == "individual" else "combined", val,
                         "raw" if bits else "srgb", bits or 8, methods[method] if bits else "srgb")
    for table, model in (("table2", "gdino"), ("table4", "frcnn")):
        for row in read_csv(f"{table}.csv"):
            method = row["method"]
            train = "frozen" if model == "gdino" and method in ("srgb", "linear", "log") else "combined"
            yield record(row, table, model, train, "combined", row["input"], row["bits"], method)
    # Earlier precision for 17 of the 19 Table 2 entries, kept separately.
    for row in read_csv("all_zero_shot.csv"):
        method = {"sRGB": "srgb", "Linear": "linear", "Log": "log",
                  r"$\gamma$": "gamma1", r"Log + $\gamma$": "loggamma"}[row["Method"]]
        bits = 8 if method == "srgb" else int(row["Quantization"].split("-")[0])
        train = "combined" if "gamma" in method else "frozen"
        yield record(row, "gdino_csv", "gdino", train, "combined",
                     "srgb" if method == "srgb" else "raw", bits, method)


def query(args):
    rows = [r for r in records() if all(getattr(args, field) in (None, r[field]) for field in FIELDS[:7])]
    if not rows:
        raise SystemExit("No matching historical records.")
    if args.format == "json":
        print(json.dumps(rows, indent=2))
    else:
        writer = csv.DictWriter(sys.stdout, FIELDS, delimiter="," if args.format == "csv" else "\t")
        writer.writeheader()
        writer.writerows(rows)


def configure(parser):
    for field in FIELDS[:7]:
        parser.add_argument("--" + field, type=int if field == "bits" else str)
    parser.add_argument("--format", choices=["tsv", "csv", "json"], default="tsv")
    parser.set_defaults(run=query)
