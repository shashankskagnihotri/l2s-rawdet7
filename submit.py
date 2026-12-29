"""Pack predictions.zip for scoring and reproduction.zip for later replay.

Starter: python submit.py --runs runs --out entries/v1
Custom:  python submit.py --predictions predictions --reproduction snapshot --out entries/v1
SHA256SUMS lists the SHA-256 digest of each ZIP. See SUBMISSION.md for the layout.
No file is uploaded.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile
import zipfile

from prediction_zip import DEPTHS, pack, require, sha, unique_object


ROOT = Path(__file__).resolve().parent
# Restrict automatic collection to the starter's own inference and training modules.
MODULES = ("__init__.py", "__main__.py", "calibration.json", "codec.py", "data.py", "history.py",
           "imaging.py", "lut.json", "models.py", "run.py", "score.py", "submission.py")


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def regular(path):
    require(not path.is_symlink() and path.is_file(), f"Expected a regular file: {path}")
    return path


def starter(runs):
    """Match the submitted code and checkpoint bytes to each predict.py run."""
    files = {"code/" + name: ROOT / name for name in ("predict.py", "prediction_zip.py")}
    files.update({"code/rawdet7/" + name: ROOT / "rawdet7" / name for name in MODULES})
    files["requirements.txt"] = ROOT / "requirements.txt"
    hashes = {name: sha(regular(src)) for name, src in files.items()}
    code = {name: hashes["code/rawdet7/" + name] for name in MODULES}
    inputs = {}
    commands = [
        "# Replay this entry", "",
        "Inspect the source and checkpoints first. Use a fresh isolated Linux environment.",
        "Check config/predict-*.json for the recorded package versions, hardware and seeds.",
        "The training settings and quantizer are in config/train-*.json and the checkpoints.",
        "Point INPUTS at the separately approved download with its original readers.", "",
        "```bash", "set -e", "python -m pip install -r requirements.txt",
        'export PYTHONPATH="${INPUTS:?Set INPUTS to the approved input directory}"'
    ]
    for b in DEPTHS:
        run = runs / f"predict-{b}"
        train = runs / f"train-{b}"
        inputs[b] = regular(run / f"{b}.jsonl")
        info = json.loads(regular(run / "run.json").read_bytes(), object_pairs_hook=unique_object)
        cfg = json.loads(regular(train / "run.json").read_bytes(), object_pairs_hook=unique_object)
        require(info["bits"] == cfg["bits"] == int(b) and info["model"] == cfg["model"] == "starter"
                and cfg["mode"] == "challenge", f"{b}-bit run mismatch")
        require(info["code"] == code and info["predictor"] == hashes["code/predict.py"]
                and info["packer"] == hashes["code/prediction_zip.py"],
                f"Restore the exact {b}-bit inference source or use a custom snapshot")
        checkpoint = f"models/{b}/latest.pt"
        files[checkpoint] = regular(train / "latest.pt")
        hashes[checkpoint] = info["checkpoint"]
        cfg.pop("data", None)  # Do not repeat the local dataset path in the text config.
        files[f"config/train-{b}.json"] = encode(cfg)
        files[f"config/predict-{b}.json"] = encode(info)
        readers = info["inputs"].keys() & {"read_raw.py", "read_images.py"}
        require(len(readers) == 1, f"Unknown {b}-bit input reader")
        raw = ' --raw-root "$INPUTS"' if "read_raw.py" in readers else ""
        device = "cpu" if info["device"] == "cpu" else "cuda"
        commands.append(f"python code/predict.py{raw} --device {device} --bits {b} "
                        f"--checkpoint {checkpoint} --out replay/{b}")
    commands += ["python code/prediction_zip.py --four replay/4/4.jsonl --six replay/6/6.jsonl "
                 "--eight replay/8/8.jsonl --out predictions.zip", "```", ""]
    files["REPRODUCE.md"] = "\n".join(commands).encode()
    return inputs, files, hashes


def custom(predictions, root):
    """Read only a deliberately staged source tree. Never follow symbolic links."""
    require(not root.is_symlink() and root.is_dir(), "Use a dedicated reproduction directory")
    dirs = {"code", "config", "models"}
    required = {"requirements.txt", "REPRODUCE.md"}
    require({p.name for p in root.iterdir()} == dirs | required,
            f"Expected only {sorted(dirs | required)} in {root}")
    files = {name: regular(root / name) for name in required}
    forbidden = {".pem", ".key", ".p12", ".pfx", ".env", ".pyc", ".zip", ".tar", ".gz", ".jsonl",
                 ".raw", ".dng", ".npy", ".npz", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}

    def collect(folder):
        require(not folder.is_symlink() and folder.is_dir(), f"Invalid directory: {folder}")
        for path in folder.iterdir():
            name = path.name.lower()
            require(not path.is_symlink() and not name.startswith(".") and "\\" not in name
                    and ":" not in name and not any(ord(c) < 32 for c in name)
                    and name not in {"__pycache__", "venv", "node_modules", "datasets", "l2s-inputs",
                                     "credentials.json", "token.json", "secrets.json", "id_rsa", "id_ed25519"}
                    and path.suffix.lower() not in forbidden, f"Remove from the snapshot: {path}")
            if path.is_dir():
                collect(path)
            else:
                files[path.relative_to(root).as_posix()] = regular(path)

    for name in dirs:
        collect(root / name)
    require({p.name for p in (root / "models").iterdir()} == set(DEPTHS),
            "Use models/4, models/6 and models/8")
    inputs = {b: regular(predictions / f"{b}.jsonl") for b in DEPTHS}
    return inputs, files, {}


def reproduction(out, digest, files, expected):
    models = {b: sorted(k for k in files if k.startswith(f"models/{b}/")) for b in DEPTHS}
    for prefix in ("code/", "config/", *(f"models/{b}/" for b in DEPTHS)):
        require(any(k.startswith(prefix) and (len(v) if isinstance(v, bytes) else v.stat().st_size)
                    for k, v in files.items()), f"Missing content under {prefix}")
    index = {}
    with zipfile.ZipFile(out, "x", allowZip64=True) as archive:
        # A range read of the first, uncompressed member binds the two uploads.
        archive.writestr(zipfile.ZipInfo("predictions.sha256"), (digest + "\n").encode("ascii"))
        for name, src in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100600 << 16
            data = isinstance(src, bytes)
            info.file_size = len(src) if data else regular(src).stat().st_size
            if name in ("requirements.txt", "REPRODUCE.md"):
                require(info.file_size > 0, f"Empty {name}")
            check = hashlib.sha256()
            with (io.BytesIO(src) if data else src.open("rb")) as source, archive.open(info, "w") as dst:
                for chunk in iter(lambda: source.read(1024**2), b""):
                    dst.write(chunk)
                    check.update(chunk)
            checksum = check.hexdigest()
            if name in expected:
                require(checksum == expected[name], f"{name} differs from the inference run")
            index[name] = dict(sha256=checksum, bytes=info.file_size)
        manifest = dict(schema="l2s-reproduction-v1", predictions_sha256=digest, models=models, files=index)
        archive.writestr(zipfile.ZipInfo("manifest.json"), encode(manifest))
    return sha(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--runs", type=Path, help="Starter train-{4,6,8} and predict-{4,6,8} parent")
    group.add_argument("--predictions", type=Path, help="Custom 4.jsonl, 6.jsonl and 8.jsonl parent")
    parser.add_argument("--reproduction", type=Path, help="Custom snapshot directory, with --predictions")
    parser.add_argument("--out", type=Path, required=True, help="New directory for both ZIPs and SHA256SUMS")
    args = parser.parse_args()
    if bool(args.predictions) != bool(args.reproduction):
        parser.error("--predictions and --reproduction must be used together")
    if args.out.exists() or args.out.is_symlink():
        parser.error("Choose a new --out directory for each submission")
    inputs, files, expected = starter(args.runs) if args.runs else custom(args.predictions, args.reproduction)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        folder = Path(tmp)
        predictions = pack(inputs, folder / "predictions.zip")
        replay = reproduction(folder / "reproduction.zip", predictions, files, expected)
        # Relative names keep the checksum file usable if the entry directory moves.
        with (folder / "SHA256SUMS").open("x", encoding="ascii", newline="\n") as sums:
            sums.write(f"{predictions}  predictions.zip\n{replay}  reproduction.zip\n")
        folder.rename(args.out)
    print("SHA-256", predictions, "predictions.zip")
    print("SHA-256", replay, "reproduction.zip")
    print(f"Checksums saved to {args.out / 'SHA256SUMS'}. Keep this file locally.")
    print(f"Review both ZIPs in {args.out} before sharing. Nothing has been uploaded.")
    print("Share both privately with the organizer. Submit both links and checksums in one entry.")
    print("https://l2s-workshop.github.io/cvpr2027/team-registration.html?mode=login")


if __name__ == "__main__":
    main()
