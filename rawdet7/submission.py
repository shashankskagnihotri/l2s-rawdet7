"""Export an RGB detector and assemble the three challenge models."""
import json
import os
import zipfile
from pathlib import Path

import onnx
from onnx import external_data_helper
import torch
from torch.nn import functional as F

from .data import PublicSplit, files
from .imaging import Quantizer, decode, planes
from .models import build, sha256


class ExportAdapter(torch.nn.Module):
    """Dynamic native input geometry -> resized detector -> native xyxy boxes."""
    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def forward(self, image):
        hw = torch._shape_as_tensor(image)[-2:].to(torch.float32)
        scale = torch.minimum(800 / hw.min(), 1333 / hw.max())
        new_hw = (hw * scale + 0.5).to(torch.long)
        x = F.interpolate(image, size=(new_hw[0], new_hw[1]), mode="nearest")
        pred, = self.detector([x[0]])
        ratio = (hw / new_hw).flip(0).repeat(2)
        boxes = (pred["boxes"] * ratio).clamp(min=0)
        boxes = torch.minimum(boxes, hw.flip(0).repeat(2))
        return torch.cat((boxes, pred["scores"][:, None], pred["labels"][:, None].float()), dim=1)


def check_model(path):
    model = onnx.load(path, load_external_data=False)
    if any(external_data_helper.uses_external_data(t) for t in external_data_helper._get_all_tensors(model)):
        raise ValueError(f"{path}: external data is forbidden")
    if model.functions or model.training_info or any(op.domain not in ("", "ai.onnx")
                                                     for op in model.opset_import):
        raise ValueError(f"{path}: standard inference operators only")
    onnx.checker.check_model(model)
    inp, = model.graph.input
    output, = model.graph.output
    for value, rank in ((inp, 4), (output, 2)):
        t = value.type.tensor_type
        if t.elem_type != onnx.TensorProto.FLOAT or len(t.shape.dim) != rank:
            raise ValueError(f"{path}: wrong tensor type or rank")
    n, c, h, w = inp.type.tensor_type.shape.dim
    if n.dim_value != 1 or c.dim_value != 3 or h.HasField("dim_value") or w.HasField("dim_value"):
        raise ValueError(f"{path}: expected dynamic 1x3xHxW")
    cols = output.type.tensor_type.shape.dim[1]
    if cols.HasField("dim_value") and cols.dim_value != 6:
        raise ValueError(f"{path}: expected Nx6 output")


def export(args):
    from .run import restore
    state = restore(args.checkpoint)
    cfg = state["config"]
    if cfg["mode"] != "challenge" or cfg["model"] != "starter":
        raise ValueError("This adapter expects a challenge-mode starter checkpoint")
    detector = build("starter", "challenge", initialize=False)
    detector.load_state_dict(state["model"], strict=True)
    quantizer = Quantizer("challenge", cfg["bits"], cfg["gamma"])
    quantizer.load_state_dict(state["quantizer"], strict=True)
    # An actual public image provides the trace input, without any ground truth or identifier.
    data = PublicSplit(args.data, "val")
    im = data.images[0]
    raw = decode(files(data.root, data.split, im)[0], im)
    image = quantizer(planes(raw, im["data"]), im)[None]
    wrapper = ExportAdapter(detector).eval()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    temp = args.out.with_suffix(".tmp.onnx")
    torch.onnx.export(wrapper, image, str(temp), input_names=["image"], output_names=["detections"],
                      dynamic_axes={"image": {2: "height", 3: "width"}, "detections": {0: "count"}},
                      opset_version=17)
    check_model(temp)
    os.replace(temp, args.out)
    print(f"{cfg['bits']}-bit model, gamma={cfg['gamma']}, sha256={sha256(args.out)}")


def package(args):
    md = json.loads(args.metadata.read_text(encoding="utf-8"))
    fields = {"method", "training_data", "pretrained", "compute"}
    if not isinstance(md, dict) or set(md) != fields or not all(
            isinstance(v, str) and v.isprintable() and v.strip() for v in md.values()):
        raise ValueError(f"Expected nonempty printable text fields {sorted(fields)}")
    meta = json.dumps(md).encode()
    models = [Path(args.models, f"{b}.onnx") for b in (4, 6, 8)]
    if len(meta) > 16384 or sum(p.stat().st_size for p in models) + len(meta) > 3 * 1024**3:
        raise ValueError("Package exceeds metadata (16 KiB) or model bundle (3 GiB) limit")
    for path in models:
        check_model(path)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.out.with_suffix(".tmp.zip")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("metadata.json", meta)
        for path in models:
            z.write(path, path.name)
    if tmp.stat().st_size > 3 * 1024**3:
        raise ValueError("ZIP exceeds 3 GiB")
    os.replace(tmp, args.out)
    print(f"{args.out}: sha256={sha256(args.out)}")


class ONNXDetector(torch.nn.Module):
    """Run a local export using the server tensor contract and CPU provider."""
    def __init__(self, path):
        super().__init__()
        import onnxruntime as rt
        check_model(path)
        opts = rt.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        self.session = rt.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.inp, = self.session.get_inputs()

    def forward(self, images):
        x, = images
        rows, = self.session.run(None, {self.inp.name: x[None].contiguous().numpy()})
        if rows.ndim != 2 or rows.shape[1] != 6 or len(rows) > 700:
            raise ValueError(f"Invalid ONNX output {rows.shape}")
        rows = torch.from_numpy(rows)
        return [dict(boxes=rows[:, :4], scores=rows[:, 4], labels=rows[:, 5])]


def validate_onnx(args):
    from importlib.metadata import version
    from .run import predict, provenance, run_dir
    gamma = json.loads(args.gamma_file.read_text())[str(args.bits)]
    quantizer = Quantizer("challenge", args.bits, gamma)
    data = PublicSplit(args.data, "val")
    cfg = dict(**provenance("onnx", "cpu"), onnx_sha256=sha256(args.onnx),
               runtime=version("onnxruntime"), bits=args.bits, gamma=gamma, mode="challenge", source="combined",
               data=str(args.data.resolve()), val_sha256=data.sha256)
    with run_dir(args.out, cfg):
        model = ONNXDetector(args.onnx)

        def frame(i, im):
            raw = decode(files(data.root, data.split, im)[0], im)
            return planes(raw, im["data"])

        predict(data.coco(), frame, model, quantizer, "cpu", args.out)
