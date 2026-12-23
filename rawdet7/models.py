"""One detector interface for the exportable starter and the paper architectures."""
import hashlib
from pathlib import Path

import torch
from torch import nn

from .data import CLASSES

CONFIGS = {
    "frcnn": "faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py",
    "paa": "paa/paa_r50_fpn_1x_coco.py",
    "retina": "retinanet/retinanet_r50_fpn_1x_coco.py",
    "gdino": "mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg.py",
}
GDINO_URL = ("https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/"
             "grounding_dino_swin-t_pretrain_obj365_goldg/"
             "grounding_dino_swin-t_pretrain_obj365_goldg_20231122_132602-4ea751ce.pth")
GDINO_SHA256 = "4ea751cecb6741437290a1352a1561af365084672ffea1b2115070b07bcce134"
BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gdino_weights():
    # The official legacy checkpoint contains pickled training metadata.
    # Only open this exact file after validating the complete digest.
    path = Path(torch.hub.get_dir()) / "checkpoints" / Path(GDINO_URL).name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        torch.hub.download_url_to_file(GDINO_URL, str(path), hash_prefix=GDINO_SHA256)
    if sha256(path) != GDINO_SHA256:
        raise ValueError(f"Incorrect official checkpoint digest at {path}")
    return torch.load(path, map_location="cpu", weights_only=False)["state_dict"]


def starter(pretrained):
    from torchvision.models import ResNet50_Weights
    from torchvision.models.detection.transform import GeneralizedRCNNTransform

    class AlreadyResized(GeneralizedRCNNTransform):
        def resize(self, image, target=None):
            return image, target

    # Build the same FrozenBatchNorm backbone when restoring a checkpoint.
    from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
    from torchvision.models.detection.faster_rcnn import FasterRCNN
    backbone = resnet_fpn_backbone(
        backbone_name="resnet50", weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None,
        trainable_layers=3)
    model = FasterRCNN(backbone, num_classes=len(CLASSES) + 1)
    model.transform = AlreadyResized(800, 1333, model.transform.image_mean, model.transform.image_std)
    return model


def initialize_resnet(backbone, four):
    from torchvision.models import ResNet50_Weights

    state = ResNet50_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)
    for k in ("fc.weight", "fc.bias"):
        del state[k]
    if four:
        w = state["conv1.weight"]
        state["conv1.weight"] = torch.cat((w[:, :1], w[:, 1:2] / 2, w[:, 1:2] / 2, w[:, 2:]), dim=1)
    backbone.load_state_dict(state, strict=True)
    print(f"Loaded {len(state)} ImageNet1K V1 tensors into ResNet50, excluding fc.weight and fc.bias."
          + (" Split green stem weights equally between G1 and G2." if four else ""))


class MMDetector(nn.Module):
    """Use stock MMDetection 3.3 model definitions. Its loader and runner are unnecessary."""
    def __init__(self, name, four, initialize):
        super().__init__()
        import mmdet
        from mmengine.config import Config
        from mmdet.registry import MODELS
        from mmdet.utils import register_all_modules

        register_all_modules()
        path = Path(mmdet.__file__).parent / ".mim" / "configs" / CONFIGS[name]
        cfg = Config.fromfile(str(path)).model
        cfg.data_preprocessor.bgr_to_rgb = False  # already RGB
        cfg.backbone.init_cfg = None
        self.gdino = name == "gdino"
        self.four = four
        if self.gdino:
            from huggingface_hub import snapshot_download
            cfg.language_model.name = snapshot_download(
                "google-bert/bert-base-uncased", revision=BERT_REVISION,
                allow_patterns=["config.json", "model.safetensors", "tokenizer*.json", "vocab.txt"])
            cfg.encoder.num_cp = 0
            cfg.backbone.with_cp = False
            cfg.test_cfg.max_per_img = 100
        else:
            head = cfg.roi_head.bbox_head if name == "frcnn" else cfg.bbox_head
            head.num_classes = len(CLASSES)
            if four:
                cfg.backbone.in_channels = 4
                # MMEngine's image preprocessor accepts only one or three
                # normalization channels. Normalize RGGB before it pads.
                for field in ("mean", "std"):
                    rgb = cfg.data_preprocessor[field]
                    values = torch.tensor([rgb[0], rgb[1], rgb[1], rgb[2]])
                    self.register_buffer(field, values.reshape(4, 1, 1), persistent=False)
                    cfg.data_preprocessor[field] = None
        self.net = MODELS.build(cfg)
        if self.gdino:
            if initialize:
                self.net.load_state_dict(gdino_weights(), strict=True)
            self.net.requires_grad_(False)
        elif initialize:
            self.net.init_weights()
            initialize_resnet(self.net.backbone, four)

    def to(self, *args, **kwargs):
        # Parent Module.to moves tensors but skips MMEngine's device bookkeeping.
        super().to(*args, **kwargs)
        self.net.data_preprocessor.to(*args, **kwargs)
        return self

    def train(self, mode=True):
        super().train(mode)
        if self.gdino and mode:
            # The root flag selects the training loss / denoising branch.
            # Frozen submodules stay in eval, preventing dropout and BN updates.
            for child in self.net.children():
                child.eval()
        return self

    def forward(self, images, targets=None):
        from mmengine.structures import InstanceData
        from mmdet.structures import DetDataSample

        samples = []
        for i, x in enumerate(images):
            shape = tuple(x.shape[-2:])
            sample = DetDataSample(metainfo=dict(ori_shape=shape, img_shape=shape, scale_factor=(1., 1.)))
            if self.gdino:
                sample.text = CLASSES
                sample.custom_entities = True
            if targets is not None:
                sample.gt_instances = InstanceData(bboxes=targets[i]["boxes"],
                                                   labels=targets[i]["labels"] - 1)
            samples.append(sample)
        inputs = [x * 255 for x in images]
        if self.four:
            inputs = [(x - self.mean) / self.std for x in inputs]
        batch = self.net.data_preprocessor(
            {"inputs": inputs, "data_samples": samples}, training=self.training)
        if targets is not None:
            losses = self.net(**batch, mode="loss")
            return {key: sum(v.mean() for v in val) if isinstance(val, list) else val.mean()
                    for key, val in losses.items() if "loss" in key}
        samples = self.net(**batch, mode="predict")
        return [dict(boxes=s.pred_instances.bboxes, labels=s.pred_instances.labels + 1,
                     scores=s.pred_instances.scores) for s in samples]


def build(name, mode, initialize):
    if name == "starter":
        return starter(initialize)
    return MMDetector(name, mode == "rggb", initialize)
