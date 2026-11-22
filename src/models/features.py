"""Frozen pretrained backbone feature extraction.

We extract 2048-D ResNet-50 (ImageNet-1k pretrained) global-pooled
features from every overhead crop and every street-level image. The
features are cached to disk per-image, keyed by image path hash, so
re-runs do not pay the forward-pass cost twice.

This is intentionally conservative: at 3-day timescales we cannot
reliably fine-tune a backbone and defend the training recipe. Frozen
features + linear head is honest and reproducible.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from tqdm import tqdm

from src.utils import ensure_dir, get_logger

logger = get_logger(__name__)


_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def _resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


class ResNetExtractor:
    """Frozen pretrained feature extractor. Backbone selectable via config:

      features.backbone: resnet50  -> torchvision ResNet-50 ImageNet-1k V2 (2048-D)
      features.backbone: dinov2_s  -> facebookresearch/dinov2 ViT-S/14 (384-D)
      features.backbone: dinov2_b  -> facebookresearch/dinov2 ViT-B/14 (768-D)
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg["features"]
        self.device = _resolve_device(self.cfg["device"])
        name = self.cfg.get("backbone", "resnet50").lower()
        logger.info("Feature extraction: backbone=%s device=%s", name, self.device)

        if name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2
            backbone = models.resnet50(weights=weights)
            self.feat_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()
            self.transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
            ])
            cache_tag = "resnet50"
        elif name in ("dinov2_s", "dinov2_b"):
            import timm
            timm_name = {
                "dinov2_s": "vit_small_patch14_dinov2.lvd142m",
                "dinov2_b": "vit_base_patch14_dinov2.lvd142m",
            }[name]
            backbone = timm.create_model(timm_name, pretrained=True,
                                         num_classes=0, img_size=224)
            self.feat_dim = {"dinov2_s": 384, "dinov2_b": 768}[name]
            self.transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
            ])
            cache_tag = name
        else:
            raise ValueError(f"Unknown backbone: {name}")

        backbone.eval().to(self.device)
        self.model = backbone
        self.cache_dir = ensure_dir(Path(cfg["paths"]["features_dir"]) / cache_tag)

    def _cache_path(self, img_path: Path) -> Path:
        h = hashlib.sha1(str(img_path).encode("utf-8")).hexdigest()
        return self.cache_dir / f"{h}.npy"

    def extract_one(self, img_path: str | Path) -> np.ndarray | None:
        img_path = Path(img_path)
        cp = self._cache_path(img_path)
        if cp.exists():
            return np.load(cp)
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:  # noqa: BLE001
            logger.warning("Failed to open %s: %s", img_path, e)
            return None
        x = self.transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.model(x).cpu().numpy().astype(np.float32)[0]
        np.save(cp, feat)
        return feat

    def extract_batch(self, paths: list[str | None]) -> np.ndarray:
        """Return a (N, feat_dim) matrix. Missing images get zero vectors
        and a parallel `mask` array is produced by the caller via `None` entries.
        """
        n = len(paths)
        out = np.zeros((n, self.feat_dim), dtype=np.float32)
        for i, p in enumerate(tqdm(paths, desc="features")):
            if p is None:
                continue
            v = self.extract_one(p)
            if v is not None:
                out[i] = v
        return out


def mask_from_paths(paths: list[str | None]) -> np.ndarray:
    return np.array([p is not None for p in paths], dtype=bool)
