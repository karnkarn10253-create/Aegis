"""Cross-platform OpenCLIP engine supporting NVIDIA CUDA, Apple Silicon MPS, and CPU."""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
HF_CACHE_DIR = MODELS_DIR / "hf_cache"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if any(HF_CACHE_DIR.glob("models--*")):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import open_clip

from .config import detect_compute_device

AESTHETIC_AXES: Dict[str, Tuple[List[str], List[str]]] = {
    "composition": (
        [
            "a masterfully composed professional photograph with balanced framing and clean background",
            "award winning photography with strong visual composition and pleasing rule of thirds",
            "well-framed editorial photo with intentional subject placement and depth",
        ],
        [
            "an awkwardly framed snapshot with cluttered distracting background and cropped limbs",
            "a crooked accidental snapshot with poor composition and messy framing",
            "an uncomposed test shot taken while adjusting the camera",
        ],
    ),
    "lighting": (
        [
            "a photograph with beautiful flattering natural lighting, cinematic mood and rich tones",
            "professional photography with gorgeous golden light, balanced shadows and highlights",
            "atmospheric well-lit photo with pleasing color harmony and glowing subject",
        ],
        [
            "a photo with harsh unflattering lighting, muddy colors and flat dull exposure",
            "a badly lit overexposed or dimly lit snapshot with poor contrast",
            "a washed out dull photograph with ugly mixed lighting",
        ],
    ),
    "moment": (
        [
            "an authentic emotional candid photograph with a natural flattering expression and great timing",
            "an engaging memorable portrait or event moment full of life and emotion",
            "a captivating decisive moment photograph with graceful pose and genuine connection",
        ],
        [
            "an unflattering awkward candid moment, mid-blink or awkward facial expression",
            "a dull unremarkable filler shot with stiff awkward posture or subject looking away",
            "an accidental shutter press of the floor, wall, or people's backs",
        ],
    ),
    "quality": (
        [
            "a crisp sharp high-end DSLR photograph by a professional photographer",
            "a stunning gallery-quality photograph with clean focus and beautiful bokeh",
        ],
        [
            "a blurry out of focus amateur snapshot with motion blur and camera shake",
            "a low quality unusable rejected photo",
        ],
    ),
}


@dataclass
class AestheticResult:
    aesthetic_score: float
    composition_score: float
    lighting_score: float
    moment_score: float
    pro_look_score: float

    def to_dict(self) -> Dict:
        return asdict(self)


class AestheticEngine:
    """Runs OpenCLIP on CUDA (NVIDIA), MPS (Apple Silicon M1/M2/M3/M4), or CPU."""

    def __init__(
        self,
        model_name: str = "ViT-L-14",
        pretrained: str = "laion2b_s32b_b82k",
        batch_size: Optional[int] = None,
    ):
        self.model_name = model_name
        self.pretrained = pretrained
        self.device, self.device_label = detect_compute_device()
        # Use FP16 on CUDA; keep FP32 on Apple MPS & CPU for maximum numerical stability
        self.use_fp16 = self.device == "cuda"
        self.batch_size = batch_size or (24 if self.device == "cuda" else 16 if self.device == "mps" else 8)

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            cache_dir=str(HF_CACHE_DIR),
        )
        self.model = self.model.to(self.device)
        if self.use_fp16:
            self.model = self.model.half()
        self.model.eval()

        self.tokenizer = open_clip.get_tokenizer(model_name)
        self._axis_embeds: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._encode_prompts()

    def _encode_prompts(self) -> None:
        with torch.no_grad():
            for axis, (pos_list, neg_list) in AESTHETIC_AXES.items():
                pos_tok = self.tokenizer(pos_list).to(self.device)
                neg_tok = self.tokenizer(neg_list).to(self.device)

                pos_f = self.model.encode_text(pos_tok).float()
                pos_f = pos_f / pos_f.norm(dim=-1, keepdim=True)
                pos_mean = pos_f.mean(dim=0, keepdim=True)
                pos_mean = pos_mean / pos_mean.norm(dim=-1, keepdim=True)

                neg_f = self.model.encode_text(neg_tok).float()
                neg_f = neg_f / neg_f.norm(dim=-1, keepdim=True)
                neg_mean = neg_f.mean(dim=0, keepdim=True)
                neg_mean = neg_mean / neg_mean.norm(dim=-1, keepdim=True)

                self._axis_embeds[axis] = (pos_mean, neg_mean)

    def encode_and_score(
        self,
        image_paths: List[str],
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[np.ndarray, List[AestheticResult]]:
        total = len(image_paths)
        if total == 0:
            return np.zeros((0, 512), dtype=np.float32), []

        all_embeds: List[np.ndarray] = []
        all_results: List[AestheticResult] = []
        logit_scale = 26.0

        with torch.no_grad():
            for start in range(0, total, self.batch_size):
                batch_paths = image_paths[start : start + self.batch_size]
                tensors = []
                for p in batch_paths:
                    with Image.open(p) as im:
                        tensors.append(self.preprocess(im.convert("RGB")))

                batch_t = torch.stack(tensors, dim=0).to(self.device)
                if self.use_fp16:
                    batch_t = batch_t.half()

                feats = self.model.encode_image(batch_t).float()
                feats = feats / feats.norm(dim=-1, keepdim=True)

                axis_scores: Dict[str, np.ndarray] = {}
                for axis, (pos_e, neg_e) in self._axis_embeds.items():
                    sim_pos = (feats @ pos_e.T).squeeze(-1)
                    sim_neg = (feats @ neg_e.T).squeeze(-1)
                    diff = (sim_pos - sim_neg) * logit_scale
                    probs = torch.sigmoid(diff) * 100.0
                    axis_scores[axis] = probs.cpu().numpy()

                all_embeds.append(feats.cpu().numpy().astype(np.float32))

                for i in range(len(batch_paths)):
                    comp = float(axis_scores["composition"][i])
                    light = float(axis_scores["lighting"][i])
                    moment = float(axis_scores["moment"][i])
                    qual = float(axis_scores["quality"][i])
                    overall = 0.30 * comp + 0.25 * light + 0.25 * moment + 0.20 * qual
                    all_results.append(
                        AestheticResult(
                            aesthetic_score=round(overall, 1),
                            composition_score=round(comp, 1),
                            lighting_score=round(light, 1),
                            moment_score=round(moment, 1),
                            pro_look_score=round(qual, 1),
                        )
                    )

                if progress_cb:
                    progress_cb(min(start + len(batch_paths), total), total)

        embeddings = np.concatenate(all_embeds, axis=0)
        return embeddings, all_results
