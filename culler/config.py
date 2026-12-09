"""Configuration, presets, and cross-platform RAW/hardware defaults for Aegis Photo Culler."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Any, Tuple

# Comprehensive RAW format support across all major camera brands
RAW_EXTENSIONS = {
    ".arw", ".srf", ".sr2",   # Sony
    ".cr3", ".cr2", ".crw",   # Canon
    ".nef", ".nrw",           # Nikon
    ".raf",                   # Fujifilm
    ".orf",                   # Olympus / OM System
    ".rw2", ".raw",           # Panasonic Lumix
    ".dng",                   # Leica / Apple ProRAW / Android / Adobe DNG
    ".pef",                   # Pentax
    ".srw",                   # Samsung
    ".3fr", ".fff",           # Hasselblad
    ".iiq",                   # Phase One
    ".x3f",                   # Sigma
    ".gpr",                   # GoPro
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
SUPPORTED_EXTENSIONS = RAW_EXTENSIONS | IMAGE_EXTENSIONS


def detect_compute_device() -> Tuple[str, str]:
    """Detect best available compute device across Windows (CUDA), macOS (MPS), and CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda", f"NVIDIA {torch.cuda.get_device_name(0)}"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps", "Apple Silicon GPU (MPS)"
    except Exception:
        pass
    return "cpu", "CPU Mode"


def default_clip_spec() -> Tuple[str, str]:
    """Use ViT-L-14 on GPU (CUDA / Apple MPS) and lighter ViT-B-16 on CPU-only machines."""
    dev, _ = detect_compute_device()
    if dev in ("cuda", "mps"):
        return "ViT-L-14", "laion2b_s32b_b82k"
    return "ViT-B-16", "laion2b_s34b_b88k"


@dataclass
class CullingConfig:
    preset: str = "balanced"

    # File scanning
    include_subfolders: bool = False
    include_jpg: bool = True

    # Burst grouping thresholds
    burst_max_seconds: float = 5.0
    burst_extended_seconds: float = 30.0
    burst_similarity_threshold: float = 0.84
    burst_high_similarity_threshold: float = 0.90

    # Sharpness / Blur thresholds (0-100)
    blur_reject_threshold: float = 28.0
    blur_warn_threshold: float = 45.0

    # Face & Eye blink thresholds (MediaPipe blendshape 0.0-1.0)
    eye_blink_threshold: float = 0.52
    min_face_area_ratio: float = 0.0025
    reject_closed_eyes: bool = True

    # Exposure thresholds
    overexposure_pct_reject: float = 22.0
    underexposure_pct_reject: float = 35.0

    # Scoring weights
    weight_sharpness: float = 0.34
    weight_face: float = 0.28
    weight_aesthetic: float = 0.26
    weight_exposure: float = 0.12

    # Overall rating cutoffs
    five_star_cutoff: float = 76.0
    four_star_cutoff: float = 60.0
    three_star_cutoff: float = 46.0

    # Burst runners-up kept as Yellow (3*)
    keep_burst_runners_up: int = 1

    # XMP output options
    write_keywords: bool = False
    backup_existing_xmp: bool = True

    # Model settings (auto-picked based on CUDA / Apple MPS / CPU)
    clip_model_name: str = ""
    clip_pretrained: str = ""
    preview_max_size: int = 1600
    thumb_size: int = 480

    def __post_init__(self) -> None:
        if not self.clip_model_name or not self.clip_pretrained:
            m_name, m_pre = default_clip_spec()
            self.clip_model_name = self.clip_model_name or m_name
            self.clip_pretrained = self.clip_pretrained or m_pre

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_preset(cls, preset: str, overrides: Dict[str, Any] | None = None) -> "CullingConfig":
        presets: Dict[str, Dict[str, Any]] = {
            "strict": {
                "preset": "strict",
                "blur_reject_threshold": 36.0,
                "blur_warn_threshold": 52.0,
                "eye_blink_threshold": 0.46,
                "five_star_cutoff": 80.0,
                "four_star_cutoff": 66.0,
                "three_star_cutoff": 52.0,
                "keep_burst_runners_up": 0,
            },
            "balanced": {
                "preset": "balanced",
                "blur_reject_threshold": 28.0,
                "blur_warn_threshold": 45.0,
                "eye_blink_threshold": 0.52,
                "five_star_cutoff": 76.0,
                "four_star_cutoff": 60.0,
                "three_star_cutoff": 46.0,
                "keep_burst_runners_up": 1,
            },
            "generous": {
                "preset": "generous",
                "blur_reject_threshold": 20.0,
                "blur_warn_threshold": 36.0,
                "eye_blink_threshold": 0.60,
                "five_star_cutoff": 72.0,
                "four_star_cutoff": 53.0,
                "three_star_cutoff": 40.0,
                "keep_burst_runners_up": 2,
            },
        }
        base = presets.get(preset, presets["balanced"]).copy()
        if overrides:
            for k, v in overrides.items():
                if hasattr(cls, k) and v is not None:
                    base[k] = v
        return cls(**base)
