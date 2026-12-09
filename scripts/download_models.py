"""Download MediaPipe face models and pre-cache OpenCLIP weights locally for 100% offline use."""
from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS_DIR = ROOT / "models"
HF_CACHE = MODELS_DIR / "hf_cache"

MEDIAPIPE_FILES = {
    "blaze_face_short_range.tflite": (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    ),
}


def models_are_ready() -> bool:
    """Return True if both MediaPipe models and at least one OpenCLIP model are cached locally."""
    mp_ok = all((MODELS_DIR / f).exists() and (MODELS_DIR / f).stat().st_size > 10_000 for f in MEDIAPIPE_FILES)
    clip_ok = HF_CACHE.exists() and any(HF_CACHE.glob("models--*"))
    return mp_ok and clip_ok


def download_all(
    clip_model: Optional[str] = None,
    clip_pretrained: Optional[str] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> None:
    from culler.config import default_clip_spec

    if not clip_model or not clip_pretrained:
        auto_m, auto_p = default_clip_spec()
        clip_model = clip_model or auto_m
        clip_pretrained = clip_pretrained or auto_p

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE)
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    # Ensure online mode during explicit download
    os.environ.pop("HF_HUB_OFFLINE", None)

    def emit(pct: float, msg: str) -> None:
        print(msg, flush=True)
        if progress_cb:
            progress_cb(pct, msg)

    for idx, (fname, url) in enumerate(MEDIAPIPE_FILES.items()):
        dst = MODELS_DIR / fname
        if dst.exists() and dst.stat().st_size > 10_000:
            emit(0.15 * (idx + 1), f"[OK] {fname} มีอยู่แล้ว ({dst.stat().st_size // 1024} KB)")
            continue
        emit(0.10 * (idx + 1), f"กำลังดาวน์โหลดโมเดลตรวจใบหน้า {fname}...")
        urllib.request.urlretrieve(url, dst)
        emit(0.15 * (idx + 1), f"[OK] บันทึก {fname} เรียบร้อย ({dst.stat().st_size // 1024} KB)")

    size_hint = "~1.7 GB" if "ViT-L" in clip_model else "~600 MB"
    emit(0.40, f"กำลังดาวน์โหลดโมเดล AI OpenCLIP {clip_model} ({size_hint}) กรุณารอสักครู่...")
    import open_clip

    open_clip.create_model_and_transforms(
        clip_model, pretrained=clip_pretrained, cache_dir=str(HF_CACHE)
    )
    emit(1.0, "[OK] ดาวน์โหลดโมเดล AI ทั้งหมดเสร็จสมบูรณ์ พร้อมใช้งานออฟไลน์ 100%!")


if __name__ == "__main__":
    download_all()
