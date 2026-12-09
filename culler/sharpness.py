"""Subject-aware sharpness (blur) and exposure/lighting analysis."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class SharpnessExposureResult:
    sharpness_score: float          # 0 - 100 (subject/face-aware)
    global_sharpness: float         # 0 - 100 (top-tile frame sharpness)
    face_sharpness: Optional[float] # 0 - 100 (sharpness on primary faces/eyes)
    is_blurry: bool
    exposure_score: float           # 0 - 100
    mean_luminance: float           # 0 - 255
    overexposed_pct: float          # % pixels >= 250
    underexposed_pct: float         # % pixels <= 8
    dynamic_range: float            # p98 - p02 luminance
    face_brightness: Optional[float] = None

    def to_dict(self) -> Dict:
        return asdict(self)


def _compute_patch_sharpness_raw(gray: np.ndarray) -> float:
    """Combine Laplacian variance and Tenengrad (Sobel) gradient magnitude on a normalized patch."""
    if gray.size == 0 or min(gray.shape[:2]) < 16:
        return 0.0

    # Laplacian variance (sensitive to fine focus edges)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    lap_var = float(lap.var())

    # Tenengrad (Sobel gradient energy - more robust to sensor noise than pure Laplacian)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))

    # High-frequency energy ratio via small blur diff
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    hf_energy = float(np.mean(np.abs(gray.astype(np.float32) - blurred.astype(np.float32))))

    # Normalize each component to roughly 0-100 with smooth logarithmic compression
    lap_norm = min(100.0, 18.0 * np.log1p(lap_var / 8.0))
    ten_norm = min(100.0, 16.0 * np.log1p(tenengrad / 60.0))
    hf_norm = min(100.0, 26.0 * np.log1p(hf_energy / 1.2))

    return float(0.45 * lap_norm + 0.35 * ten_norm + 0.20 * hf_norm)


def _grid_subject_sharpness(gray: np.ndarray, rows: int = 5, cols: int = 5) -> float:
    """Compute sharpness on the sharpest tiles so shallow DOF bokeh isn't penalized as blurry."""
    h, w = gray.shape[:2]
    # Standardize analysis resolution so sharpness scores are comparable across camera sizes
    scale = 1000.0 / max(h, w)
    if scale < 1.0:
        gray_std = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        gray_std = gray

    gh, gw = gray_std.shape[:2]
    th, tw = gh // rows, gw // cols
    if th < 24 or tw < 24:
        return _compute_patch_sharpness_raw(gray_std)

    tile_scores: List[float] = []
    for r in range(rows):
        for c in range(cols):
            # Give slight preference to inner tiles (avoid dark corner vignette/edge artifacts)
            tile = gray_std[r * th : (r + 1) * th, c * tw : (c + 1) * tw]
            # Ignore completely flat/blown tiles when computing subject sharpness
            if float(tile.std()) < 4.0:
                tile_scores.append(0.0)
                continue
            tile_scores.append(_compute_patch_sharpness_raw(tile))

    tile_scores.sort(reverse=True)
    # Top 20% sharpest tiles (5 out of 25) represent the in-focus subject plane
    top_k = max(1, len(tile_scores) // 5)
    return float(np.mean(tile_scores[:top_k]))


def _face_region_sharpness(
    gray: np.ndarray,
    face_boxes: List[Tuple[int, int, int, int]],
    eye_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
) -> Optional[float]:
    """Measure sharpness specifically on detected faces/eyes, weighted by face area."""
    h, w = gray.shape[:2]
    scores: List[Tuple[float, float]] = []  # (score, weight)

    # Prefer eye boxes when available (critical for portrait eye-AF verification)
    if eye_boxes:
        for (x1, y1, x2, y2) in eye_boxes:
            x1c, y1c = max(0, x1), max(0, y1)
            x2c, y2c = min(w, x2), min(h, y2)
            if x2c - x1c < 16 or y2c - y1c < 10:
                continue
            crop = gray[y1c:y2c, x1c:x2c]
            # Resize eye crop to standard width=160px for scale-invariant comparison
            target_w = 160
            target_h = max(32, int(crop.shape[0] * (target_w / crop.shape[1])))
            interp = cv2.INTER_AREA if crop.shape[1] > target_w else cv2.INTER_CUBIC
            crop_std = cv2.resize(crop, (target_w, target_h), interpolation=interp)
            area = float((x2c - x1c) * (y2c - y1c))
            scores.append((_compute_patch_sharpness_raw(crop_std), area * 1.5))

    for (x1, y1, x2, y2) in face_boxes:
        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(w, x2), min(h, y2)
        if x2c - x1c < 24 or y2c - y1c < 24:
            continue
        crop = gray[y1c:y2c, x1c:x2c]
        target = 224
        interp = cv2.INTER_AREA if max(crop.shape) > target else cv2.INTER_CUBIC
        crop_std = cv2.resize(crop, (target, target), interpolation=interp)
        area = float((x2c - x1c) * (y2c - y1c))
        scores.append((_compute_patch_sharpness_raw(crop_std), area))

    if not scores:
        return None

    total_w = sum(wt for _, wt in scores)
    if total_w <= 0:
        return None
    return float(sum(sc * wt for sc, wt in scores) / total_w)


def analyze_sharpness_and_exposure(
    bgr_image: np.ndarray,
    face_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    eye_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    blur_reject_threshold: float = 28.0,
) -> SharpnessExposureResult:
    """Analyze subject-aware focus sharpness and lighting/exposure quality."""
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    global_sharp = _grid_subject_sharpness(gray)
    face_sharp = _face_region_sharpness(gray, face_boxes or [], eye_boxes or [])

    if face_sharp is not None:
        # Weight face/eye focus heavily when people are in frame
        sharpness_score = float(0.75 * face_sharp + 0.25 * global_sharp)
    else:
        sharpness_score = global_sharp

    sharpness_score = float(np.clip(sharpness_score, 0.0, 100.0))
    is_blurry = sharpness_score < blur_reject_threshold

    # Exposure & Lighting analysis (downsampled for speed)
    small_gray = cv2.resize(gray, (min(w, 400), min(h, 400)), interpolation=cv2.INTER_AREA)
    mean_lum = float(np.mean(small_gray))
    over_pct = float(np.mean(small_gray >= 250) * 100.0)
    under_pct = float(np.mean(small_gray <= 8) * 100.0)
    p02, p98 = np.percentile(small_gray, [2, 98])
    dyn_range = float(p98 - p02)

    # Check face brightness if faces exist (detect backlit / dark faces)
    face_brightness: Optional[float] = None
    if face_boxes:
        face_lums = []
        for (x1, y1, x2, y2) in face_boxes:
            x1c, y1c = max(0, x1), max(0, y1)
            x2c, y2c = min(w, x2), min(h, y2)
            if x2c > x1c and y2c > y1c:
                face_lums.append(float(np.mean(gray[y1c:y2c, x1c:x2c])))
        if face_lums:
            face_brightness = float(np.mean(face_lums))

    # Exposure score (0 - 100)
    exp_score = 100.0
    # Ideal average luminance around 95 - 155 (allow moody low-key & bright high-key gracefully)
    if mean_lum < 45:
        exp_score -= (45 - mean_lum) * 1.1
    elif mean_lum > 210:
        exp_score -= (mean_lum - 210) * 1.2
    elif mean_lum < 70:
        exp_score -= (70 - mean_lum) * 0.35
    elif mean_lum > 185:
        exp_score -= (mean_lum - 185) * 0.45

    # Penalize severe highlight blowout or crushed shadows
    if over_pct > 5.0:
        exp_score -= (over_pct - 5.0) * 1.8
    if under_pct > 15.0:
        exp_score -= (under_pct - 15.0) * 1.1

    # Reward healthy contrast / dynamic range, penalize very flat images
    if dyn_range < 90:
        exp_score -= (90 - dyn_range) * 0.35

    # Penalize very dark or blown-out faces
    if face_brightness is not None:
        if face_brightness < 55:
            exp_score -= (55 - face_brightness) * 0.8
        elif face_brightness > 225:
            exp_score -= (face_brightness - 225) * 1.1

    exp_score = float(np.clip(exp_score, 0.0, 100.0))

    return SharpnessExposureResult(
        sharpness_score=round(sharpness_score, 1),
        global_sharpness=round(global_sharp, 1),
        face_sharpness=round(face_sharp, 1) if face_sharp is not None else None,
        is_blurry=is_blurry,
        exposure_score=round(exp_score, 1),
        mean_luminance=round(mean_lum, 1),
        overexposed_pct=round(over_pct, 1),
        underexposed_pct=round(under_pct, 1),
        dynamic_range=round(dyn_range, 1),
        face_brightness=round(face_brightness, 1) if face_brightness is not None else None,
    )
