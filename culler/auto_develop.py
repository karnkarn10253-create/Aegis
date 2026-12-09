"""Face-aware Auto-Balance & Clean-Bright Basic Develop engine for Sony ARW / Lightroom Classic."""
from __future__ import annotations

import io
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps
import rawpy

from .arw_extractor import folder_cache_id, scan_folder
from .config import RAW_EXTENSIONS
from .pipeline import CACHE_ROOT

ProgressCallback = Callable[[int, int, str], None]


@dataclass
class DevelopConfig:
    # Which photos to edit: "keep" (Green), "keep_maybe" (Green+Yellow), "all"
    target_filter: str = "keep"
    # Style: "clean_bright" (สว่างขาวใส), "natural" (บาลานซ์ธรรมชาติ)
    style: str = "clean_bright"
    # WB mode:
    #   "as_shot_hsl" -> Keep camera As Shot WB (never blue!) + Lightroom HSL clean-bright skin
    #   "neutral"     -> Gentle auto WB correction for strong indoor cast + HSL
    #   "as_shot"     -> Keep camera As Shot WB only (no HSL color shift)
    wb_mode: str = "as_shot_hsl"
    # Enable Lightroom lens profile & chromatic aberration removal
    lens_corrections: bool = True
    # Smooth Exposure across consecutive shots in the same scene/burst
    scene_consistency: bool = True
    # Optional path to user's own Lightroom .xmp preset to use as base look
    base_preset_xmp: str = ""
    # Include subfolders when running standalone (without Step 1 cache)
    include_subfolders: bool = False
    # Backup existing .xmp before writing develop settings
    backup_existing_xmp: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _estimate_sony_as_shot_kelvin_tint(
    cam_wb: Tuple[float, ...],
    day_wb: Tuple[float, ...],
) -> Tuple[int, int]:
    """
    Approximate Lightroom Adobe Color Kelvin & Tint from Sony ARW camera_whitebalance.
    Calibrated slightly warmer (~5900K daylight anchor) to align better with Adobe Color.
    """
    try:
        cr, cg, cb = float(cam_wb[0]), float(cam_wb[1]), float(cam_wb[2])
        dr, dg, db = float(day_wb[0]), float(day_wb[1]), float(day_wb[2])
        if min(cr, cg, cb, dr, dg, db) <= 0:
            return 5600, 4

        r_rel = (cr / cg) / (dr / dg)
        b_rel = (cb / cg) / (db / dg)

        rb_log = math.log(max(0.25, min(4.0, r_rel / b_rel)))
        mired_base = 1_000_000.0 / 5850.0
        mired_est = mired_base - rb_log * 110.0
        mired_est = max(1_000_000.0 / 9000.0, min(1_000_000.0 / 2800.0, mired_est))
        kelvin = int(round((1_000_000.0 / mired_est) / 50.0) * 50)

        g_rel = math.sqrt(r_rel * b_rel)
        tint = int(round(math.log(max(0.5, min(2.0, g_rel))) * 50.0)) + 4
        tint = max(-35, min(35, tint))
        return kelvin, tint
    except Exception:
        return 5600, 4


def _load_camera_rendered_rgb(
    path: Path,
    cached_preview_path: Optional[str] = None,
    need_raw_wb: bool = False,
) -> Tuple[np.ndarray, bool, int, int]:
    """
    Load the Sony camera-rendered embedded JPEG preview (or cached Step 1 preview).
    This matches Lightroom's Exposure=0.00 + As Shot appearance much more accurately
    than linear LibRaw demosaic (which is ~1.5-2.0 EV darker than Adobe Color),
    and runs 5-10x faster!
    """
    is_raw = path.suffix.lower() in RAW_EXTENSIONS
    k_est, t_est = 5600, 4

    # Read camera WB multipliers only when auto-WB estimation is actually requested
    if is_raw and need_raw_wb:
        try:
            with rawpy.imread(str(path)) as raw:
                k_est, t_est = _estimate_sony_as_shot_kelvin_tint(
                    raw.camera_whitebalance, raw.daylight_whitebalance
                )
        except Exception:
            pass

    # Fast path: reuse cached Step 1 preview JPEG (already properly oriented!)
    if cached_preview_path and Path(cached_preview_path).is_file():
        with Image.open(cached_preview_path) as im:
            im = im.convert("RGB")
            im.thumbnail((960, 960), Image.Resampling.BILINEAR)
            return np.array(im, dtype=np.uint8), is_raw, k_est, t_est

    if not is_raw:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((960, 960), Image.Resampling.BILINEAR)
            return np.array(im, dtype=np.uint8), False, 5600, 4

    # Standalone RAW path: extract camera-rendered embedded JPEG preview directly
    with rawpy.imread(str(path)) as raw:
        if need_raw_wb:
            k_est, t_est = _estimate_sony_as_shot_kelvin_tint(
                raw.camera_whitebalance, raw.daylight_whitebalance
            )
        try:
            thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                with Image.open(io.BytesIO(thumb.data)) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.thumbnail((960, 960), Image.Resampling.BILINEAR)
                    return np.array(im, dtype=np.uint8), True, k_est, t_est
        except Exception:
            pass

        # Fallback if RAW has no embedded JPEG
        rgb = raw.postprocess(
            half_size=True,
            use_camera_wb=True,
            no_auto_bright=False,
            output_bps=8,
        )
        h, w = rgb.shape[:2]
        if max(h, w) > 960:
            scale = 960.0 / max(h, w)
            rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return rgb, True, k_est, t_est


def _scale_face_boxes(
    face_boxes: List[List[int]],
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> List[Tuple[int, int, int, int]]:
    if not face_boxes or src_w <= 0 or src_h <= 0:
        return []
    sx = dst_w / float(src_w)
    sy = dst_h / float(src_h)
    scaled = []
    for box in face_boxes:
        x1 = max(0, int(box[0] * sx))
        y1 = max(0, int(box[1] * sy))
        x2 = min(dst_w, int(box[2] * sx))
        y2 = min(dst_h, int(box[3] * sy))
        if x2 - x1 >= 8 and y2 - y1 >= 8:
            scaled.append((x1, y1, x2, y2))
    return scaled


def _compute_hsl_clean_skin(style: str, has_faces: bool) -> Dict[str, str]:
    """
    Standard Lightroom Classic Color Mixer (HSL) sliders for a bright, clean-skin look
    WITHOUT turning the overall photo blue. All values remain editable in Lightroom!
    """
    if style == "clean_bright":
        return {
            "crs:LuminanceAdjustmentOrange": "+10" if has_faces else "+6",
            "crs:SaturationAdjustmentOrange": "-6" if has_faces else "-3",
            "crs:SaturationAdjustmentYellow": "-10",
            "crs:LuminanceAdjustmentYellow": "+6",
            "crs:LuminanceAdjustmentRed": "+4",
        }
    else:
        return {
            "crs:LuminanceAdjustmentOrange": "+5" if has_faces else "+2",
            "crs:SaturationAdjustmentOrange": "-3" if has_faces else "0",
            "crs:SaturationAdjustmentYellow": "-5",
            "crs:LuminanceAdjustmentYellow": "+2",
            "crs:LuminanceAdjustmentRed": "+2",
        }


def _compute_wb_adjustments(
    rgb: np.ndarray,
    is_raw: bool,
    as_shot_k: int,
    as_shot_tint: int,
    wb_mode: str,
) -> Dict[str, Any]:
    """
    White Balance strategy:
    - "as_shot_hsl" / "as_shot": Trust Sony's As Shot WB (clean & never blue!).
    - "neutral": Only apply gentle WB correction if strong indoor yellow/green cast exists
                 (deadzone avoids touching already-clean outdoor/daylight photos!).
    """
    if wb_mode in ("as_shot_hsl", "as_shot"):
        return {"crs:WhiteBalance": "As Shot"} if is_raw else {}

    # Gentle neutral cast detection (only triggers when strong color cast is present)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[:, :, 0] * (100.0 / 255.0)
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0

    chroma = np.sqrt(a * a + b * b)
    neutral_mask = (L >= 45.0) & (L <= 95.0) & (chroma <= 22.0)
    if np.count_nonzero(neutral_mask) >= 120:
        neutral_a = float(np.median(a[neutral_mask]))
        neutral_b = float(np.median(b[neutral_mask]))
    else:
        return {"crs:WhiteBalance": "As Shot"} if is_raw else {}

    # Deadzone: if photo is already fairly neutral (|b| < 4.5 and |a| < 3.5), keep As Shot!
    if abs(neutral_b) < 4.5 and abs(neutral_a) < 3.5:
        return {"crs:WhiteBalance": "As Shot"} if is_raw else {}

    # Subtract deadzone so correction starts smoothly and gently
    b_excess = math.copysign(max(0.0, abs(neutral_b) - 3.5), neutral_b)
    a_excess = math.copysign(max(0.0, abs(neutral_a) - 2.5), neutral_a)

    if is_raw:
        delta_k = -int(round((b_excess * 28.0) / 50.0) * 50)
        delta_k = max(-350, min(350, delta_k))
        new_k = max(3600, min(7200, as_shot_k + delta_k))

        delta_t = int(round(-a_excess * 0.8))
        delta_t = max(-6, min(8, delta_t))
        new_tint = max(-15, min(22, as_shot_tint + delta_t))

        return {
            "crs:WhiteBalance": "Custom",
            "crs:Temperature": str(new_k),
            "crs:Tint": f"+{new_tint}" if new_tint > 0 else str(new_tint),
            "_wb_kelvin": new_k,
            "_wb_tint": new_tint,
        }
    else:
        inc_t = max(-8, min(8, int(round(-b_excess * 0.6))))
        inc_tint = max(-6, min(8, int(round(-a_excess * 0.5))))
        return {
            "crs:IncrementalTemperature": f"+{inc_t}" if inc_t > 0 else str(inc_t),
            "crs:IncrementalTint": f"+{inc_tint}" if inc_tint > 0 else str(inc_tint),
            "_wb_kelvin": inc_t,
            "_wb_tint": inc_tint,
        }


def compute_photo_develop(
    rgb: np.ndarray,
    face_boxes: List[Tuple[int, int, int, int]],
    is_raw: bool,
    as_shot_k: int,
    as_shot_tint: int,
    config: DevelopConfig,
) -> Dict[str, Any]:
    """
    Compute balanced Lightroom Classic crs:* Basic Develop settings from camera-rendered RGB.
    Highlight-protected so bright backgrounds/hats never blow out while faces stay bright & clean.
    """
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b

    p02, p15, p50, p85, p95, p98, p995 = [
        float(v) for v in np.percentile(lum, [2, 15, 50, 85, 95, 98, 99.5])
    ]
    pre_bright_pct = float(np.mean(lum >= 242.0) * 100.0)

    # Measure primary face brightness if faces exist
    face_lum: Optional[float] = None
    if face_boxes:
        f_vals = []
        for (x1, y1, x2, y2) in face_boxes:
            patch = lum[y1:y2, x1:x2]
            if patch.size >= 16:
                f_vals.append(float(np.percentile(patch, 60)))
        if f_vals:
            face_lum = float(np.mean(f_vals))

    is_clean_bright = config.style == "clean_bright"

    # --- 1. Highlight-Protected Exposure2012 (EV) ---
    if face_lum is not None:
        # Calibrated for Sony preview (0.00 EV): bright clean skin sits around 148-156
        target_face = 152.0 if is_clean_bright else 140.0
        target_scene = 122.0 if is_clean_bright else 112.0
        ev_face = 2.2 * math.log2(target_face / max(face_lum, 20.0))
        ev_scene = 2.2 * math.log2(target_scene / max(p50, 18.0))
        raw_ev = 0.65 * ev_face + 0.35 * ev_scene
    else:
        target_scene = 122.0 if is_clean_bright else 112.0
        raw_ev = 2.2 * math.log2(target_scene / max(p50, 18.0))

    # Apply conservative damping so properly exposed shots stay near 0.00 .. +0.35
    exposure = raw_ev * 0.72

    # Strong highlight headroom protection:
    # If the scene ALREADY has bright white areas (like outdoor sun/white cap/sky),
    # cap positive Exposure and let Shadows + HSL Orange Luminance lift the faces instead!
    if exposure > 0.0:
        if pre_bright_pct > 10.0 or p95 > 240.0:
            exposure = min(exposure, 0.25)
        elif pre_bright_pct > 4.0 or p95 > 225.0:
            exposure = min(exposure, 0.50)
        elif p98 > 235.0:
            exposure = min(exposure, 0.75)

    # If the frame is genuinely overexposed (high bright area & high median), allow strong pull-down
    if pre_bright_pct > 18.0 and p50 > 155.0:
        extra_pull = -min(0.60, (pre_bright_pct - 15.0) * 0.025)
        exposure = min(exposure, extra_pull)

    # Final safety clamp: allow rescuing strong overexposure down to -2.00, cap lift at +1.35
    exposure = round(max(-2.00, min(1.35, exposure)), 2)

    # --- 2. Simulate post-Exposure luminance for Highlights / Shadows / Whites / Blacks ---
    gain = 2.0 ** (exposure / 2.2)
    lum_after = np.clip(lum * gain, 0.0, 255.0)
    a02, a15, a50, a90, a98, a995 = [
        float(v) for v in np.percentile(lum_after, [2, 15, 50, 90, 98, 99.5])
    ]
    bright_pct = float(np.mean(lum_after >= 242.0) * 100.0)
    dark_pct = float(np.mean(lum_after <= 28.0) * 100.0)

    # Highlights2012 (-85 .. 0): protect bright sky, white hats, dresses & recover RAW highlight roll-off
    hl = 0
    if a98 > 215.0 or bright_pct > 1.5:
        hl_from_p98 = int((a98 - 205.0) * 1.25)
        hl_from_pct = int(bright_pct * 3.2)
        hl = -max(hl_from_p98, hl_from_pct)
    if pre_bright_pct > 5.0 or p98 >= 238.0:
        hl = min(hl, -min(65, int(28 + pre_bright_pct * 1.4)))
    if is_clean_bright:
        hl = min(hl, -22)
    highlights = max(-85, min(0, hl))

    # Shadows2012 (0 .. +60): gently brighten shaded/backlit faces without blowing out highlights
    sh = 0
    if a15 < 62.0 or dark_pct > 8.0:
        sh = int((65.0 - a15) * 0.90 + dark_pct * 0.40)
    if face_lum is not None:
        face_after = min(255.0, face_lum * gain)
        if face_after < 145.0:
            sh = max(sh, int((150.0 - face_after) * 0.75))
        if face_after < a90 - 40.0:
            sh = max(sh, int((a90 - face_after - 30.0) * 0.65))
    if is_clean_bright:
        sh = max(sh, 18)
    shadows = max(0, min(60, sh))

    # Whites2012 (-25 .. +24): keep whites crisp when dull, pull down if already clipping!
    if bright_pct > 8.0 or a995 >= 253.0 or (pre_bright_pct > 15.0 and p98 >= 235.0):
        whites = -min(25, int(6 + max(bright_pct, pre_bright_pct * 0.5) * 0.8))
    elif a995 < 236.0:
        whites = min(24, int((242.0 - a995) * 0.55))
    else:
        whites = 4 if is_clean_bright else 0
    whites = max(-25, min(24, whites))

    # Blacks2012 (-18 .. +12): clean contrast anchor
    if a02 > 22.0:
        blacks = -int((a02 - 14.0) * 0.60)
    elif a02 < 5.0 and dark_pct > 18.0:
        blacks = 8
    else:
        blacks = -5 if is_clean_bright else -8
    blacks = max(-18, min(12, blacks))

    # Contrast2012 (-4 .. +14)
    dyn = a98 - a02
    if dyn < 155.0:
        contrast = int(min(14, (170.0 - dyn) * 0.22))
    else:
        contrast = 5 if is_clean_bright else 8
    contrast = max(-4, min(14, contrast))

    # Subtle polish
    if is_clean_bright:
        vibrance = 8
        saturation = -2 if face_lum is not None else 0
        clarity = -4 if face_lum is not None else 3
        texture = 4
    else:
        vibrance = 5
        saturation = 0
        clarity = 4
        texture = 4

    def _fmt_int(v: int) -> str:
        return f"+{v}" if v > 0 else str(v)

    def _fmt_ev(v: float) -> str:
        return f"+{v:.2f}" if v > 0 else f"{v:.2f}"

    crs: Dict[str, Any] = {
        "crs:Exposure2012": _fmt_ev(exposure),
        "crs:Contrast2012": _fmt_int(contrast),
        "crs:Highlights2012": _fmt_int(highlights),
        "crs:Shadows2012": _fmt_int(shadows),
        "crs:Whites2012": _fmt_int(whites),
        "crs:Blacks2012": _fmt_int(blacks),
        "crs:Texture": _fmt_int(texture),
        "crs:Clarity2012": _fmt_int(clarity),
        "crs:Vibrance": _fmt_int(vibrance),
        "crs:Saturation": _fmt_int(saturation),
        "_ev_num": exposure,
        "_is_raw": is_raw,
    }

    if config.lens_corrections:
        crs["crs:AutoLateralCA"] = "1"
        crs["crs:LensProfileEnable"] = "1"
        crs["crs:LensProfileSetup"] = "LensDefaults"

    # White Balance
    wb_attrs = _compute_wb_adjustments(
        rgb=rgb,
        is_raw=is_raw,
        as_shot_k=as_shot_k,
        as_shot_tint=as_shot_tint,
        wb_mode=config.wb_mode,
    )
    crs.update(wb_attrs)

    # Clean-Bright HSL Skin Tone Tuning (only for as_shot_hsl and neutral modes)
    if config.wb_mode in ("as_shot_hsl", "neutral"):
        crs.update(_compute_hsl_clean_skin(config.style, has_faces=(face_lum is not None)))

    return crs


def _smooth_scene_consistency(items: List[Dict[str, Any]]) -> None:
    """
    Smooth Exposure (& custom WB if used) slightly across consecutive shots in the same burst/scene
    so adjacent frames look cohesive and never flicker bright/dark.
    """
    if len(items) < 2:
        return

    groups: List[List[Dict[str, Any]]] = []
    for it in items:
        gid = it.get("burst_group_id")
        ts = it.get("timestamp", 0.0)
        if not groups:
            groups.append([it])
            continue
        prev = groups[-1][-1]
        same = False
        if gid and prev.get("burst_group_id") == gid:
            same = True
        elif abs(ts - prev.get("timestamp", 0.0)) <= 12.0:
            same = True
        if same:
            groups[-1].append(it)
        else:
            groups.append([it])

    for grp in groups:
        if len(grp) < 2:
            continue
        evs = [g["crs"]["_ev_num"] for g in grp]
        med_ev = float(np.median(evs))

        raw_wb = [g["crs"]["_wb_kelvin"] for g in grp if g["crs"].get("_is_raw") and "_wb_kelvin" in g["crs"]]
        raw_tints = [g["crs"]["_wb_tint"] for g in grp if g["crs"].get("_is_raw") and "_wb_tint" in g["crs"]]
        med_k = float(np.median(raw_wb)) if raw_wb else None
        med_t = float(np.median(raw_tints)) if raw_tints else None

        for g in grp:
            c = g["crs"]
            if abs(c["_ev_num"] - med_ev) <= 0.75:
                blended_ev = round(0.68 * c["_ev_num"] + 0.32 * med_ev, 2)
                c["_ev_num"] = blended_ev
                c["crs:Exposure2012"] = f"+{blended_ev:.2f}" if blended_ev > 0 else f"{blended_ev:.2f}"

            if med_k is not None and c.get("_is_raw") and "_wb_kelvin" in c:
                if abs(c["_wb_kelvin"] - med_k) <= 600:
                    bk = int(round((0.60 * c["_wb_kelvin"] + 0.40 * med_k) / 50.0) * 50)
                    c["_wb_kelvin"] = bk
                    c["crs:Temperature"] = str(bk)
            if med_t is not None and c.get("_is_raw") and "_wb_tint" in c:
                if abs(c["_wb_tint"] - med_t) <= 10:
                    bt = int(round(0.60 * c["_wb_tint"] + 0.40 * med_t))
                    c["_wb_tint"] = bt
                    c["crs:Tint"] = f"+{bt}" if bt > 0 else str(bt)


def parse_base_preset_xmp(preset_path: str) -> Dict[str, str]:
    """
    Extract safe stylistic crs:* attributes from a user's Lightroom Preset .xmp file
    excluding per-photo Exposure/WB fields that AI computes dynamically.
    """
    if not preset_path or not Path(preset_path).is_file():
        return {}

    text = Path(preset_path).read_text(encoding="utf-8", errors="ignore")
    excluded = {
        "crs:Exposure2012",
        "crs:Highlights2012",
        "crs:Shadows2012",
        "crs:Whites2012",
        "crs:Blacks2012",
        "crs:WhiteBalance",
        "crs:Temperature",
        "crs:Tint",
        "crs:IncrementalTemperature",
        "crs:IncrementalTint",
        "crs:Version",
        "crs:ProcessVersion",
        "crs:HasSettings",
        "crs:HasCrop",
        "crs:AlreadyApplied",
    }

    attrs: Dict[str, str] = {}
    for m in re.finditer(r'\b(crs:[A-Za-z0-9_]+)="([^"]*)"', text):
        key, val = m.group(1), m.group(2)
        if key not in excluded:
            attrs[key] = val
    return attrs


def run_auto_develop(
    folder: str,
    config: DevelopConfig,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """
    Compute Auto-Balance & Clean-Bright Develop settings for selected photos in a folder.
    Uses Step 1 cached Sony previews & face boxes for fast, Adobe-Color-aligned exposure!
    """
    t0 = time.perf_counter()
    fid = folder_cache_id(folder)
    sess_path = CACHE_ROOT / fid / "session.json"

    targets: List[Dict[str, Any]] = []

    if sess_path.exists():
        sess = json.loads(sess_path.read_text(encoding="utf-8"))
        for p in sess.get("photos", []):
            status = p.get("status", "keep")
            if config.target_filter == "keep" and status != "keep":
                continue
            if config.target_filter == "keep_maybe" and status not in ("keep", "maybe"):
                continue
            path_obj = Path(p["meta"]["path"])
            if not path_obj.exists():
                continue
            targets.append(
                {
                    "path": str(path_obj),
                    "filename": path_obj.name,
                    "preview_path": p["meta"].get("preview_path", ""),
                    "timestamp": p["meta"].get("timestamp", 0.0),
                    "burst_group_id": p.get("burst_group_id"),
                    "face_boxes": p.get("face", {}).get("face_boxes", []),
                    "src_w": p["meta"].get("width", 0),
                    "src_h": p["meta"].get("height", 0),
                }
            )
    else:
        files = scan_folder(folder, include_subfolders=config.include_subfolders, include_jpg=True)
        for f in files:
            targets.append(
                {
                    "path": str(f),
                    "filename": f.name,
                    "preview_path": "",
                    "timestamp": f.stat().st_mtime,
                    "burst_group_id": None,
                    "face_boxes": [],
                    "src_w": 0,
                    "src_h": 0,
                }
            )

    total = len(targets)
    if total == 0:
        raise ValueError(
            "ไม่พบรูปภาพตามเงื่อนไขที่เลือก (เช่น ไม่มีรูปสีเขียว หรือยังไม่ได้รันขั้นตอนที่ 1)"
        )

    base_preset_attrs = parse_base_preset_xmp(config.base_preset_xmp)
    need_raw_wb = config.wb_mode == "neutral"

    if progress_cb:
        progress_cb(0, total, f"กำลังวิเคราะห์แสงและผิวขาวใสของ {total} รูป...")

    workers = min(8, max(2, (os.cpu_count() or 4)))
    results: List[Optional[Dict[str, Any]]] = [None] * total

    def _process_one(idx_item):
        idx, item = idx_item
        p = Path(item["path"])
        rgb, is_raw, k_est, t_est = _load_camera_rendered_rgb(
            p,
            cached_preview_path=item.get("preview_path"),
            need_raw_wb=need_raw_wb,
        )
        dh, dw = rgb.shape[:2]
        scaled_faces = _scale_face_boxes(
            item["face_boxes"], item["src_w"], item["src_h"], dw, dh
        )
        crs = compute_photo_develop(
            rgb=rgb,
            face_boxes=scaled_faces,
            is_raw=is_raw,
            as_shot_k=k_est,
            as_shot_tint=t_est,
            config=config,
        )
        # Merge optional base preset underneath our per-photo balanced values
        # (If preset defines its own HSL, let user preset HSL win over default HSL)
        merged = dict(crs)
        for pk, pv in base_preset_attrs.items():
            merged[pk] = pv
        out = dict(item)
        out["crs"] = merged
        return idx, out

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_process_one, (i, it)) for i, it in enumerate(targets)]
        for fut in as_completed(futs):
            idx, out = fut.result()
            results[idx] = out
            done += 1
            if progress_cb and (done % 5 == 0 or done == total):
                progress_cb(done, total, f"คำนวณแสง & ผิวขาวใสแล้ว {done}/{total} รูป")

    final_items = [r for r in results if r is not None]

    if config.scene_consistency:
        if progress_cb:
            progress_cb(total, total, "กำลังเกลี่ยแสงให้สม่ำเสมอทั้งฉาก...")
        _smooth_scene_consistency(final_items)

    avg_ev = float(np.mean([it["crs"]["_ev_num"] for it in final_items]))
    for it in final_items:
        for k in list(it["crs"].keys()):
            if k.startswith("_"):
                it["crs"].pop(k, None)

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "folder": os.path.abspath(folder),
        "folder_id": fid,
        "count": len(final_items),
        "avg_ev": round(avg_ev, 2),
        "elapsed_sec": elapsed,
        "items": final_items,
    }
