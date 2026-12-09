"""Two-stage MediaPipe Face Detection + Face Landmarker (Eye Blink & Expression Analysis)."""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
FACE_DETECTOR_MODEL = MODELS_DIR / "blaze_face_short_range.tflite"
FACE_LANDMARKER_MODEL = MODELS_DIR / "face_landmarker.task"

FACE_DETECTOR_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# Standard MediaPipe 478-landmark indices around left and right eyes
LEFT_EYE_INDICES = [33, 133, 160, 159, 158, 144, 145, 153]
RIGHT_EYE_INDICES = [362, 263, 387, 386, 385, 373, 374, 380]


@dataclass
class FaceDetail:
    bbox: Tuple[int, int, int, int]          # (x1, y1, x2, y2) in preview pixel coords
    eye_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    area_ratio: float = 0.0
    is_primary: bool = True
    blink_left: float = 0.0                  # 0.0 (open) .. 1.0 (closed)
    blink_right: float = 0.0
    eyes_closed: bool = False
    smile_score: float = 0.0                 # 0.0 .. 1.0
    jaw_open: float = 0.0                    # 0.0 .. 1.0 (mid-speech / yawn)
    frown_score: float = 0.0                 # 0.0 .. 1.0
    expression_score: float = 70.0           # 0 .. 100
    note: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class FaceAnalysisResult:
    face_count: int = 0
    primary_face_count: int = 0
    any_eyes_closed: bool = False
    best_smile: float = 0.0
    worst_blink: float = 0.0
    face_score: Optional[float] = None       # 0 .. 100 (None if no primary faces)
    face_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    eye_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    faces: List[FaceDetail] = field(default_factory=list)
    summary_th: str = ""

    def to_dict(self) -> Dict:
        d = asdict(self)
        return d


def _eye_box_from_landmarks(
    landmarks,
    indices: List[int],
    crop_x1: int,
    crop_y1: int,
    crop_w: int,
    crop_h: int,
    img_w: int,
    img_h: int,
) -> Optional[Tuple[int, int, int, int]]:
    xs = [crop_x1 + landmarks[i].x * crop_w for i in indices if i < len(landmarks)]
    ys = [crop_y1 + landmarks[i].y * crop_h for i in indices if i < len(landmarks)]
    if not xs or not ys:
        return None
    ew = max(xs) - min(xs)
    eh = max(ys) - min(ys)
    pad_x = max(8.0, ew * 0.45)
    pad_y = max(8.0, eh * 0.90)
    x1 = int(max(0, min(xs) - pad_x))
    y1 = int(max(0, min(ys) - pad_y))
    x2 = int(min(img_w, max(xs) + pad_x))
    y2 = int(min(img_h, max(ys) + pad_y))
    if x2 - x1 < 8 or y2 - y1 < 6:
        return None
    return (x1, y1, x2, y2)


class FaceAnalyzer:
    """Two-stage detector -> cropped face landmarker for accurate eye-blink & expression scoring."""

    def __init__(self, models_dir: Path = MODELS_DIR):
        self.models_dir = models_dir
        self.detector_path = models_dir / "blaze_face_short_range.tflite"
        self.landmarker_path = models_dir / "face_landmarker.task"

        if not self.detector_path.exists() or not self.landmarker_path.exists():
            raise FileNotFoundError(
                f"ไม่พบไฟล์โมเดล MediaPipe ใน {models_dir} กรุณารัน scripts/download_models.py ก่อน"
            )

        det_opts = mp_vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.detector_path)),
            min_detection_confidence=0.45,
        )
        self.detector = mp_vision.FaceDetector.create_from_options(det_opts)

        lm_opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.landmarker_path)),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
        )
        self.landmarker = mp_vision.FaceLandmarker.create_from_options(lm_opts)

        # Fallback full-frame landmarker (handles close-ups where BlazeFace short-range misses)
        lm_full_opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.landmarker_path)),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            num_faces=6,
            min_face_detection_confidence=0.40,
            min_face_presence_confidence=0.40,
        )
        self.full_landmarker = mp_vision.FaceLandmarker.create_from_options(lm_full_opts)

    def close(self) -> None:
        for obj in (self.detector, self.landmarker, self.full_landmarker):
            try:
                obj.close()
            except Exception:
                pass

    def _score_blendshapes(
        self,
        blendshapes,
        eye_blink_threshold: float,
    ) -> Tuple[float, float, bool, float, float, float, float, str]:
        bs = {b.category_name: float(b.score) for b in blendshapes}
        blink_l = bs.get("eyeBlinkLeft", 0.0)
        blink_r = bs.get("eyeBlinkRight", 0.0)
        smile = 0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0))
        jaw_open = bs.get("jawOpen", 0.0)
        frown = 0.5 * (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0))

        # Eyes closed if BOTH eyes are blinking past threshold, OR one eye is heavily shut
        # while the other is also mostly shut (prevents natural playful winks from false-positive?
        # Actually in event photography, one eye half-shut mid-blink is usually an unflattering blink).
        avg_blink = 0.5 * (blink_l + blink_r)
        max_blink = max(blink_l, blink_r)
        eyes_closed = (avg_blink >= eye_blink_threshold) or (
            max_blink >= min(0.95, eye_blink_threshold + 0.16) and min(blink_l, blink_r) >= eye_blink_threshold * 0.65
        )

        # Compute expression score (0-100)
        score = 72.0
        notes: List[str] = []

        if eyes_closed:
            score -= 52.0
            notes.append("หลับตา")
        elif avg_blink >= eye_blink_threshold * 0.72:
            score -= 16.0
            notes.append("ตาปรือ")
        else:
            # Bonus for wide open clear eyes
            score += (1.0 - avg_blink) * 8.0

        # Reward natural smile
        if smile >= 0.35:
            score += min(18.0, smile * 22.0)
            notes.append("ยิ้มสวย")
        elif smile >= 0.18:
            score += 6.0

        # Penalize awkward open mouth (mid-speech / yawn) when not laughing/smiling
        if jaw_open > 0.38 and smile < 0.35:
            score -= min(24.0, (jaw_open - 0.30) * 45.0)
            notes.append("อ้าปาก")

        # Mild penalty for strong frowning
        if frown > 0.45:
            score -= min(14.0, (frown - 0.40) * 28.0)

        score = float(np.clip(score, 0.0, 100.0))
        note_str = ", ".join(notes) if notes else "ตาเปิดปกติ"
        return blink_l, blink_r, eyes_closed, smile, jaw_open, frown, round(score, 1), note_str

    def analyze(
        self,
        bgr_image: np.ndarray,
        eye_blink_threshold: float = 0.52,
        min_face_area_ratio: float = 0.0025,
    ) -> FaceAnalysisResult:
        h, w = bgr_image.shape[:2]
        frame_area = float(h * w)
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Stage 1: Fast face detection across whole frame
        det_res = self.detector.detect(mp_img)
        candidate_boxes: List[Tuple[int, int, int, int]] = []

        if det_res.detections:
            for d in det_res.detections:
                bb = d.bounding_box
                x1 = max(0, int(bb.origin_x))
                y1 = max(0, int(bb.origin_y))
                x2 = min(w, int(bb.origin_x + bb.width))
                y2 = min(h, int(bb.origin_y + bb.height))
                if x2 > x1 and y2 > y1:
                    candidate_boxes.append((x1, y1, x2, y2))

        faces: List[FaceDetail] = []

        if candidate_boxes:
            # Sort largest faces first (up to 10 faces for group shots)
            candidate_boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
            largest_area = (candidate_boxes[0][2] - candidate_boxes[0][0]) * (
                candidate_boxes[0][3] - candidate_boxes[0][1]
            )

            for (x1, y1, x2, y2) in candidate_boxes[:10]:
                bw, bh = x2 - x1, y2 - y1
                area_ratio = float(bw * bh) / frame_area
                # Consider face "primary" if above min_face_area_ratio and >= 22% of largest face
                is_primary = (area_ratio >= min_face_area_ratio) and (
                    (bw * bh) >= largest_area * 0.22
                )

                # Expand crop with generous padding so FaceLandmarker gets full head context
                pad_x = int(bw * 0.45)
                pad_y = int(bh * 0.50)
                cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
                cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
                crop = rgb[cy1:cy2, cx1:cx2]
                if crop.size == 0:
                    continue

                # Upscale small face crops to at least 256px so landmarks are sharp
                ch, cw = crop.shape[:2]
                if max(ch, cw) < 256:
                    scale = 256.0 / max(ch, cw)
                    crop_in = cv2.resize(
                        crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_CUBIC
                    )
                else:
                    crop_in = np.ascontiguousarray(crop)

                crop_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_in)
                lm_res = self.landmarker.detect(crop_mp)

                if lm_res.face_landmarks and lm_res.face_blendshapes:
                    lms = lm_res.face_landmarks[0]
                    bs = lm_res.face_blendshapes[0]
                    (
                        bl, br, closed, smile, jaw, frown, expr_score, note
                    ) = self._score_blendshapes(bs, eye_blink_threshold)

                    e_boxes = []
                    for idxs in (LEFT_EYE_INDICES, RIGHT_EYE_INDICES):
                        eb = _eye_box_from_landmarks(
                            lms, idxs, cx1, cy1, cx2 - cx1, cy2 - cy1, w, h
                        )
                        if eb:
                            e_boxes.append(eb)

                    faces.append(
                        FaceDetail(
                            bbox=(x1, y1, x2, y2),
                            eye_boxes=e_boxes,
                            area_ratio=round(area_ratio, 5),
                            is_primary=is_primary,
                            blink_left=round(bl, 3),
                            blink_right=round(br, 3),
                            eyes_closed=closed,
                            smile_score=round(smile, 3),
                            jaw_open=round(jaw, 3),
                            frown_score=round(frown, 3),
                            expression_score=expr_score,
                            note=note,
                        )
                    )
                else:
                    # Face detected (maybe profile/back-turned), couldn't fit frontal mesh
                    faces.append(
                        FaceDetail(
                            bbox=(x1, y1, x2, y2),
                            area_ratio=round(area_ratio, 5),
                            is_primary=is_primary,
                            expression_score=64.0,
                            note="หันข้าง/ไม่เห็นหน้าชัด",
                        )
                    )
        else:
            # Fallback: try full-frame FaceLandmarker (catches extreme close-up portraits)
            lm_res = self.full_landmarker.detect(mp_img)
            if lm_res.face_landmarks and lm_res.face_blendshapes:
                for lms, bs in zip(lm_res.face_landmarks, lm_res.face_blendshapes):
                    xs = [p.x * w for p in lms]
                    ys = [p.y * h for p in lms]
                    x1, y1 = int(max(0, min(xs))), int(max(0, min(ys)))
                    x2, y2 = int(min(w, max(xs))), int(min(h, max(ys)))
                    area_ratio = float((x2 - x1) * (y2 - y1)) / frame_area
                    is_primary = area_ratio >= min_face_area_ratio
                    (
                        bl, br, closed, smile, jaw, frown, expr_score, note
                    ) = self._score_blendshapes(bs, eye_blink_threshold)

                    e_boxes = []
                    for idxs in (LEFT_EYE_INDICES, RIGHT_EYE_INDICES):
                        eb = _eye_box_from_landmarks(lms, idxs, 0, 0, w, h, w, h)
                        if eb:
                            e_boxes.append(eb)

                    faces.append(
                        FaceDetail(
                            bbox=(x1, y1, x2, y2),
                            eye_boxes=e_boxes,
                            area_ratio=round(area_ratio, 5),
                            is_primary=is_primary,
                            blink_left=round(bl, 3),
                            blink_right=round(br, 3),
                            eyes_closed=closed,
                            smile_score=round(smile, 3),
                            jaw_open=round(jaw, 3),
                            frown_score=round(frown, 3),
                            expression_score=expr_score,
                            note=note,
                        )
                    )

        primary_faces = [f for f in faces if f.is_primary]
        if not primary_faces and faces:
            primary_faces = [faces[0]]
            faces[0].is_primary = True

        all_face_boxes = [f.bbox for f in primary_faces]
        all_eye_boxes = [eb for f in primary_faces for eb in f.eye_boxes]

        if not primary_faces:
            return FaceAnalysisResult(
                face_count=0,
                primary_face_count=0,
                summary_th="ไม่พบใบหน้า",
            )

        any_closed = any(f.eyes_closed for f in primary_faces)
        best_smile = max(f.smile_score for f in primary_faces)
        worst_blink = max(0.5 * (f.blink_left + f.blink_right) for f in primary_faces)

        # Weighted average expression score (if ANY primary face has eyes closed, pull score down strongly)
        avg_expr = float(np.mean([f.expression_score for f in primary_faces]))
        if any_closed:
            avg_expr = min(avg_expr, 28.0)

        if any_closed:
            closed_cnt = sum(1 for f in primary_faces if f.eyes_closed)
            summary = f"พบ {len(primary_faces)} หน้า (หลับตา {closed_cnt} คน)"
        elif best_smile >= 0.35:
            summary = f"พบ {len(primary_faces)} หน้า (ตาเปิด + ยิ้มสวย)"
        else:
            summary = f"พบ {len(primary_faces)} หน้า (ตาเปิดปกติ)"

        return FaceAnalysisResult(
            face_count=len(faces),
            primary_face_count=len(primary_faces),
            any_eyes_closed=any_closed,
            best_smile=round(best_smile, 3),
            worst_blink=round(worst_blink, 3),
            face_score=round(avg_expr, 1),
            face_boxes=all_face_boxes,
            eye_boxes=all_eye_boxes,
            faces=faces,
            summary_th=summary,
        )
