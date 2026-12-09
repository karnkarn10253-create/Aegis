"""End-to-end local AI culling pipeline with progress reporting and session caching."""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

from .aesthetic_engine import AestheticEngine
from .arw_extractor import PhotoMeta, extract_photo, folder_cache_id, scan_folder
from .burst_grouper import assign_culling_decisions
from .config import CullingConfig
from .face_analyzer import FaceAnalyzer
from .sharpness import analyze_sharpness_and_exposure
from .xmp_writer import read_xmp_rating_label

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_ROOT = ROOT_DIR / "cache"
BACKUP_ROOT = ROOT_DIR / "backups"

ProgressCallback = Callable[[str, int, int, str], None]


class CullingPipeline:
    """Reusable pipeline keeping AI models warm in GPU/RAM between runs."""

    def __init__(self):
        self._face_analyzer: Optional[FaceAnalyzer] = None
        self._aesthetic_engine: Optional[AestheticEngine] = None
        self._loaded_clip_key: Optional[str] = None

    def _get_face_analyzer(self) -> FaceAnalyzer:
        if self._face_analyzer is None:
            self._face_analyzer = FaceAnalyzer()
        return self._face_analyzer

    def _get_aesthetic_engine(self, config: CullingConfig) -> AestheticEngine:
        key = f"{config.clip_model_name}|{config.clip_pretrained}"
        if self._aesthetic_engine is None or self._loaded_clip_key != key:
            self._aesthetic_engine = AestheticEngine(
                model_name=config.clip_model_name,
                pretrained=config.clip_pretrained,
            )
            self._loaded_clip_key = key
        return self._aesthetic_engine

    def run(
        self,
        folder: str,
        config: CullingConfig,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()

        def emit(stage: str, current: int, total: int, message: str) -> None:
            if progress_cb:
                progress_cb(stage, current, total, message)

        emit("scan", 0, 1, "กำลังสแกนไฟล์ในโฟลเดอร์...")
        files = scan_folder(
            folder,
            include_subfolders=config.include_subfolders,
            include_jpg=config.include_jpg,
        )
        total = len(files)
        if total == 0:
            raise ValueError("ไม่พบไฟล์รูปภาพ (.ARW / RAW / JPG) ในโฟลเดอร์ที่เลือก")

        fid = folder_cache_id(folder)
        cache_dir = CACHE_ROOT / fid
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Stage 1: Parallel ARW/RAW embedded JPEG preview & EXIF extraction
        emit("extract", 0, total, f"กำลังดึงภาพ Preview จาก {total} ไฟล์...")
        metas: List[Optional[PhotoMeta]] = [None] * total
        workers = min(8, max(2, (os.cpu_count() or 4)))

        def _extract_one(idx_path):
            idx, p = idx_path
            meta = extract_photo(
                p,
                cache_dir=cache_dir,
                preview_max_size=config.preview_max_size,
                thumb_size=config.thumb_size,
            )
            if meta.has_existing_xmp:
                r, l = read_xmp_rating_label(p)
                meta.existing_rating = r
                meta.existing_label = l
            return idx, meta

        done_cnt = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_extract_one, (i, p)) for i, p in enumerate(files)]
            for fut in as_completed(futs):
                idx, meta = fut.result()
                metas[idx] = meta
                done_cnt += 1
                if done_cnt % 5 == 0 or done_cnt == total:
                    emit("extract", done_cnt, total, f"ดึง Preview แล้ว {done_cnt}/{total} รูป")

        valid_metas: List[PhotoMeta] = [m for m in metas if m is not None]
        # Sort chronologically by EXIF capture time for burst analysis & review
        valid_metas.sort(key=lambda m: (m.timestamp, m.filename.lower()))
        total = len(valid_metas)

        # Stage 2: Face / Eye Blink / Expression + Subject-Aware Sharpness & Exposure
        emit("face_sharp", 0, total, "กำลังตรวจใบหน้า ตาหลับ ความคมชัด และแสง...")
        face_analyzer = self._get_face_analyzer()
        records: List[Dict[str, Any]] = []

        for idx, meta in enumerate(valid_metas):
            bgr = cv2.imread(meta.preview_path, cv2.IMREAD_COLOR)
            if bgr is None:
                # Fallback blank if corrupt
                bgr = np.zeros((256, 256, 3), dtype=np.uint8)

            face_res = face_analyzer.analyze(
                bgr,
                eye_blink_threshold=config.eye_blink_threshold,
                min_face_area_ratio=config.min_face_area_ratio,
            )
            sharp_res = analyze_sharpness_and_exposure(
                bgr,
                face_boxes=face_res.face_boxes,
                eye_boxes=face_res.eye_boxes,
                blur_reject_threshold=config.blur_reject_threshold,
            )
            records.append(
                {
                    "meta": meta.to_dict(),
                    "face": face_res.to_dict(),
                    "sharpness": sharp_res.to_dict(),
                }
            )
            if (idx + 1) % 5 == 0 or (idx + 1) == total:
                emit(
                    "face_sharp",
                    idx + 1,
                    total,
                    f"ตรวจใบหน้า/โฟกัส/แสงแล้ว {idx + 1}/{total} รูป",
                )

        # Stage 3: GPU OpenCLIP Embeddings + Composition/Lighting/Mood Aesthetics
        emit("aesthetic", 0, total, "กำลังวิเคราะห์องค์ประกอบ แสง และอารมณ์ภาพบน GPU...")
        aes_engine = self._get_aesthetic_engine(config)
        preview_paths = [r["meta"]["preview_path"] for r in records]

        def _aes_prog(cur: int, tot: int) -> None:
            emit("aesthetic", cur, tot, f"วิเคราะห์ AI Aesthetic บน {aes_engine.device.upper()} ({cur}/{tot})")

        embeddings, aes_results = aes_engine.encode_and_score(preview_paths, progress_cb=_aes_prog)
        for rec, aes in zip(records, aes_results):
            rec["aesthetic"] = aes.to_dict()

        # Stage 4: Burst Grouping & Composite Ranking
        emit("group", 0, 1, "กำลังจัดกลุ่มช็อตซ้ำ (Burst) และคัดเลือกรูปที่ดีที่สุด...")
        records, burst_groups = assign_culling_decisions(records, embeddings, config)

        elapsed = round(time.perf_counter() - t0, 2)
        summary = self._build_summary(records, burst_groups, elapsed, aes_engine.device)

        session_data = {
            "folder": os.path.abspath(folder),
            "folder_id": fid,
            "config": config.to_dict(),
            "summary": summary,
            "burst_groups": burst_groups,
            "photos": records,
        }

        # Persist session JSON + embeddings so re-scoring thresholds later is instant!
        np.save(cache_dir / "embeddings.npy", embeddings)
        (cache_dir / "session.json").write_text(
            json.dumps(session_data, ensure_ascii=False), encoding="utf-8"
        )

        emit("done", total, total, f"วิเคราะห์เสร็จสิ้น {total} รูป ใน {elapsed:.1f} วินาที!")
        return session_data

    def rescore_session(self, folder_id: str, config: CullingConfig) -> Dict[str, Any]:
        """Instantly re-run burst grouping & rating cutoffs using cached features (no GPU re-run!)."""
        cache_dir = CACHE_ROOT / folder_id
        sess_path = cache_dir / "session.json"
        emb_path = cache_dir / "embeddings.npy"
        if not sess_path.exists() or not emb_path.exists():
            raise FileNotFoundError("ไม่พบข้อมูลการวิเคราะห์เดิม กรุณารันวิเคราะห์ใหม่")

        session_data = json.loads(sess_path.read_text(encoding="utf-8"))
        embeddings = np.load(emb_path)
        records = session_data["photos"]

        # Update blur & blink flags dynamically according to new thresholds
        for rec in records:
            rec["sharpness"]["is_blurry"] = (
                rec["sharpness"]["sharpness_score"] < config.blur_reject_threshold
            )
            primary_faces = [f for f in rec["face"]["faces"] if f.get("is_primary")]
            for f in primary_faces:
                avg_b = 0.5 * (f["blink_left"] + f["blink_right"])
                max_b = max(f["blink_left"], f["blink_right"])
                min_b = min(f["blink_left"], f["blink_right"])
                f["eyes_closed"] = (avg_b >= config.eye_blink_threshold) or (
                    max_b >= min(0.95, config.eye_blink_threshold + 0.16)
                    and min_b >= config.eye_blink_threshold * 0.65
                )
            rec["face"]["any_eyes_closed"] = any(f["eyes_closed"] for f in primary_faces)

        records, burst_groups = assign_culling_decisions(records, embeddings, config)
        session_data["config"] = config.to_dict()
        session_data["burst_groups"] = burst_groups
        session_data["photos"] = records
        session_data["summary"] = self._build_summary(
            records,
            burst_groups,
            session_data["summary"].get("elapsed_sec", 0.0),
            session_data["summary"].get("device", "cuda"),
        )
        sess_path.write_text(json.dumps(session_data, ensure_ascii=False), encoding="utf-8")
        return session_data

    @staticmethod
    def _build_summary(
        records: List[Dict],
        burst_groups: List[Dict],
        elapsed: float,
        device: str,
    ) -> Dict[str, Any]:
        total = len(records)
        keep = sum(1 for r in records if r["status"] == "keep")
        maybe = sum(1 for r in records if r["status"] == "maybe")
        reject = sum(1 for r in records if r["status"] == "reject")
        blurry = sum(1 for r in records if r["sharpness"]["is_blurry"])
        closed_eyes = sum(1 for r in records if r["face"]["any_eyes_closed"])
        multi_bursts = sum(1 for g in burst_groups if g["size"] > 1)
        return {
            "total": total,
            "keep": keep,
            "maybe": maybe,
            "reject": reject,
            "blurry": blurry,
            "closed_eyes": closed_eyes,
            "burst_groups_multi": multi_bursts,
            "elapsed_sec": elapsed,
            "device": device,
        }
