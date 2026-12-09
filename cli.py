"""CLI entry point for headless batch culling of Sony ARW folders."""
from __future__ import annotations

import argparse
from culler.config import CullingConfig
from culler.pipeline import BACKUP_ROOT, CullingPipeline
from culler.xmp_writer import apply_batch_xmp


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Photo Culler for Lightroom Classic (Sony ARW)")
    parser.add_argument("folder", help="Path to folder containing RAW (.ARW) / JPG photos")
    parser.add_argument("--preset", choices=["strict", "balanced", "generous"], default="balanced")
    parser.add_argument("--subfolders", action="store_true", help="Scan subfolders recursively")
    parser.add_argument("--apply-xmp", action="store_true", help="Write Lightroom .xmp sidecars immediately")
    parser.add_argument("--keywords", action="store_true", help="Also write AI_* keywords into XMP")
    args = parser.parse_args()

    cfg = CullingConfig.from_preset(args.preset, {"include_subfolders": args.subfolders})
    pipe = CullingPipeline()

    def on_progress(stage: str, cur: int, tot: int, msg: str) -> None:
        print(f"[{stage}] {msg}")

    sess = pipe.run(args.folder, cfg, progress_cb=on_progress)
    s = sess["summary"]
    print("\n=== สรุปผลการคัดรูป ===")
    print(f"ทั้งหมด: {s['total']} รูป (ใช้เวลา {s['elapsed_sec']} วินาที บน {s['device'].upper()})")
    print(f"  [สีเขียว / 4-5 ดาว] คัดผ่าน: {s['keep']} รูป")
    print(f"  [สีเหลือง / 3 ดาว] พอใช้/สำรอง Burst: {s['maybe']} รูป")
    print(f"  [สีแดง / 1-2 ดาว] ไม่ผ่าน/ซ้ำ: {s['reject']} รูป (เบลอ: {s['blurry']}, หลับตา: {s['closed_eyes']})")
    print(f"  ชุดช็อตซ้ำ (Burst): {s['burst_groups_multi']} กลุ่ม")

    if args.apply_xmp:
        batch = [
            {
                "path": p["meta"]["path"],
                "rating": p["rating"],
                "label": p["label"],
                "status": p["status"],
                "eyes_closed": p["face"]["any_eyes_closed"],
                "is_blurry": p["sharpness"]["is_blurry"],
            }
            for p in sess["photos"]
        ]
        res = apply_batch_xmp(
            batch,
            backup_root=BACKUP_ROOT,
            folder_id=sess["folder_id"],
            write_keywords=args.keywords,
        )
        print(f"\nเขียน XMP เสร็จสิ้น: {res['written']} ไฟล์ (อัปเดตเดิม {res['updated_existing']}, สร้างใหม่ {res['created_new']})")
        print("ใน Lightroom Classic: กด Ctrl+A -> คลิกขวา -> Metadata -> Read Metadata from Files")


if __name__ == "__main__":
    main()
