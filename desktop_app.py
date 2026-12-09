"""Aegis Photo Culler & Auto-Balance — Cross-Platform Desktop App (macOS Apple Silicon/Intel & Windows)."""
from __future__ import annotations

import os
import platform
import shutil
import sys
import threading
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Optional

_APP_ROOT = str(Path(__file__).resolve().parent)
if _APP_ROOT not in sys.path:
    sys.path.insert(0, _APP_ROOT)

import customtkinter as ctk

# Lightweight imports ONLY at startup so the window appears in < 1 second!
# Heavy AI libraries (torch, open_clip, mediapipe, cv2, rawpy) are loaded lazily when running tasks.
from culler.config import CullingConfig, IMAGE_EXTENSIONS, RAW_EXTENSIONS

ROOT_DIR = Path(__file__).resolve().parent
CACHE_ROOT = ROOT_DIR / "cache"
BACKUP_ROOT = ROOT_DIR / "backups"
MODELS_DIR = ROOT_DIR / "models"
HF_CACHE_DIR = MODELS_DIR / "hf_cache"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

IS_MAC = sys.platform == "darwin"
IS_WIN = sys.platform == "win32"


def _fast_models_ready() -> bool:
    mp_ok = all(
        (MODELS_DIR / f).exists() and (MODELS_DIR / f).stat().st_size > 10_000
        for f in ("blaze_face_short_range.tflite", "face_landmarker.task")
    )
    clip_ok = HF_CACHE_DIR.exists() and any(HF_CACHE_DIR.glob("models--*"))
    return mp_ok and clip_ok


def _fast_detect_device_label() -> tuple[bool, str]:
    """Detect GPU badge in milliseconds without importing PyTorch."""
    if IS_MAC and platform.machine() == "arm64":
        return True, "Apple Silicon GPU (MPS)"
    if shutil.which("nvidia-smi"):
        return True, "NVIDIA GPU (CUDA)"
    return False, "CPU Mode"


def _fast_scan_folder(folder: str, include_subfolders: bool = False, include_jpg: bool = True) -> list[Path]:
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"ไม่พบโฟลเดอร์: {folder}")
    it = root.rglob("*") if include_subfolders else root.iterdir()
    raw_files: list[Path] = []
    img_files: list[Path] = []
    for p in it:
        if not p.is_file() or p.name.startswith(".") or p.name.startswith("._"):
            continue
        ext = p.suffix.lower()
        if ext in RAW_EXTENSIONS:
            raw_files.append(p)
        elif include_jpg and ext in IMAGE_EXTENSIONS:
            img_files.append(p)
    raw_keys = {(str(p.parent).lower(), p.stem.lower()) for p in raw_files}
    filtered_imgs = [p for p in img_files if (str(p.parent).lower(), p.stem.lower()) not in raw_keys]
    return raw_files + filtered_imgs

# Native crisp Thai + English system font per OS
UI_FONT = "Thonburi" if IS_MAC else ("Leelawadee UI" if IS_WIN else "Sans")
SELECT_ALL_KEY = "Cmd + A" if IS_MAC else "Ctrl + A"

# Eye-friendly dual-mode (Light, Dark) color tokens
BG_CARD = ("#f1f5f9", "#1e222a")
BG_SUBCARD = ("#e2e8f0", "#262b36")
BORDER = ("#cbd5e1", "#333a47")
TEXT_MAIN = ("#0f172a", "#f1f5f9")
TEXT_MUTED = ("#475569", "#94a3b8")

ACCENT_BLUE = "#3b82f6"
ACCENT_BLUE_HOVER = "#2563eb"
ACCENT_TEAL = "#0ea5e9"
ACCENT_TEAL_HOVER = "#0284c7"
GREEN = "#22c55e"
YELLOW = "#eab308"
RED = "#ef4444"
DANGER_BG = ("#fee2e2", "#3f2226")
DANGER_HOVER = ("#fecaca", "#5c2b31")
DANGER_TEXT = ("#b91c1c", "#fca5a5")


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total / (1024 * 1024)


def _fmt_size(mb: float) -> str:
    if mb >= 1024:
        return f"{mb / 1024:.2f} GB"
    return f"{mb:.1f} MB"


class CullerApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Aegis Photo Culler & Auto-Balance • Lightroom Classic (Mac & Windows)")
        self.geometry("980x880")
        self.minsize(880, 780)

        self.pipeline = None  # Lazy-loaded on first run so app opens in < 1 second
        self.is_running = False
        self.last_folder_id: Optional[str] = None
        self.last_folder: Optional[str] = None
        self.last_cull_backup_id: Optional[str] = None
        self.last_dev_backup_id: Optional[str] = None
        self.last_dev_folder_id: Optional[str] = None

        # Dynamic fonts (can toggle Normal / Large)
        self.font_scale_var = ctk.StringVar(value="normal")
        self.f_title = ctk.CTkFont(family=UI_FONT, size=22, weight="bold")
        self.f_h2 = ctk.CTkFont(family=UI_FONT, size=15, weight="bold")
        self.f_body = ctk.CTkFont(family=UI_FONT, size=14)
        self.f_body_bold = ctk.CTkFont(family=UI_FONT, size=14, weight="bold")
        self.f_small = ctk.CTkFont(family=UI_FONT, size=13)
        self.f_btn = ctk.CTkFont(family=UI_FONT, size=15, weight="bold")
        self.f_stat = ctk.CTkFont(family=UI_FONT, size=22, weight="bold")
        self.f_log = ctk.CTkFont(family=UI_FONT, size=13)

        # State variables
        self.folder_var = ctk.StringVar()
        self.preset_var = ctk.StringVar(value="balanced")
        self.subfolders_var = ctk.BooleanVar(value=False)
        self.backup_var = ctk.BooleanVar(value=True)
        self.keywords_var = ctk.BooleanVar(value=False)

        self.dev_target_var = ctk.StringVar(value="keep")
        self.dev_wb_var = ctk.StringVar(value="as_shot_hsl")
        self.dev_style_var = ctk.StringVar(value="clean_bright")
        self.dev_lens_var = ctk.BooleanVar(value=True)
        self.dev_preset_xmp_var = ctk.StringVar(value="")

        self.theme_var = ctk.StringVar(value="dark")
        self.status_var = ctk.StringVar(
            value="พร้อมใช้งาน — เลือกโฟลเดอร์ไฟล์ RAW ด้านบน แล้วเลือกแท็บขั้นตอนที่ 1 หรือ 2 ได้เลย"
        )
        self.file_count_var = ctk.StringVar(value="ยังไม่ได้เลือกโฟลเดอร์")
        self.detail_stat_var = ctk.StringVar(value="ยังไม่มีผลการวิเคราะห์")

        # Storage tab vars
        self.model_status_var = ctk.StringVar(value="กำลังตรวจสอบโมเดล AI...")
        self.cache_size_var = ctk.StringVar(value="-")
        self.backup_size_var = ctk.StringVar(value="-")
        self.models_size_var = ctk.StringVar(value="-")
        self.env_size_var = ctk.StringVar(value="-")

        self._build_ui()
        self._refresh_storage_info()

        # First-run check: if models aren't downloaded yet, notify cleanly
        if not _fast_models_ready():
            self.status_var.set("เปิดใช้งานครั้งแรก — กรุณากดดาวน์โหลดโมเดล AI ในแท็บ 'จัดการพื้นที่ & ถอนการติดตั้ง' ก่อนเริ่มคัดรูป")
            self.tabs.set("  จัดการพื้นที่ & ถอนการติดตั้ง  ")

    def _build_ui(self) -> None:
        root = ctk.CTkFrame(self, fg_color="transparent")
        root.pack(fill="both", expand=True, padx=22, pady=16)

        # ── Header ──────────────────────────────────────────────────────────
        hdr = ctk.CTkFrame(root, fg_color="transparent")
        hdr.pack(fill="x", pady=(0, 12))

        ctk.CTkLabel(
            hdr,
            text="Aegis Photo Culler & Auto-Balance",
            font=self.f_title,
            text_color=TEXT_MAIN,
        ).pack(side="left")

        right_hdr = ctk.CTkFrame(hdr, fg_color="transparent")
        right_hdr.pack(side="right")

        gpu_ok, dev_label = _fast_detect_device_label()
        ctk.CTkLabel(
            right_hdr,
            text=f"  {dev_label}  ",
            font=ctk.CTkFont(family=UI_FONT, size=12, weight="bold"),
            fg_color=("#dcfce7", "#14532d") if gpu_ok else ("#e2e8f0", "#334155"),
            text_color=("#166534", "#86efac") if gpu_ok else TEXT_MAIN,
            corner_radius=8,
            height=30,
        ).pack(side="left", padx=(0, 10))

        self.font_btn = ctk.CTkSegmentedButton(
            right_hdr,
            values=["ตัวปกติ", "ตัวใหญ่"],
            font=self.f_small,
            height=30,
            command=self._change_font_size,
        )
        self.font_btn.set("ตัวปกติ")
        self.font_btn.pack(side="left", padx=(0, 10))

        self.theme_switch = ctk.CTkSwitch(
            right_hdr,
            text="โหมดสว่าง",
            font=self.f_small,
            variable=self.theme_var,
            onvalue="light",
            offvalue="dark",
            command=self._toggle_theme,
            width=92,
        )
        self.theme_switch.pack(side="right")

        # ── Folder Picker Card ──────────────────────────────────────────────
        folder_card = ctk.CTkFrame(root, fg_color=BG_CARD, corner_radius=14, border_width=1, border_color=BORDER)
        folder_card.pack(fill="x", pady=(0, 12))

        f_inner = ctk.CTkFrame(folder_card, fg_color="transparent")
        f_inner.pack(fill="x", padx=16, pady=12)

        top_f = ctk.CTkFrame(f_inner, fg_color="transparent")
        top_f.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(
            top_f,
            text="โฟลเดอร์รูปภาพ (รองรับ RAW ทุกค่าย: Sony / Canon CR3 / Nikon / Fuji / Lumix RW2 / DNG / JPG)",
            font=self.f_body_bold,
            text_color=TEXT_MAIN,
        ).pack(side="left")

        ctk.CTkSwitch(
            top_f,
            text="รวมโฟลเดอร์ย่อย",
            font=self.f_small,
            variable=self.subfolders_var,
            command=self._preview_folder_count,
        ).pack(side="right")

        row_f = ctk.CTkFrame(f_inner, fg_color="transparent")
        row_f.pack(fill="x", pady=(0, 6))

        self.folder_entry = ctk.CTkEntry(
            row_f,
            textvariable=self.folder_var,
            placeholder_text="กดปุ่มเลือกโฟลเดอร์ หรือวาง Path โฟลเดอร์รูปภาพที่นี่...",
            font=self.f_body,
            height=42,
            corner_radius=10,
        )
        self.folder_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.folder_entry.bind("<FocusOut>", lambda _e: self._preview_folder_count())
        self.folder_entry.bind("<Return>", lambda _e: self._preview_folder_count())

        ctk.CTkButton(
            row_f,
            text="เลือกโฟลเดอร์...",
            font=self.f_body_bold,
            height=42,
            width=155,
            corner_radius=10,
            fg_color=("#cbd5e1", "#334155"),
            hover_color=("#94a3b8", "#475569"),
            text_color=TEXT_MAIN,
            command=self._pick_folder,
        ).pack(side="right")

        ctk.CTkLabel(
            f_inner,
            textvariable=self.file_count_var,
            font=self.f_small,
            text_color=TEXT_MUTED,
            anchor="w",
        ).pack(fill="x")

        # ── Main 3-Tab View ─────────────────────────────────────────────────
        self.tabs = ctk.CTkTabview(
            root,
            corner_radius=14,
            fg_color=BG_CARD,
            border_width=1,
            border_color=BORDER,
            segmented_button_fg_color=BG_SUBCARD,
            segmented_button_selected_color=ACCENT_BLUE,
            segmented_button_selected_hover_color=ACCENT_BLUE_HOVER,
            height=305,
        )
        self.tabs.pack(fill="x", pady=(0, 12))
        self.tabs._segmented_button.configure(font=self.f_h2, height=44)

        tab1 = self.tabs.add("  ขั้นตอนที่ 1: คัดรูปด้วย AI  ")
        tab2 = self.tabs.add("  ขั้นตอนที่ 2: ปรับแสงบาลานซ์ & ขาวใส  ")
        tab3 = self.tabs.add("  จัดการพื้นที่ & ถอนการติดตั้ง  ")

        self._build_tab1(tab1)
        self._build_tab2(tab2)
        self._build_tab3(tab3)

        # ── Progress, Stats & Log Card ──────────────────────────────────────
        stat_card = ctk.CTkFrame(root, fg_color=BG_CARD, corner_radius=14, border_width=1, border_color=BORDER)
        stat_card.pack(fill="both", expand=True)

        s_inner = ctk.CTkFrame(stat_card, fg_color="transparent")
        s_inner.pack(fill="both", expand=True, padx=16, pady=12)

        ctk.CTkLabel(
            s_inner,
            textvariable=self.status_var,
            font=self.f_body_bold,
            text_color=TEXT_MAIN,
            anchor="w",
        ).pack(fill="x", pady=(0, 8))

        self.progress = ctk.CTkProgressBar(s_inner, height=14, corner_radius=7, progress_color=ACCENT_BLUE)
        self.progress.pack(fill="x", pady=(0, 12))
        self.progress.set(0)

        tiles = ctk.CTkFrame(s_inner, fg_color="transparent")
        tiles.pack(fill="x", pady=(0, 8))
        self.stat_keep = self._make_stat_tile(tiles, "สีเขียว (4–5 ดาว)", GREEN)
        self.stat_maybe = self._make_stat_tile(tiles, "สีเหลือง (3 ดาว)", YELLOW)
        self.stat_reject = self._make_stat_tile(tiles, "สีแดง (1–2 ดาว)", RED)
        self.stat_dev = self._make_stat_tile(tiles, "ปรับแสงแล้ว", ACCENT_TEAL)

        ctk.CTkLabel(
            s_inner,
            textvariable=self.detail_stat_var,
            font=self.f_small,
            text_color=TEXT_MUTED,
            anchor="w",
        ).pack(fill="x", pady=(0, 6))

        self.log_box = ctk.CTkTextbox(
            s_inner,
            font=self.f_log,
            corner_radius=10,
            border_width=1,
            border_color=BORDER,
            height=105,
            state="disabled",
            wrap="word",
        )
        self.log_box.pack(fill="both", expand=True)

        # Footer tip (auto Cmd+A on Mac, Ctrl+A on Windows)
        tip = ctk.CTkLabel(
            root,
            text=f"วิธีเข้า Lightroom Classic:  ยังไม่ Import กด Import ได้เลย (ค่าติดมาอัตโนมัติ)  |  Import แล้วกด {SELECT_ALL_KEY} → คลิกขวา → Metadata → Read Metadata from Files",
            font=self.f_small,
            text_color=("#1e40af", "#93c5fd"),
            fg_color=("#dbeafe", "#172554"),
            corner_radius=10,
            height=40,
            padx=12,
        )
        tip.pack(fill="x", pady=(10, 0))

    def _build_tab1(self, parent) -> None:
        inner = ctk.CTkFrame(parent, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=10, pady=8)

        ctk.CTkLabel(
            inner,
            text="เลือกระดับการคัดรูป (ตรวจเบลอ / หลับตา / จัดกลุ่มช็อตซ้ำ / แสงและองค์ประกอบ)",
            font=self.f_body_bold,
            text_color=TEXT_MAIN,
            anchor="w",
        ).pack(fill="x", pady=(0, 10))

        p_row = ctk.CTkFrame(inner, fg_color="transparent")
        p_row.pack(fill="x", pady=(0, 12))

        presets = [
            ("strict", "คัดเข้ม (Strict)", "เก็บเฉพาะช็อตเป๊ะสุด ไม่เก็บสำรองช็อตซ้ำ"),
            ("balanced", "สมดุล (แนะนำ)", "เก็บตัวหลักสีเขียว + ตัวสำรอง 1 รูปสีเหลือง"),
            ("generous", "เก็บเยอะ (Generous)", "คัดเฉพาะเบลอ หลับตา และรูปซ้ำชัดๆ ออก"),
        ]
        for idx, (val, title, desc) in enumerate(presets):
            card = ctk.CTkFrame(p_row, fg_color=BG_SUBCARD, corner_radius=12, border_width=1, border_color=BORDER)
            card.pack(side="left", fill="both", expand=True, padx=(0 if idx == 0 else 6, 0))
            ctk.CTkRadioButton(
                card,
                text=title,
                variable=self.preset_var,
                value=val,
                font=self.f_body_bold,
                radiobutton_width=20,
                radiobutton_height=20,
            ).pack(anchor="w", padx=12, pady=(10, 2))
            ctk.CTkLabel(
                card,
                text=desc,
                font=self.f_small,
                text_color=TEXT_MUTED,
                wraplength=245,
                justify="left",
                anchor="w",
            ).pack(fill="x", padx=(36, 12), pady=(0, 10))

        sw_row = ctk.CTkFrame(inner, fg_color="transparent")
        sw_row.pack(fill="x", pady=(0, 14))
        ctk.CTkSwitch(
            sw_row,
            text="สำรองไฟล์ XMP เดิมอัตโนมัติ (แนะนำ)",
            font=self.f_body,
            variable=self.backup_var,
        ).pack(side="left", padx=(0, 24))
        ctk.CTkSwitch(
            sw_row,
            text="เขียน Keyword (AI_*) ลง XMP ด้วย",
            font=self.f_body,
            variable=self.keywords_var,
        ).pack(side="left")

        btn_row = ctk.CTkFrame(inner, fg_color="transparent")
        btn_row.pack(fill="x")

        self.start_btn = ctk.CTkButton(
            btn_row,
            text="▶  เริ่มคัดรูปและเขียนดาว/สี (.xmp)",
            font=self.f_btn,
            height=48,
            corner_radius=12,
            fg_color=ACCENT_BLUE,
            hover_color=ACCENT_BLUE_HOVER,
            command=self._start_culling,
        )
        self.start_btn.pack(side="left", fill="x", expand=True, padx=(0, 10))

        self.rescore_btn = ctk.CTkButton(
            btn_row,
            text="ปรับเกณฑ์ใหม่ (<1 วิ)",
            font=self.f_body_bold,
            height=48,
            width=185,
            corner_radius=12,
            fg_color=("#cbd5e1", "#334155"),
            hover_color=("#94a3b8", "#475569"),
            text_color=TEXT_MAIN,
            state="disabled",
            command=self._rescore_and_apply,
        )
        self.rescore_btn.pack(side="left", padx=(0, 10))

        self.undo_cull_btn = ctk.CTkButton(
            btn_row,
            text="Undo คัดรูป",
            font=self.f_body_bold,
            height=48,
            width=130,
            corner_radius=12,
            fg_color=DANGER_BG,
            hover_color=DANGER_HOVER,
            text_color=DANGER_TEXT,
            state="disabled",
            command=self._undo_cull_xmp,
        )
        self.undo_cull_btn.pack(side="right")

    def _build_tab2(self, parent) -> None:
        inner = ctk.CTkFrame(parent, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=10, pady=8)

        cols = ctk.CTkFrame(inner, fg_color="transparent")
        cols.pack(fill="x", pady=(0, 10))

        c1 = ctk.CTkFrame(cols, fg_color=BG_SUBCARD, corner_radius=12, border_width=1, border_color=BORDER)
        c1.pack(side="left", fill="both", expand=True, padx=(0, 8))
        ctk.CTkLabel(c1, text="กลุ่มรูปที่ต้องการปรับแสง", font=self.f_body_bold, text_color=TEXT_MAIN).pack(
            anchor="w", padx=12, pady=(8, 4)
        )
        for val, lbl in [
            ("keep", "เฉพาะสีเขียว (4–5 ดาว)"),
            ("keep_maybe", "สีเขียว + สีเหลือง"),
            ("all", "ทุกรูปในโฟลเดอร์"),
        ]:
            ctk.CTkRadioButton(c1, text=lbl, variable=self.dev_target_var, value=val, font=self.f_small).pack(
                anchor="w", padx=12, pady=3
            )

        c2 = ctk.CTkFrame(cols, fg_color=BG_SUBCARD, corner_radius=12, border_width=1, border_color=BORDER)
        c2.pack(side="left", fill="both", expand=True, padx=(0, 8))
        ctk.CTkLabel(c2, text="White Balance & ผิวขาวใส", font=self.f_body_bold, text_color=TEXT_MAIN).pack(
            anchor="w", padx=12, pady=(8, 4)
        )
        for val, lbl in [
            ("as_shot_hsl", "As Shot + ผิวขาวใส HSL (แนะนำ)"),
            ("neutral", "แก้ WB อัตโนมัติ (เฉพาะไฟเหลืองจัด)"),
            ("as_shot", "คงค่ากล้องล้วนๆ (As Shot)"),
        ]:
            ctk.CTkRadioButton(c2, text=lbl, variable=self.dev_wb_var, value=val, font=self.f_small).pack(
                anchor="w", padx=12, pady=3
            )

        c3 = ctk.CTkFrame(cols, fg_color=BG_SUBCARD, corner_radius=12, border_width=1, border_color=BORDER)
        c3.pack(side="left", fill="both", expand=True)
        ctk.CTkLabel(c3, text="สไตล์แสง & โทน", font=self.f_body_bold, text_color=TEXT_MAIN).pack(
            anchor="w", padx=12, pady=(8, 4)
        )
        for val, lbl in [
            ("clean_bright", "สว่างขาวใส (Clean Bright)"),
            ("natural", "บาลานซ์ธรรมชาติ (Natural)"),
        ]:
            ctk.CTkRadioButton(c3, text=lbl, variable=self.dev_style_var, value=val, font=self.f_small).pack(
                anchor="w", padx=12, pady=3
            )
        ctk.CTkSwitch(c3, text="เปิดแก้เลนส์ + ขอบม่วง", variable=self.dev_lens_var, font=self.f_small).pack(
            anchor="w", padx=12, pady=(6, 8)
        )

        p_row = ctk.CTkFrame(inner, fg_color="transparent")
        p_row.pack(fill="x", pady=(0, 12))
        ctk.CTkLabel(p_row, text="Preset ฐาน (.xmp ไม่บังคับ):", font=self.f_small, text_color=TEXT_MUTED).pack(
            side="left", padx=(0, 8)
        )
        ctk.CTkEntry(
            p_row,
            textvariable=self.dev_preset_xmp_var,
            placeholder_text="ว่างไว้ถ้าใช้ค่าบาลานซ์มาตรฐานของโปรแกรม...",
            font=self.f_small,
            height=36,
            corner_radius=8,
        ).pack(side="left", fill="x", expand=True, padx=(0, 8))
        ctk.CTkButton(
            p_row,
            text="เลือก .xmp",
            font=self.f_small,
            height=36,
            width=105,
            corner_radius=8,
            fg_color=("#cbd5e1", "#334155"),
            hover_color=("#94a3b8", "#475569"),
            text_color=TEXT_MAIN,
            command=self._pick_preset_xmp,
        ).pack(side="left", padx=(0, 6))
        ctk.CTkButton(
            p_row,
            text="ล้าง",
            font=self.f_small,
            height=36,
            width=64,
            corner_radius=8,
            fg_color=BG_SUBCARD,
            hover_color=BORDER,
            text_color=TEXT_MUTED,
            command=lambda: self.dev_preset_xmp_var.set(""),
        ).pack(side="right")

        btn2_row = ctk.CTkFrame(inner, fg_color="transparent")
        btn2_row.pack(fill="x")
        self.develop_btn = ctk.CTkButton(
            btn2_row,
            text="✨  ปรับแสงบาลานซ์ & ผิวขาวใสลง XMP",
            font=self.f_btn,
            height=48,
            corner_radius=12,
            fg_color=ACCENT_TEAL,
            hover_color=ACCENT_TEAL_HOVER,
            command=self._start_auto_develop,
        )
        self.develop_btn.pack(side="left", fill="x", expand=True, padx=(0, 10))

        self.undo_dev_btn = ctk.CTkButton(
            btn2_row,
            text="Undo เฉพาะการปรับแสง",
            font=self.f_body_bold,
            height=48,
            width=195,
            corner_radius=12,
            fg_color=DANGER_BG,
            hover_color=DANGER_HOVER,
            text_color=DANGER_TEXT,
            state="disabled",
            command=self._undo_dev_xmp,
        )
        self.undo_dev_btn.pack(side="right")

    def _build_tab3(self, parent) -> None:
        inner = ctk.CTkFrame(parent, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=10, pady=8)

        # Model readiness & download row
        m_card = ctk.CTkFrame(inner, fg_color=BG_SUBCARD, corner_radius=12, border_width=1, border_color=BORDER)
        m_card.pack(fill="x", pady=(0, 10))
        m_in = ctk.CTkFrame(m_card, fg_color="transparent")
        m_in.pack(fill="x", padx=14, pady=10)

        ctk.CTkLabel(m_in, textvariable=self.model_status_var, font=self.f_body_bold, text_color=TEXT_MAIN).pack(
            side="left"
        )
        self.dl_models_btn = ctk.CTkButton(
            m_in,
            text="ดาวน์โหลด / ตรวจสอบโมเดล AI",
            font=self.f_body_bold,
            height=38,
            corner_radius=10,
            fg_color=ACCENT_BLUE,
            hover_color=ACCENT_BLUE_HOVER,
            command=self._download_models_in_app,
        )
        self.dl_models_btn.pack(side="right")

        # Storage stats grid
        info_row = ctk.CTkFrame(inner, fg_color="transparent")
        info_row.pack(fill="x", pady=(0, 12))
        for title, var in [
            ("Cache ภาพตัวอย่าง", self.cache_size_var),
            ("Backup ไฟล์ XMP", self.backup_size_var),
            ("โมเดล AI", self.models_size_var),
            ("Python & ไลบรารี", self.env_size_var),
        ]:
            box = ctk.CTkFrame(info_row, fg_color=BG_SUBCARD, corner_radius=10, border_width=1, border_color=BORDER)
            box.pack(side="left", fill="both", expand=True, padx=4)
            ctk.CTkLabel(box, text=title, font=self.f_small, text_color=TEXT_MUTED, anchor="w").pack(
                fill="x", padx=10, pady=(6, 0)
            )
            ctk.CTkLabel(box, textvariable=var, font=self.f_body_bold, text_color=TEXT_MAIN, anchor="w").pack(
                fill="x", padx=10, pady=(0, 6)
            )

        # Maintenance & Uninstall action buttons
        act_row = ctk.CTkFrame(inner, fg_color="transparent")
        act_row.pack(fill="x", pady=(0, 8))

        self.clear_cache_btn = ctk.CTkButton(
            act_row,
            text="ล้าง Cache ภาพตัวอย่าง",
            font=self.f_body_bold,
            height=44,
            corner_radius=10,
            fg_color=("#cbd5e1", "#334155"),
            hover_color=("#94a3b8", "#475569"),
            text_color=TEXT_MAIN,
            command=self._clear_cache,
        )
        self.clear_cache_btn.pack(side="left", fill="x", expand=True, padx=(0, 8))

        self.clear_bak_btn = ctk.CTkButton(
            act_row,
            text="ล้าง Backup XMP เก่า",
            font=self.f_body_bold,
            height=44,
            corner_radius=10,
            fg_color=("#cbd5e1", "#334155"),
            hover_color=("#94a3b8", "#475569"),
            text_color=TEXT_MAIN,
            command=self._clear_backups,
        )
        self.clear_bak_btn.pack(side="left", fill="x", expand=True, padx=(0, 8))

        self.uninstall_btn = ctk.CTkButton(
            act_row,
            text="ถอนการติดตั้งโปรแกรม (Uninstall)",
            font=self.f_body_bold,
            height=44,
            corner_radius=10,
            fg_color=DANGER_BG,
            hover_color=DANGER_HOVER,
            text_color=DANGER_TEXT,
            command=self._uninstall_app_data,
        )
        self.uninstall_btn.pack(side="right", fill="x", expand=True)

        ctk.CTkLabel(
            inner,
            text="ความปลอดภัย: การล้าง Cache หรือถอนการติดตั้ง จะลบเฉพาะไฟล์ในโฟลเดอร์โปรแกรมเท่านั้น ไม่มีวันแตะต้องไฟล์รูป RAW ของคุณเด็ดขาด",
            font=self.f_small,
            text_color=TEXT_MUTED,
            anchor="w",
        ).pack(fill="x")

    def _make_stat_tile(self, parent, title: str, accent: str) -> ctk.StringVar:
        box = ctk.CTkFrame(parent, fg_color=BG_SUBCARD, corner_radius=12, border_width=1, border_color=BORDER)
        box.pack(side="left", fill="both", expand=True, padx=4)
        ctk.CTkLabel(
            box,
            text=title,
            font=ctk.CTkFont(family=UI_FONT, size=13, weight="bold"),
            text_color=accent,
            anchor="w",
        ).pack(fill="x", padx=12, pady=(8, 0))
        num_var = ctk.StringVar(value="-")
        ctk.CTkLabel(box, textvariable=num_var, font=self.f_stat, text_color=TEXT_MAIN, anchor="w").pack(
            fill="x", padx=12, pady=(0, 8)
        )
        return num_var

    def _change_font_size(self, choice: str) -> None:
        bump = 2 if choice == "ตัวใหญ่" else 0
        self.f_title.configure(size=22 + bump)
        self.f_h2.configure(size=15 + bump)
        self.f_body.configure(size=14 + bump)
        self.f_body_bold.configure(size=14 + bump)
        self.f_small.configure(size=13 + bump)
        self.f_btn.configure(size=15 + bump)
        self.f_stat.configure(size=22 + bump)
        self.f_log.configure(size=13 + bump)

    def _toggle_theme(self) -> None:
        ctk.set_appearance_mode(self.theme_var.get())

    def _get_pipeline(self):
        if self.pipeline is None:
            from culler.pipeline import CullingPipeline
            self.pipeline = CullingPipeline()
        return self.pipeline

    def _refresh_storage_info(self) -> None:
        ready = _fast_models_ready()
        self.model_status_var.set(
            "✔ โมเดล AI พร้อมใช้งานออฟไลน์ 100%" if ready else "⚠ ยังไม่ได้ดาวน์โหลดโมเดล AI (กดปุ่มด้านขวาเพื่อโหลดครั้งแรก)"
        )
        self.cache_size_var.set(_fmt_size(_dir_size_mb(CACHE_ROOT)))
        self.backup_size_var.set(_fmt_size(_dir_size_mb(BACKUP_ROOT)))
        self.models_size_var.set(_fmt_size(_dir_size_mb(MODELS_DIR)))
        env_mb = _dir_size_mb(ROOT_DIR / ".venv") + _dir_size_mb(ROOT_DIR / ".python") + _dir_size_mb(ROOT_DIR / ".uv_cache")
        self.env_size_var.set(_fmt_size(env_mb))

    def _download_models_in_app(self) -> None:
        if self.is_running:
            return
        self._set_busy(True)
        self.progress.set(0.05)
        self._log("กำลังดาวน์โหลดโมเดล AI (MediaPipe + OpenCLIP)...")

        def on_prog(pct: float, msg: str) -> None:
            self.after(0, lambda p=pct, m=msg: (self.progress.set(p), self.status_var.set(m), self._log(m)))

        def worker() -> None:
            try:
                from scripts.download_models import download_all
                download_all(progress_cb=on_prog)

                def done():
                    self.progress.set(1.0)
                    self._refresh_storage_info()
                    self._set_busy(False)
                    messagebox.showinfo("พร้อมใช้งาน!", "ดาวน์โหลดโมเดล AI เสร็จสมบูรณ์ พร้อมคัดรูปแบบออฟไลน์ 100% แล้วค่ะ!")
                    self.tabs.set("  ขั้นตอนที่ 1: คัดรูปด้วย AI  ")

                self.after(0, done)
            except Exception as exc:
                err_msg = str(exc)

                def on_err(msg=err_msg):
                    self.progress.set(0)
                    self.status_var.set(f"ดาวน์โหลดโมเดลไม่สำเร็จ: {msg}")
                    self._log(f"✖ Error: {msg}")
                    self._set_busy(False)
                    messagebox.showerror("ดาวน์โหลดไม่สำเร็จ", f"กรุณาตรวจสอบอินเทอร์เน็ตแล้วลองใหม่ค่ะ\n\n{msg}")

                self.after(0, on_err)

        threading.Thread(target=worker, daemon=True).start()

    def _clear_cache(self) -> None:
        if self.is_running:
            return
        mb = _dir_size_mb(CACHE_ROOT)
        if not messagebox.askyesno(
            "ล้าง Cache ภาพตัวอย่าง",
            f"ต้องการลบ Cache ภาพตัวอย่างทั้งหมด ({_fmt_size(mb)}) ใช่ไหมคะ?\n(ไม่กระทบไฟล์รูป RAW ต้นฉบับ และไม่ลบโมเดล AI)",
        ):
            return
        if CACHE_ROOT.exists():
            shutil.rmtree(CACHE_ROOT, ignore_errors=True)
        self.last_folder_id = None
        self._refresh_storage_info()
        self.status_var.set(f"ล้าง Cache เรียบร้อยแล้ว (คืนพื้นที่ {_fmt_size(mb)})")
        self._log(f"✔ ล้าง Cache ภาพตัวอย่างเรียบร้อย ({_fmt_size(mb)})")

    def _clear_backups(self) -> None:
        if self.is_running:
            return
        mb = _dir_size_mb(BACKUP_ROOT)
        if not messagebox.askyesno(
            "ล้าง Backup XMP เก่า",
            f"ต้องการลบไฟล์สำรอง XMP เก่าทั้งหมด ({_fmt_size(mb)}) ใช่ไหมคะ?\n(หลังลบแล้วจะไม่สามารถกด Undo รอบเก่าได้)",
        ):
            return
        if BACKUP_ROOT.exists():
            shutil.rmtree(BACKUP_ROOT, ignore_errors=True)
        self.last_cull_backup_id = None
        self.last_dev_backup_id = None
        self._refresh_storage_info()
        self.status_var.set("ล้างไฟล์ Backup XMP เก่าเรียบร้อยแล้ว")
        self._log(f"✔ ล้าง Backup XMP เก่าเรียบร้อย ({_fmt_size(mb)})")

    def _uninstall_app_data(self) -> None:
        if self.is_running:
            return
        ok1 = messagebox.askyesno(
            "ยืนยันการถอนการติดตั้ง (ขั้นที่ 1/2)",
            "ต้องการลบไฟล์โมเดล AI, Cache และ Backup ทั้งหมดของโปรแกรมใช่ไหมคะ?\n\n"
            "• ไฟล์รูป RAW และไฟล์ .xmp ในโฟลเดอร์งานของคุณจะไม่ถูกแตะต้อง 100%\n"
            "• หลังลบเสร็จ โปรแกรมจะปิดตัวลง และคุณสามารถรันไฟล์ 3_Uninstall หรือลบโฟลเดอร์โปรแกรมทิ้งได้ทันที",
        )
        if not ok1:
            return
        ok2 = messagebox.askyesno(
            "ยืนยันอีกครั้ง (ขั้นที่ 2/2)",
            "ยืนยันลบข้อมูลโมเดล AI + Cache + Backup ทั้งหมดตอนนี้เลยใช่ไหมคะ?",
        )
        if not ok2:
            return

        for d in (CACHE_ROOT, BACKUP_ROOT, MODELS_DIR, ROOT_DIR / ".uv_cache", ROOT_DIR / ".cache_mpl"):
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)

        uninstall_hint = "3_Uninstall_Mac.command" if IS_MAC else "3_Uninstall_Windows.bat"
        messagebox.showinfo(
            "ลบข้อมูลโปรแกรมเรียบร้อย",
            f"ลบโมเดล AI, Cache และ Backup ออกทั้งหมดแล้วค่ะ\n\n"
            f"หากต้องการลบตัว Python และโฟลเดอร์โปรแกรมออกให้เกลี้ยง 100%:\n"
            f"ปิดโปรแกรมนี้แล้วดับเบิลคลิก {uninstall_hint} หรือลบโฟลเดอร์โปรแกรมทิ้งได้เลยค่ะ",
        )
        self.destroy()

    def _log(self, msg: str) -> None:
        def _append():
            self.log_box.configure(state="normal")
            self.log_box.insert("end", msg + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")

        self.after(0, _append)

    def _clear_log(self) -> None:
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

    def _pick_folder(self) -> None:
        selected = filedialog.askdirectory(title="เลือกโฟลเดอร์ไฟล์รูปภาพ (RAW / JPG)")
        if selected:
            self.folder_var.set(selected)
            self._preview_folder_count()

    def _pick_preset_xmp(self) -> None:
        selected = filedialog.askopenfilename(
            title="เลือกไฟล์ Lightroom Preset (.xmp)",
            filetypes=[("Lightroom XMP Preset", "*.xmp"), ("All Files", "*.*")],
        )
        if selected:
            self.dev_preset_xmp_var.set(selected)

    def _preview_folder_count(self) -> None:
        folder = self.folder_var.get().strip().strip('"')
        if not folder or not Path(folder).is_dir():
            self.file_count_var.set("ยังไม่ได้เลือกโฟลเดอร์ หรือไม่พบโฟลเดอร์นี้")
            return
        try:
            files = _fast_scan_folder(folder, include_subfolders=self.subfolders_var.get(), include_jpg=True)
            raw_cnt = sum(1 for p in files if p.suffix.lower() in RAW_EXTENSIONS)
            jpg_cnt = len(files) - raw_cnt
            self.file_count_var.set(f"พบทั้งหมด {len(files)} รูป  (ไฟล์ RAW: {raw_cnt} รูป, ไฟล์ JPG/อื่น: {jpg_cnt} รูป)")
        except Exception as exc:
            self.file_count_var.set(f"อ่านโฟลเดอร์ไม่ได้: {exc}")

    def _set_busy(self, busy: bool) -> None:
        self.is_running = busy
        state = "disabled" if busy else "normal"
        for btn in (self.start_btn, self.develop_btn, self.dl_models_btn, self.clear_cache_btn, self.clear_bak_btn, self.uninstall_btn):
            btn.configure(state=state)
        self.rescore_btn.configure(state="normal" if (not busy and self.last_folder_id) else "disabled")
        self.undo_cull_btn.configure(state="normal" if (not busy and self.last_cull_backup_id) else "disabled")
        self.undo_dev_btn.configure(state="normal" if (not busy and self.last_dev_backup_id) else "disabled")

    def _update_cull_summary_ui(self, summary: dict, xmp_res: dict) -> None:
        self.stat_keep.set(f"{summary['keep']} รูป")
        self.stat_maybe.set(f"{summary['maybe']} รูป")
        self.stat_reject.set(f"{summary['reject']} รูป")
        self.detail_stat_var.set(
            f"รวม {summary['total']} รูป  |  เบลอ: {summary['blurry']}  |  หลับตา: {summary['closed_eyes']}  |  "
            f"ชุดช็อตซ้ำ: {summary['burst_groups_multi']} กลุ่ม  |  เวลา: {summary['elapsed_sec']} วินาที ({summary['device'].upper()})"
        )
        self._log(
            f"✔ [ขั้นตอนที่ 1] เขียน XMP คัดรูปเสร็จ {xmp_res['written']} ไฟล์ "
            f"(อัปเดตเดิม {xmp_res['updated_existing']}, สร้างใหม่ {xmp_res['created_new']})"
        )
        self._refresh_storage_info()

    def _start_culling(self) -> None:
        if self.is_running:
            return
        if not _fast_models_ready():
            messagebox.showwarning(
                "ยังไม่ได้ดาวน์โหลดโมเดล AI",
                "กรุณากดปุ่ม 'ดาวน์โหลด / ตรวจสอบโมเดล AI' ในแท็บ 'จัดการพื้นที่ & ถอนการติดตั้ง' ก่อนใช้งานครั้งแรกค่ะ",
            )
            self.tabs.set("  จัดการพื้นที่ & ถอนการติดตั้ง  ")
            return

        folder = self.folder_var.get().strip().strip('"')
        if not folder or not Path(folder).is_dir():
            messagebox.showwarning("ยังไม่ได้เลือกโฟลเดอร์", "กรุณาเลือกโฟลเดอร์ที่มีไฟล์รูปภาพก่อนค่ะ")
            return

        try:
            found_files = _fast_scan_folder(folder, include_subfolders=self.subfolders_var.get(), include_jpg=True)
        except Exception as exc:
            messagebox.showerror("อ่านโฟลเดอร์ไม่ได้", str(exc))
            return

        if not found_files:
            msg = "ไม่พบไฟล์รูปภาพ (RAW / JPG) ในโฟลเดอร์นี้"
            if not self.subfolders_var.get():
                msg += "\n\nหากไฟล์รูปอยู่ในโฟลเดอร์ย่อย ลองเปิดสวิตช์ 'รวมโฟลเดอร์ย่อย' แล้วลองใหม่อีกครั้งค่ะ"
            self.status_var.set("ไม่พบไฟล์รูปภาพในโฟลเดอร์ที่เลือก")
            messagebox.showwarning("ไม่พบไฟล์รูปภาพ", msg)
            return

        self._clear_log()
        self._set_busy(True)
        self.progress.set(0)
        cfg = CullingConfig.from_preset(
            self.preset_var.get(),
            {
                "include_subfolders": self.subfolders_var.get(),
                "write_keywords": self.keywords_var.get(),
                "backup_existing_xmp": self.backup_var.get(),
            },
        )
        self._log(f"[ขั้นตอนที่ 1] เริ่มคัดรูปใน: {folder} (โหมด: {cfg.preset}, โมเดล: {cfg.clip_model_name})")

        stage_weights = {
            "scan": (0.0, 0.03),
            "extract": (0.03, 0.30),
            "face_sharp": (0.30, 0.68),
            "aesthetic": (0.68, 0.92),
            "group": (0.92, 0.96),
            "xmp": (0.96, 1.0),
            "done": (1.0, 1.0),
        }

        def on_progress(stage: str, cur: int, tot: int, msg: str) -> None:
            lo, hi = stage_weights.get(stage, (0.0, 1.0))
            val = lo + (hi - lo) * (cur / max(1, tot))
            self.after(0, lambda m=msg, v=val: (self.status_var.set(m), self.progress.set(v)))

        def worker() -> None:
            try:
                on_progress("scan", 0, 1, "กำลังโหลดโมดูล AI เข้าหน่วยความจำ...")
                pipe = self._get_pipeline()
                sess = pipe.run(folder, cfg, progress_cb=on_progress)
                on_progress("xmp", 0, 1, "กำลังเขียนไฟล์ XMP (ดาวและสี)...")
                xmp_res = self._apply_session_xmp(sess, cfg)

                self.last_folder_id = sess["folder_id"]
                self.last_folder = folder
                self.last_cull_backup_id = xmp_res.get("backup_id")

                def finish_ok():
                    self.progress.set(1.0)
                    self.status_var.set(
                        f"คัดรูปเสร็จสมบูรณ์ ({sess['summary']['total']} รูป) — สลับไปแท็บที่ 2 เพื่อปรับแสงต่อได้เลย!"
                    )
                    self._update_cull_summary_ui(sess["summary"], xmp_res)
                    self._log_highlights(sess)
                    self._set_busy(False)
                    messagebox.showinfo(
                        "ขั้นตอนที่ 1 เสร็จเรียบร้อย!",
                        f"คัดรูปทั้งหมด {sess['summary']['total']} รูป ใน {sess['summary']['elapsed_sec']} วินาที\n\n"
                        f"สีเขียว (4–5 ดาว): {sess['summary']['keep']} รูป\n"
                        f"สีเหลือง (3 ดาว): {sess['summary']['maybe']} รูป\n"
                        f"สีแดง (1–2 ดาว): {sess['summary']['reject']} รูป\n\n"
                        f"ใน Lightroom Classic: กด {SELECT_ALL_KEY} → คลิกขวา → Metadata → Read Metadata from Files",
                    )

                self.after(0, finish_ok)
            except Exception as exc:
                err_msg = str(exc)

                def on_error(msg=err_msg):
                    self.progress.set(0)
                    self.status_var.set(f"หยุดทำงาน: {msg}")
                    self._log(f"✖ Error: {msg}")
                    self._set_busy(False)
                    messagebox.showerror("เกิดข้อผิดพลาด", msg)

                self.after(0, on_error)

        threading.Thread(target=worker, daemon=True).start()

    def _start_auto_develop(self) -> None:
        if self.is_running:
            return
        folder = self.folder_var.get().strip().strip('"')
        if not folder or not Path(folder).is_dir():
            messagebox.showwarning("ยังไม่ได้เลือกโฟลเดอร์", "กรุณาเลือกโฟลเดอร์ที่มีไฟล์รูปภาพก่อนค่ะ")
            return

        self._set_busy(True)
        self.progress.set(0)
        dev_target = self.dev_target_var.get()
        dev_style = self.dev_style_var.get()
        dev_wb = self.dev_wb_var.get()
        dev_lens = self.dev_lens_var.get()
        dev_preset = self.dev_preset_xmp_var.get().strip()
        subf = self.subfolders_var.get()
        bak = self.backup_var.get()
        self._log(
            f"\n[ขั้นตอนที่ 2] เริ่มปรับแสงบาลานซ์ (กลุ่ม: {dev_target}, โทน: {dev_style}, WB: {dev_wb})..."
        )

        def on_progress(cur: int, tot: int, msg: str) -> None:
            val = 0.92 * (cur / max(1, tot))
            self.after(0, lambda m=msg, v=val: (self.status_var.set(m), self.progress.set(v)))

        def worker() -> None:
            try:
                on_progress(0, 1, "กำลังโหลดโมดูลปรับแสง...")
                from culler.auto_develop import DevelopConfig, run_auto_develop
                from culler.xmp_writer import apply_batch_develop

                cfg = DevelopConfig(
                    target_filter=dev_target,
                    style=dev_style,
                    wb_mode=dev_wb,
                    lens_corrections=dev_lens,
                    scene_consistency=True,
                    base_preset_xmp=dev_preset,
                    include_subfolders=subf,
                    backup_existing_xmp=bak,
                )
                dev_res = run_auto_develop(folder, cfg, progress_cb=on_progress)
                self.after(
                    0,
                    lambda: (
                        self.status_var.set("กำลังเขียนค่าปรับแสง (crs:*) ลงไฟล์ XMP..."),
                        self.progress.set(0.95),
                    ),
                )

                xmp_res = apply_batch_develop(
                    dev_res["items"],
                    backup_root=BACKUP_ROOT,
                    folder_id=dev_res["folder_id"],
                    backup_existing=cfg.backup_existing_xmp,
                )
                self.last_dev_folder_id = dev_res["folder_id"]
                self.last_dev_backup_id = xmp_res.get("backup_id")

                def finish_ok():
                    self.progress.set(1.0)
                    self.stat_dev.set(f"{dev_res['count']} รูป")
                    self.status_var.set(
                        f"ปรับแสงบาลานซ์ & ผิวขาวใสเสร็จสิ้น {dev_res['count']} รูป ใน {dev_res['elapsed_sec']} วินาที!"
                    )
                    self._log(
                        f"✨ [ขั้นตอนที่ 2] เขียนค่าปรับแสงสำเร็จ {xmp_res['written']} รูป "
                        f"(ค่าเฉลี่ย Exposure: {dev_res['avg_ev']:+.2f} EV, ใช้เวลา {dev_res['elapsed_sec']} วินาที)"
                    )
                    for it in dev_res["items"][:5]:
                        c = it["crs"]
                        wb_txt = c.get("crs:WhiteBalance", "Auto")
                        self._log(
                            f"   • {it['filename']}: Exp {c.get('crs:Exposure2012')} | HL {c.get('crs:Highlights2012')} | "
                            f"SH {c.get('crs:Shadows2012')} | WB {wb_txt}"
                        )
                    self._refresh_storage_info()
                    self._set_busy(False)
                    messagebox.showinfo(
                        "ขั้นตอนที่ 2 ปรับแสงเสร็จเรียบร้อย!",
                        f"ปรับแสงบาลานซ์ & ผิวขาวใสเสร็จสิ้น {dev_res['count']} รูป ({dev_res['elapsed_sec']} วินาที)\n"
                        f"ค่าเฉลี่ย Exposure ที่ปรับ: {dev_res['avg_ev']:+.2f} EV\n\n"
                        f"ดาวและสีจากขั้นตอนที่ 1 ยังอยู่ครบ และปรับ Slider ต่อใน Lightroom Classic ได้ทุกตัวค่ะ!",
                    )

                self.after(0, finish_ok)
            except Exception as exc:
                err_msg = str(exc)

                def on_error(msg=err_msg):
                    self.progress.set(0)
                    self.status_var.set(f"หยุดทำงาน: {msg}")
                    self._log(f"✖ Error: {msg}")
                    self._set_busy(False)
                    messagebox.showerror("ปรับแสงไม่สำเร็จ", msg)

                self.after(0, on_error)

        threading.Thread(target=worker, daemon=True).start()

    def _rescore_and_apply(self) -> None:
        if self.is_running or not self.last_folder_id:
            return
        self._set_busy(True)
        cfg = CullingConfig.from_preset(
            self.preset_var.get(),
            {"write_keywords": self.keywords_var.get(), "backup_existing_xmp": self.backup_var.get()},
        )
        self._log(f"\nปรับเกณฑ์คัดเป็นโหมด '{cfg.preset}' และอัปเดต XMP...")

        def worker() -> None:
            try:
                pipe = self._get_pipeline()
                sess = pipe.rescore_session(self.last_folder_id, cfg)
                xmp_res = self._apply_session_xmp(sess, cfg)
                self.last_cull_backup_id = xmp_res.get("backup_id")

                def done():
                    self.status_var.set(f"ปรับเกณฑ์คัดใหม่ ({cfg.preset}) และอัปเดต XMP เสร็จสิ้น!")
                    self._update_cull_summary_ui(sess["summary"], xmp_res)
                    self._set_busy(False)

                self.after(0, done)
            except Exception as exc:
                err_msg = str(exc)

                def on_error(msg=err_msg):
                    self.status_var.set(f"เกิดข้อผิดพลาด: {msg}")
                    self._log(f"✖ Error: {msg}")
                    self._set_busy(False)
                    messagebox.showerror("เกิดข้อผิดพลาด", msg)

                self.after(0, on_error)

        threading.Thread(target=worker, daemon=True).start()

    def _undo_cull_xmp(self) -> None:
        if self.is_running or not self.last_folder_id or not self.last_cull_backup_id:
            return
        if not messagebox.askyesno("ยืนยัน Undo คัดรูป", "ต้องการย้อนกลับไฟล์ XMP ก่อนขั้นตอนคัดรูปล่าสุดใช่ไหมคะ?"):
            return
        from culler.xmp_writer import restore_xmp_backup
        res = restore_xmp_backup(BACKUP_ROOT, self.last_folder_id, self.last_cull_backup_id)
        self._log(f"↩ [Undo คัดรูป] {res['message']}")
        self.status_var.set(res["message"])
        messagebox.showinfo("ย้อนกลับ XMP", res["message"])

    def _undo_dev_xmp(self) -> None:
        if self.is_running or not self.last_dev_folder_id or not self.last_dev_backup_id:
            return
        if not messagebox.askyesno(
            "ยืนยัน Undo เฉพาะการปรับแสง",
            "ต้องการย้อนกลับไฟล์ XMP ก่อนขั้นตอนปรับแสงล่าสุดใช่ไหมคะ?\n(ดาวและสีที่คัดไว้ในขั้นตอนที่ 1 จะยังอยู่เหมือนเดิม)",
        ):
            return
        from culler.xmp_writer import restore_xmp_backup
        res = restore_xmp_backup(BACKUP_ROOT, self.last_dev_folder_id, self.last_dev_backup_id)
        self._log(f"↩ [Undo ปรับแสง] {res['message']}")
        self.status_var.set(res["message"])
        messagebox.showinfo("ย้อนกลับการปรับแสง", res["message"])

    def _apply_session_xmp(self, sess: dict, cfg: CullingConfig) -> dict:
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
        from culler.xmp_writer import apply_batch_xmp
        return apply_batch_xmp(
            batch,
            backup_root=BACKUP_ROOT,
            folder_id=sess["folder_id"],
            write_keywords=cfg.write_keywords,
            backup_existing=cfg.backup_existing_xmp,
        )

    def _log_highlights(self, sess: dict) -> None:
        photos = sess["photos"]
        top3 = sorted(photos, key=lambda p: p["composite_score"], reverse=True)[:3]
        self._log("— ตัวอย่างรูปคะแนนสูงสุด (สีเขียว):")
        for p in top3:
            self._log(
                f"   ★{p['rating']} [{p['label']}] {p['meta']['filename']} "
                f"(รวม {p['composite_score']} | คม {p['sharpness']['sharpness_score']} | AI {p['aesthetic']['aesthetic_score']}) — {p['reason_text']}"
            )
        rejected = [p for p in photos if p["status"] == "reject"][:3]
        if rejected:
            self._log("— ตัวอย่างรูปที่คัดออก (สีแดง):")
            for p in rejected:
                self._log(f"   ★{p['rating']} [Red] {p['meta']['filename']} — {p['reason_text']}")


if __name__ == "__main__":
    try:
        app = CullerApp()
        app.mainloop()
    except Exception as exc:
        err_log = Path(__file__).resolve().parent / "startup_error.log"
        err_log.write_text(traceback.format_exc(), encoding="utf-8")
        try:
            messagebox.showerror("Aegis Startup Error", f"Failed to start app:\n{exc}\n\nDetails saved to:\n{err_log}")
        except Exception:
            pass
        raise
