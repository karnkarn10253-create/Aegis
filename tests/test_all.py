"""Automated verification tests for Aegis for mac cross-platform package."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

from culler.arw_extractor import scan_folder
from culler.auto_develop import DevelopConfig, compute_photo_develop
from culler.config import CullingConfig, RAW_EXTENSIONS, detect_compute_device
from culler.xmp_writer import apply_batch_develop, read_xmp_rating_label, restore_xmp_backup, write_xmp_sidecar

PKG_ROOT = Path(__file__).resolve().parent.parent


def test_mac_command_scripts_have_unix_lf_line_endings():
    """macOS .command scripts MUST use LF (not CRLF) so bash never fails with ^M errors."""
    for name in ("1_Install_Mac.command", "2_Launch_Mac.command", "3_Uninstall_Mac.command"):
        raw = (PKG_ROOT / name).read_bytes()
        assert b"\r\n" not in raw, f"{name} contains Windows CRLF line endings!"
        assert raw.startswith(b"#!/bin/bash\n")


def test_windows_bat_scripts_have_crlf_and_ascii():
    """Windows .bat scripts MUST use CRLF and pure ASCII so cmd.exe never crashes on Thai Windows."""
    for name in ("1_Install_Windows.bat", "2_Launch_Windows.bat", "3_Uninstall_Windows.bat"):
        raw = (PKG_ROOT / name).read_bytes()
        assert b"\r\n" in raw, f"{name} missing CRLF!"
        assert b"\n" not in raw.replace(b"\r\n", b""), f"{name} has bare LF!"
        raw.decode("ascii")


def test_all_major_raw_formats_and_macos_appledouble_skip(tmp_path: Path):
    for ext in (".ARW", ".CR3", ".NEF", ".RAF", ".RW2", ".ORF", ".DNG"):
        assert ext.lower() in RAW_EXTENSIONS
        (tmp_path / f"IMG_001{ext}").write_bytes(b"raw")

    # Simulate macOS AppleDouble hidden metadata file on external drive -> must be skipped!
    (tmp_path / "._IMG_001.ARW").write_bytes(b"appledouble")
    (tmp_path / ".DS_Store").write_bytes(b"dsstore")
    # Matching RAW+JPG pair -> JPG should be deduplicated in favor of ARW
    (tmp_path / "IMG_001.JPG").write_bytes(b"jpg")

    found = scan_folder(str(tmp_path), include_jpg=True)
    names = {p.name for p in found}
    assert "._IMG_001.ARW" not in names
    assert ".DS_Store" not in names
    assert "IMG_001.JPG" not in names
    assert len(found) == 7


def test_device_detection_and_config_defaults():
    dev, label = detect_compute_device()
    assert dev in ("cuda", "mps", "cpu")
    assert len(label) > 0
    cfg = CullingConfig.from_preset("balanced")
    assert cfg.clip_model_name in ("ViT-L-14", "ViT-B-16")


def test_xmp_cull_and_develop_with_separate_undo(tmp_path: Path):
    raw_f = tmp_path / "P1000001.RW2"
    raw_f.write_bytes(b"lumix")
    write_xmp_sidecar(raw_f, rating=5, label="Green")

    rgb = np.full((240, 320, 3), [130, 128, 125], dtype=np.uint8)
    crs = compute_photo_develop(rgb, [], is_raw=True, as_shot_k=5600, as_shot_tint=4, config=DevelopConfig())
    clean_crs = {k: v for k, v in crs.items() if not k.startswith("_")}

    res = apply_batch_develop([{"path": str(raw_f), "crs": clean_crs}], tmp_path / "bak", "f1")
    assert res["written"] == 1
    assert read_xmp_rating_label(raw_f) == (5, "Green")
    assert 'crs:WhiteBalance="As Shot"' in raw_f.with_suffix(".xmp").read_text(encoding="utf-8")

    undo = restore_xmp_backup(tmp_path / "bak", "f1", res["backup_id"])
    assert undo["restored"] == 1
    assert read_xmp_rating_label(raw_f) == (5, "Green")


def test_desktop_app_instantiates_cleanly():
    import desktop_app

    app = desktop_app.CullerApp()
    app.update_idletasks()
    app._change_font_size("ตัวใหญ่")
    app._change_font_size("ตัวปกติ")
    app.destroy()
