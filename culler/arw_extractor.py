"""Universal All-RAW (Sony/Canon CR3/Nikon/Fuji/Lumix/DNG) & JPEG preview + EXIF extractor."""
from __future__ import annotations

import hashlib
import io
import os
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import exifread
import rawpy
from PIL import Image, ImageOps

from .config import RAW_EXTENSIONS, IMAGE_EXTENSIONS


@dataclass
class PhotoMeta:
    photo_id: str
    path: str
    filename: str
    ext: str
    is_raw: bool
    file_size: int
    timestamp: float
    date_str: str
    camera: str = ""
    lens: str = ""
    focal_length: str = ""
    aperture: str = ""
    shutter: str = ""
    iso: str = ""
    width: int = 0
    height: int = 0
    preview_path: str = ""
    thumb_path: str = ""
    has_existing_xmp: bool = False
    existing_rating: Optional[int] = None
    existing_label: Optional[str] = None

    def to_dict(self) -> Dict:
        return asdict(self)


def folder_cache_id(folder: str) -> str:
    norm = os.path.normcase(os.path.abspath(folder))
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:12]


def scan_folder(
    folder: str,
    include_subfolders: bool = False,
    include_jpg: bool = True,
) -> List[Path]:
    """Scan a folder for RAW (prioritized over matching RAW+JPG pairs) and image files.
    Automatically skips hidden files and macOS AppleDouble '._*' metadata files.
    """
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"ไม่พบโฟลเดอร์: {folder}")

    iterator = root.rglob("*") if include_subfolders else root.iterdir()
    raw_files: List[Path] = []
    img_files: List[Path] = []

    for p in iterator:
        if not p.is_file():
            continue
        if p.name.startswith(".") or p.name.startswith("._"):
            continue
        ext = p.suffix.lower()
        if ext in RAW_EXTENSIONS:
            raw_files.append(p)
        elif include_jpg and ext in IMAGE_EXTENSIONS:
            img_files.append(p)

    # Deduplicate RAW+JPG pairs in the same directory (keep the RAW file)
    raw_keys = {(str(p.parent).lower(), p.stem.lower()) for p in raw_files}
    filtered_imgs = [
        p for p in img_files if (str(p.parent).lower(), p.stem.lower()) not in raw_keys
    ]

    all_files = raw_files + filtered_imgs
    all_files.sort(key=lambda p: (str(p.parent).lower(), p.name.lower()))
    return all_files


def _ratio_to_str(val) -> str:
    try:
        if hasattr(val, "num") and hasattr(val, "den"):
            if val.den == 0:
                return ""
            if val.num < val.den and val.num > 0:
                inv = round(val.den / val.num)
                return f"1/{inv}s"
            res = val.num / val.den
            return f"{res:.1f}s" if res != int(res) else f"{int(res)}s"
        return str(val)
    except Exception:
        return ""


def _extract_exif_from_stream(stream, fallback_mtime: float) -> Tuple[Dict[str, str], float, Optional[int], bool]:
    """Parse EXIF tags from a file or BytesIO stream. Returns (info, timestamp, orientation, found_dt)."""
    info: Dict[str, str] = {
        "date_str": "",
        "camera": "",
        "lens": "",
        "focal_length": "",
        "aperture": "",
        "shutter": "",
        "iso": "",
    }
    timestamp = fallback_mtime
    orientation: Optional[int] = None
    found_dt = False

    try:
        tags = exifread.process_file(stream, details=False, strict=False)
        orient_tag = tags.get("Image Orientation")
        if orient_tag and hasattr(orient_tag, "values") and orient_tag.values:
            try:
                orientation = int(orient_tag.values[0])
            except Exception:
                orientation = None

        dt_tag = tags.get("EXIF DateTimeOriginal") or tags.get("Image DateTime")
        if dt_tag:
            dt_text = str(dt_tag).strip()
            info["date_str"] = dt_text
            try:
                dt_obj = datetime.strptime(dt_text, "%Y:%m:%d %H:%M:%S")
                ts = dt_obj.timestamp()
                subsec_tag = tags.get("EXIF SubSecTimeOriginal")
                if subsec_tag:
                    sub_digits = "".join(c for c in str(subsec_tag) if c.isdigit())
                    if sub_digits:
                        ts += float(f"0.{sub_digits}")
                timestamp = ts
                found_dt = True
            except Exception:
                pass

        model = tags.get("Image Model")
        if model:
            info["camera"] = str(model).strip()

        lens = tags.get("EXIF LensModel")
        if lens:
            info["lens"] = str(lens).strip()

        fl = tags.get("EXIF FocalLength")
        if fl and hasattr(fl, "values") and fl.values:
            v = fl.values[0]
            if hasattr(v, "num") and v.den:
                info["focal_length"] = f"{int(round(v.num / v.den))}mm"

        fn = tags.get("EXIF FNumber")
        if fn and hasattr(fn, "values") and fn.values:
            v = fn.values[0]
            if hasattr(v, "num") and v.den:
                info["aperture"] = f"f/{v.num / v.den:.1f}"

        exp = tags.get("EXIF ExposureTime")
        if exp and hasattr(exp, "values") and exp.values:
            info["shutter"] = _ratio_to_str(exp.values[0])

        iso = tags.get("EXIF ISOSpeedRatings") or tags.get("EXIF PhotographicSensitivity")
        if iso:
            info["iso"] = f"ISO {str(iso).strip()}"
    except Exception:
        pass

    if not info["date_str"]:
        info["date_str"] = datetime.fromtimestamp(timestamp).strftime("%Y:%m:%d %H:%M:%S")
    return info, timestamp, orientation, found_dt


def _parse_exif(path: Path) -> Tuple[Dict[str, str], float, Optional[int], bool]:
    mtime = path.stat().st_mtime
    try:
        with open(path, "rb") as f:
            return _extract_exif_from_stream(f, mtime)
    except Exception:
        return (
            {
                "date_str": datetime.fromtimestamp(mtime).strftime("%Y:%m:%d %H:%M:%S"),
                "camera": "",
                "lens": "",
                "focal_length": "",
                "aperture": "",
                "shutter": "",
                "iso": "",
            },
            mtime,
            None,
            False,
        )


def _apply_exif_orientation(
    img: Image.Image,
    outer_orientation: Optional[int],
    raw_flip: Optional[int] = None,
) -> Image.Image:
    """Ensure RAW embedded previews across Sony, Canon, Nikon, Fuji, and Lumix are upright."""
    exif = img.getexif()
    jpeg_orient = exif.get(274) if exif else None

    if jpeg_orient and jpeg_orient != 1:
        return ImageOps.exif_transpose(img)

    # Determine orientation from outer EXIF or LibRaw sizes.flip (0=0, 3=180, 5=90CCW, 6=90CW)
    orient = outer_orientation
    if orient is None and raw_flip in (3, 5, 6):
        orient = {3: 3, 5: 8, 6: 6}.get(raw_flip)

    if orient in (6, 8) and img.width > img.height:
        if orient == 6:
            return img.rotate(-90, expand=True)
        elif orient == 8:
            return img.rotate(90, expand=True)
    elif orient == 3:
        return img.rotate(180, expand=True)

    return img


def _extract_pil_and_embedded_exif(
    path: Path,
    is_raw: bool,
    outer_orientation: Optional[int],
    need_exif_fallback: bool,
    fallback_mtime: float,
) -> Tuple[Image.Image, Optional[Tuple[Dict[str, str], float]]]:
    """
    Extract high-speed embedded JPEG preview from any camera RAW (ARW/CR3/NEF/RAF/RW2/ORF/DNG).
    For Canon .CR3 (ISO BMFF) where outer exifread cannot read DateTimeOriginal, also reads EXIF
    from the embedded JPEG preview bytes!
    """
    embedded_exif: Optional[Tuple[Dict[str, str], float]] = None

    if not is_raw:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            return im.convert("RGB"), None

    with rawpy.imread(str(path)) as raw:
        raw_flip = getattr(getattr(raw, "sizes", None), "flip", None)
        try:
            thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                if need_exif_fallback:
                    j_info, j_ts, j_orient, j_found = _extract_exif_from_stream(
                        io.BytesIO(thumb.data), fallback_mtime
                    )
                    if j_found or j_info.get("camera"):
                        embedded_exif = (j_info, j_ts)
                    if outer_orientation is None and j_orient is not None:
                        outer_orientation = j_orient

                with Image.open(io.BytesIO(thumb.data)) as im:
                    im = _apply_exif_orientation(im, outer_orientation, raw_flip)
                    return im.convert("RGB"), embedded_exif
            elif thumb.format == rawpy.ThumbFormat.BITMAP:
                im = Image.fromarray(thumb.data)
                im = _apply_exif_orientation(im, outer_orientation, raw_flip)
                return im.convert("RGB"), None
        except Exception:
            pass

        rgb = raw.postprocess(
            half_size=True,
            use_camera_wb=True,
            no_auto_bright=False,
            output_bps=8,
        )
        return Image.fromarray(rgb), None


def extract_photo(
    path: Path,
    cache_dir: Path,
    preview_max_size: int = 1600,
    thumb_size: int = 480,
) -> PhotoMeta:
    """Extract metadata, cached preview JPEG, and grid thumbnail for a single photo."""
    st = path.stat()
    ext = path.suffix.lower()
    is_raw = ext in RAW_EXTENSIONS

    key_src = f"{os.path.normcase(str(path))}|{st.st_size}|{int(st.st_mtime)}"
    photo_id = hashlib.sha1(key_src.encode("utf-8")).hexdigest()[:16]

    previews_dir = cache_dir / "previews"
    thumbs_dir = cache_dir / "thumbs"
    previews_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    preview_path = previews_dir / f"{photo_id}.jpg"
    thumb_path = thumbs_dir / f"{photo_id}.jpg"

    exif_info, timestamp, outer_orientation, found_dt = _parse_exif(path)

    if preview_path.exists() and thumb_path.exists():
        with Image.open(preview_path) as im:
            w, h = im.size
    else:
        img, emb_exif = _extract_pil_and_embedded_exif(
            path,
            is_raw=is_raw,
            outer_orientation=outer_orientation,
            need_exif_fallback=(not found_dt),
            fallback_mtime=st.st_mtime,
        )
        if emb_exif is not None:
            e_info, e_ts = emb_exif
            timestamp = e_ts
            for k, v in e_info.items():
                if v and not exif_info.get(k):
                    exif_info[k] = v
            if e_info.get("date_str"):
                exif_info["date_str"] = e_info["date_str"]

        if max(img.size) > preview_max_size:
            img.thumbnail((preview_max_size, preview_max_size), Image.Resampling.LANCZOS)
        w, h = img.size
        img.save(preview_path, format="JPEG", quality=88, optimize=True)

        thumb = img.copy()
        thumb.thumbnail((thumb_size, thumb_size), Image.Resampling.LANCZOS)
        thumb.save(thumb_path, format="JPEG", quality=82, optimize=True)

    xmp_path = path.with_suffix(".xmp")
    has_xmp = xmp_path.exists()

    return PhotoMeta(
        photo_id=photo_id,
        path=str(path),
        filename=path.name,
        ext=ext,
        is_raw=is_raw,
        file_size=st.st_size,
        timestamp=timestamp,
        date_str=exif_info["date_str"],
        camera=exif_info["camera"],
        lens=exif_info["lens"],
        focal_length=exif_info["focal_length"],
        aperture=exif_info["aperture"],
        shutter=exif_info["shutter"],
        iso=exif_info["iso"],
        width=w,
        height=h,
        preview_path=str(preview_path),
        thumb_path=str(thumb_path),
        has_existing_xmp=has_xmp,
    )
