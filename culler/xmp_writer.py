"""Safe Lightroom Classic XMP sidecar reader/writer preserving existing Develop edits."""
from __future__ import annotations

import json
import re
import shutil
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

XMP_NS = "http://ns.adobe.com/xap/1.0/"
RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
DC_NS = "http://purl.org/dc/elements/1.1/"

# Standard Lightroom Classic default Color Label Set names
VALID_LABELS = {"", "Red", "Yellow", "Green", "Blue", "Purple"}

XMP_TEMPLATE = """<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 7.0-c000">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:dc="http://purl.org/dc/elements/1.1/"
    xmp:Rating="{rating}"{label_attr}>
{keywords_block}  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"""


def read_xmp_rating_label(photo_path: str | Path) -> Tuple[Optional[int], Optional[str]]:
    """Read existing xmp:Rating and xmp:Label from sidecar .xmp if present."""
    xmp_path = Path(photo_path).with_suffix(".xmp")
    if not xmp_path.exists():
        return None, None

    try:
        text = xmp_path.read_text(encoding="utf-8", errors="ignore")
        root = ET.fromstring(text)
        desc = root.find(f".//{{{RDF_NS}}}Description")
        if desc is None:
            return None, None

        rating_val = desc.attrib.get(f"{{{XMP_NS}}}Rating")
        if rating_val is None:
            el = desc.find(f"{{{XMP_NS}}}Rating")
            if el is not None and el.text:
                rating_val = el.text.strip()

        label_val = desc.attrib.get(f"{{{XMP_NS}}}Label")
        if label_val is None:
            el = desc.find(f"{{{XMP_NS}}}Label")
            if el is not None and el.text:
                label_val = el.text.strip()

        rating_int = int(rating_val) if rating_val is not None and str(rating_val).lstrip("-").isdigit() else None
        return rating_int, label_val
    except Exception:
        return None, None


def _update_existing_xmp_text(
    text: str,
    rating: int,
    label: str,
    keywords: Optional[List[str]] = None,
) -> str:
    """
    Surgical text-level update on existing Lightroom Classic XMP so we NEVER alter
    any crs:* Develop settings, namespace prefixes, masks, or formatting Lightroom wrote.
    """
    # Locate the opening <rdf:Description ...> tag
    m = re.search(r"(<rdf:Description\b[^>]*)(/?>)", text, flags=re.DOTALL)
    if not m:
        # Unrecognized/corrupt XML fallback -> generate fresh valid XMP
        return _build_new_xmp(rating, label, keywords)

    open_tag = m.group(1)
    closing = m.group(2)

    # Ensure xmlns:xmp is declared on rdf:Description or ancestor
    if "xmlns:xmp=" not in text:
        open_tag += '\n    xmlns:xmp="http://ns.adobe.com/xap/1.0/"'

    # Remove any child <xmp:Rating> / <xmp:Label> tags so there are no duplicates
    body_after = text[m.end():]
    body_after = re.sub(r"\s*<xmp:Rating>.*?</xmp:Rating>", "", body_after, flags=re.DOTALL)
    body_after = re.sub(r"\s*<xmp:Label>.*?</xmp:Label>", "", body_after, flags=re.DOTALL)

    # Update or insert xmp:Rating attribute
    if re.search(r'\bxmp:Rating="[^"]*"', open_tag):
        open_tag = re.sub(r'\bxmp:Rating="[^"]*"', f'xmp:Rating="{rating}"', open_tag)
    else:
        open_tag += f'\n    xmp:Rating="{rating}"'

    # Update, insert, or remove xmp:Label attribute
    if label:
        if re.search(r'\bxmp:Label="[^"]*"', open_tag):
            open_tag = re.sub(r'\bxmp:Label="[^"]*"', f'xmp:Label="{label}"', open_tag)
        else:
            open_tag += f'\n    xmp:Label="{label}"'
    else:
        open_tag = re.sub(r'\s*\bxmp:Label="[^"]*"', "", open_tag)

    updated = text[: m.start()] + open_tag + closing + body_after

    # Optionally append AI keywords into dc:subject without removing existing user keywords
    if keywords:
        updated = _merge_keywords_into_xmp(updated, keywords)

    return updated


def _merge_keywords_into_xmp(text: str, keywords: List[str]) -> str:
    clean_kws = [k.strip() for k in keywords if k.strip()]
    if not clean_kws:
        return text

    # If <dc:subject><rdf:Bag> already exists, append missing <li> items
    bag_match = re.search(r"(<dc:subject>\s*<rdf:Bag>)(.*?)(</rdf:Bag>\s*</dc:subject>)", text, flags=re.DOTALL)
    if bag_match:
        existing_body = bag_match.group(2)
        additions = []
        for kw in clean_kws:
            if f"<rdf:li>{kw}</rdf:li>" not in existing_body:
                additions.append(f"\n     <rdf:li>{kw}</rdf:li>")
        if not additions:
            return text
        return (
            text[: bag_match.end(2)]
            + "".join(additions)
            + text[bag_match.start(3):]
        )

    # Otherwise insert <dc:subject> before </rdf:Description>
    if "xmlns:dc=" not in text:
        text = re.sub(
            r"(<rdf:Description\b)",
            r'\1\n    xmlns:dc="http://purl.org/dc/elements/1.1/"',
            text,
            count=1,
        )

    items_xml = "\n".join(f"     <rdf:li>{kw}</rdf:li>" for kw in clean_kws)
    block = f"\n   <dc:subject>\n    <rdf:Bag>\n{items_xml}\n    </rdf:Bag>\n   </dc:subject>\n  "

    # Handle self-closing <rdf:Description ... />
    if "</rdf:Description>" not in text:
        text = re.sub(
            r"(<rdf:Description\b[^>]*)\s*/>",
            rf"\1>{block}</rdf:Description>",
            text,
            count=1,
            flags=re.DOTALL,
        )
        return text

    return text.replace("</rdf:Description>", f"{block}</rdf:Description>", 1)


def _build_new_xmp(rating: int, label: str, keywords: Optional[List[str]] = None) -> str:
    label_attr = f'\n    xmp:Label="{label}"' if label else ""
    keywords_block = ""
    if keywords:
        clean_kws = [k.strip() for k in keywords if k.strip()]
        if clean_kws:
            items = "\n".join(f"     <rdf:li>{kw}</rdf:li>" for kw in clean_kws)
            keywords_block = f"   <dc:subject>\n    <rdf:Bag>\n{items}\n    </rdf:Bag>\n   </dc:subject>\n"
    return XMP_TEMPLATE.format(rating=rating, label_attr=label_attr, keywords_block=keywords_block)


def write_xmp_sidecar(
    photo_path: str | Path,
    rating: int,
    label: str,
    keywords: Optional[List[str]] = None,
) -> Path:
    """Write or safely update a single Lightroom Classic .xmp sidecar file."""
    rating = max(0, min(5, int(rating)))
    label = label if label in VALID_LABELS else ""

    xmp_path = Path(photo_path).with_suffix(".xmp")
    if xmp_path.exists():
        original = xmp_path.read_text(encoding="utf-8", errors="ignore")
        new_content = _update_existing_xmp_text(original, rating, label, keywords)
    else:
        new_content = _build_new_xmp(rating, label, keywords)

    # Atomic-ish write via temporary file in same directory
    tmp_path = xmp_path.with_suffix(".xmp.tmp")
    tmp_path.write_text(new_content, encoding="utf-8")
    tmp_path.replace(xmp_path)
    return xmp_path


def apply_batch_xmp(
    items: List[Dict],
    backup_root: Path,
    folder_id: str,
    write_keywords: bool = False,
    backup_existing: bool = True,
) -> Dict:
    """
    Apply XMP ratings and labels to a batch of culled photos.
    Backs up pre-existing .xmp files and tracks newly created .xmp files so Undo works cleanly.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = backup_root / folder_id / ts
    manifest: Dict = {
        "timestamp": ts,
        "folder_id": folder_id,
        "backed_up": [],   # [{"xmp_path": ..., "backup_file": ...}]
        "created": [],     # [xmp_path, ...]
    }

    written_count = 0
    updated_count = 0
    created_count = 0
    errors: List[str] = []

    for idx, item in enumerate(items):
        photo_path = Path(item["path"])
        rating = int(item.get("rating", 0))
        label = str(item.get("label", ""))
        status = str(item.get("status", ""))

        kws: Optional[List[str]] = None
        if write_keywords:
            kws = []
            if status == "keep":
                kws.append("AI_Keep")
            elif status == "maybe":
                kws.append("AI_Maybe")
            elif status == "reject":
                kws.append("AI_Reject")
            if item.get("eyes_closed"):
                kws.append("AI_EyesClosed")
            if item.get("is_blurry"):
                kws.append("AI_Blurry")

        xmp_path = photo_path.with_suffix(".xmp")
        existed = xmp_path.exists()

        try:
            if existed and backup_existing:
                backup_dir.mkdir(parents=True, exist_ok=True)
                bak_file = backup_dir / f"{idx:05d}_{xmp_path.name}"
                shutil.copy2(xmp_path, bak_file)
                manifest["backed_up"].append(
                    {"xmp_path": str(xmp_path), "backup_file": str(bak_file)}
                )
            elif not existed:
                manifest["created"].append(str(xmp_path))

            write_xmp_sidecar(photo_path, rating=rating, label=label, keywords=kws)
            written_count += 1
            if existed:
                updated_count += 1
            else:
                created_count += 1
        except Exception as exc:
            errors.append(f"{photo_path.name}: {exc}")

    # Save undo manifest
    backup_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = backup_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "written": written_count,
        "updated_existing": updated_count,
        "created_new": created_count,
        "errors": errors,
        "backup_id": ts,
        "manifest_path": str(manifest_path),
    }


XMP_DEVELOP_TEMPLATE = """<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 7.0-c000">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
    crs:Version="17.0"
    crs:ProcessVersion="15.4"
    crs:HasSettings="True"{crs_attrs}>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"""


def _update_existing_xmp_develop(text: str, crs_attrs: Dict[str, str]) -> str:
    """
    Surgically merge crs:* Develop settings into an existing Lightroom Classic .xmp file
    while preserving xmp:Rating, xmp:Label, dc:subject, and all other metadata intact.
    """
    m = re.search(r"(<rdf:Description\b[^>]*)(/?>)", text, flags=re.DOTALL)
    if not m:
        return _build_new_develop_xmp(crs_attrs)

    open_tag = m.group(1)
    closing = m.group(2)
    body_after = text[m.end():]

    if "xmlns:crs=" not in text:
        open_tag += '\n    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"'

    full_attrs = {
        "crs:Version": "17.0",
        "crs:ProcessVersion": "15.4",
        "crs:HasSettings": "True",
    }
    full_attrs.update({k: str(v) for k, v in crs_attrs.items() if k.startswith("crs:")})

    # If resetting White Balance to "As Shot", strip any stale Custom Temperature/Tint values!
    if full_attrs.get("crs:WhiteBalance") == "As Shot":
        for stale_key in ("crs:Temperature", "crs:Tint"):
            open_tag = re.sub(rf'\s*\b{re.escape(stale_key)}="[^"]*"', "", open_tag)
            body_after = re.sub(
                rf"\s*<{re.escape(stale_key)}>.*?</{re.escape(stale_key)}>",
                "",
                body_after,
                flags=re.DOTALL,
            )

    for key, val in full_attrs.items():
        # Escape quotes defensively
        safe_val = val.replace('"', "&quot;")
        attr_pat = rf'\b{re.escape(key)}="[^"]*"'
        if re.search(attr_pat, open_tag):
            open_tag = re.sub(attr_pat, f'{key}="{safe_val}"', open_tag)
        else:
            open_tag += f'\n    {key}="{safe_val}"'
        # Remove any conflicting child element form
        body_after = re.sub(
            rf"\s*<{re.escape(key)}>.*?</{re.escape(key)}>", "", body_after, flags=re.DOTALL
        )

    return text[: m.start()] + open_tag + closing + body_after


def _build_new_develop_xmp(crs_attrs: Dict[str, str]) -> str:
    lines = []
    for k, v in crs_attrs.items():
        if not k.startswith("crs:") or k in ("crs:Version", "crs:ProcessVersion", "crs:HasSettings"):
            continue
        safe_val = str(v).replace('"', "&quot;")
        lines.append(f'\n    {k}="{safe_val}"')
    return XMP_DEVELOP_TEMPLATE.format(crs_attrs="".join(lines))


def write_xmp_develop(photo_path: str | Path, crs_attrs: Dict[str, str]) -> Path:
    """Write or safely merge Lightroom Classic crs:* Develop settings into .xmp sidecar."""
    xmp_path = Path(photo_path).with_suffix(".xmp")
    if xmp_path.exists():
        original = xmp_path.read_text(encoding="utf-8", errors="ignore")
        new_content = _update_existing_xmp_develop(original, crs_attrs)
    else:
        new_content = _build_new_develop_xmp(crs_attrs)

    tmp_path = xmp_path.with_suffix(".xmp.tmp")
    tmp_path.write_text(new_content, encoding="utf-8")
    tmp_path.replace(xmp_path)
    return xmp_path


def apply_batch_develop(
    items: List[Dict],
    backup_root: Path,
    folder_id: str,
    backup_existing: bool = True,
) -> Dict:
    """
    Write crs:* Develop settings for a batch of photos with a separate 'develop' backup
    so users can Undo Step 2 without losing Step 1 ratings & labels!
    """
    ts = "dev_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = backup_root / folder_id / ts
    manifest: Dict = {
        "timestamp": ts,
        "type": "develop",
        "folder_id": folder_id,
        "backed_up": [],
        "created": [],
    }

    written = 0
    updated = 0
    created = 0
    errors: List[str] = []

    for idx, item in enumerate(items):
        photo_path = Path(item["path"])
        crs_attrs = item.get("crs", {})
        xmp_path = photo_path.with_suffix(".xmp")
        existed = xmp_path.exists()

        try:
            if existed and backup_existing:
                backup_dir.mkdir(parents=True, exist_ok=True)
                bak_file = backup_dir / f"{idx:05d}_{xmp_path.name}"
                shutil.copy2(xmp_path, bak_file)
                manifest["backed_up"].append(
                    {"xmp_path": str(xmp_path), "backup_file": str(bak_file)}
                )
            elif not existed:
                manifest["created"].append(str(xmp_path))

            write_xmp_develop(photo_path, crs_attrs)
            written += 1
            if existed:
                updated += 1
            else:
                created += 1
        except Exception as exc:
            errors.append(f"{photo_path.name}: {exc}")

    backup_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = backup_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "written": written,
        "updated_existing": updated,
        "created_new": created,
        "errors": errors,
        "backup_id": ts,
    }


def restore_xmp_backup(backup_root: Path, folder_id: str, backup_id: Optional[str] = None) -> Dict:
    """Restore previous XMP files and delete newly created ones from the latest (or specified) backup."""
    folder_bak = backup_root / folder_id
    if not folder_bak.exists():
        return {"restored": 0, "removed": 0, "message": "ไม่พบข้อมูล Backup สำหรับโฟลเดอร์นี้"}

    if backup_id:
        target_dir = folder_bak / backup_id
    else:
        subdirs = sorted([p for p in folder_bak.iterdir() if p.is_dir()], reverse=True)
        if not subdirs:
            return {"restored": 0, "removed": 0, "message": "ไม่พบข้อมูล Backup"}
        target_dir = subdirs[0]

    manifest_path = target_dir / "manifest.json"
    if not manifest_path.exists():
        return {"restored": 0, "removed": 0, "message": "ไม่พบไฟล์ manifest.json"}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    restored = 0
    removed = 0

    for entry in manifest.get("backed_up", []):
        src = Path(entry["backup_file"])
        dst = Path(entry["xmp_path"])
        if src.exists():
            shutil.copy2(src, dst)
            restored += 1

    for created_path in manifest.get("created", []):
        p = Path(created_path)
        if p.exists():
            p.unlink()
            removed += 1

    return {
        "restored": restored,
        "removed": removed,
        "backup_id": manifest.get("timestamp"),
        "message": f"ย้อนกลับสำเร็จ: กู้คืน {restored} ไฟล์เดิม และลบ {removed} ไฟล์ XMP ที่สร้างใหม่",
    }
