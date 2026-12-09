#!/bin/bash
cd "$(dirname "$0")"
APP_DIR="$(pwd)"

echo "============================================================"
echo "  Aegis Photo Culler — macOS Uninstaller / ถอนการติดตั้ง"
echo "============================================================"
echo "App Folder: $APP_DIR"
echo ""
echo "เลือกสิ่งที่ต้องการลบ (ไม่แตะต้องไฟล์รูป RAW ของคุณ 100%):"
echo "  1) ล้างเฉพาะ Cache ภาพตัวอย่าง (คืนพื้นที่ แต่ยังใช้งานโปรแกรมได้ต่อ)"
echo "  2) ถอนการติดตั้งทั้งหมด (ลบ Python, ไลบรารี, โมเดล AI, Cache, Backup ในโฟลเดอร์นี้)"
echo "  3) ยกเลิก"
echo ""
read -p "พิมพ์เลข 1, 2 หรือ 3 แล้วกด Enter: " CHOICE

if [ "$CHOICE" = "1" ]; then
  rm -rf "$APP_DIR/cache" "$APP_DIR/.cache_mpl"
  echo ""
  echo "[OK] ล้าง Cache เรียบร้อยแล้ว!"
elif [ "$CHOICE" = "2" ]; then
  read -p "ยืนยันถอนการติดตั้งทั้งหมดใช่ไหม? พิมพ์ YES แล้วกด Enter: " CONFIRM
  if [ "$CONFIRM" = "YES" ] || [ "$CONFIRM" = "yes" ]; then
    rm -rf "$APP_DIR/.venv" "$APP_DIR/.python" "$APP_DIR/.uv_cache" \
           "$APP_DIR/models" "$APP_DIR/cache" "$APP_DIR/backups" "$APP_DIR/.cache_mpl"
    echo ""
    echo "[OK] ลบข้อมูลทั้งหมดเรียบร้อยแล้ว (Python, โมเดล AI, Cache, Backup)"
    echo "คุณสามารถลากโฟลเดอร์ '$APP_DIR' ลงถังขยะได้เลย (ไม่มีไฟล์ค้างในระบบ)"
  else
    echo "ยกเลิกการถอนการติดตั้ง"
  fi
else
  echo "ยกเลิก"
fi

echo ""
read -p "Press Enter to close..."
