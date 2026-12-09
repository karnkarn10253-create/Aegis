#!/bin/bash
cd "$(dirname "$0")"
APP_DIR="$(pwd)"

if [ ! -x "$APP_DIR/.venv/bin/python" ]; then
  echo "ยังไม่ได้ติดตั้งโปรแกรม กรุณาดับเบิลคลิก '1_Install_Mac.command' ก่อนครับ/ค่ะ"
  read -p "Press Enter to close..."
  exit 1
fi

export MPLCONFIGDIR="$APP_DIR/.cache_mpl"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export PYTHONPATH="$APP_DIR"

"$APP_DIR/.venv/bin/python" "$APP_DIR/desktop_app.py"
