#!/bin/bash
set -e

cd "$(dirname "$0")"
SRC_DIR="$(pwd)"

echo "============================================================"
echo "  Aegis Photo Culler & Auto-Balance — macOS Installer"
echo "============================================================"
echo "Current folder: $SRC_DIR"
echo ""
echo "เลือกโฟลเดอร์หรือไดรฟ์ที่ต้องการติดตั้ง:"
echo "  - กด Enter เลย = ติดตั้งในโฟลเดอร์ปัจจุบัน"
echo "  - หรือพิมพ์ Path ปลายทาง (เช่น /Applications/Aegis หรือ /Volumes/MySSD/Aegis)"
echo ""
read -p "Install path [Enter=current]: " TARGET_INPUT

if [ -n "$TARGET_INPUT" ]; then
  # Expand leading ~ if provided
  APP_DIR="${TARGET_INPUT/#\~/$HOME}"
else
  APP_DIR="$SRC_DIR"
fi

echo ""
echo "Target install folder: $APP_DIR"

if [ "$APP_DIR" != "$SRC_DIR" ]; then
  echo "Copying program files to '$APP_DIR'..."
  mkdir -p "$APP_DIR"
  cp -R "$SRC_DIR/culler" "$SRC_DIR/scripts" "$SRC_DIR/tests" "$APP_DIR/"
  for f in desktop_app.py cli.py requirements.txt README.md 2_Launch_Mac.command 3_Uninstall_Mac.command; do
    if [ -f "$SRC_DIR/$f" ]; then
      cp "$SRC_DIR/$f" "$APP_DIR/$f"
    fi
  done
  cd "$APP_DIR"
fi

ARCH="$(uname -m)"
if [ "$ARCH" = "arm64" ]; then
  echo "[INFO] Detected Apple Silicon Mac (M1/M2/M3/M4) — Apple GPU (MPS) enabled!"
else
  echo "[INFO] Detected Intel Mac ($ARCH) — CPU mode (using fast lightweight AI model)"
fi

export UV_PYTHON_INSTALL_DIR="$APP_DIR/.python"
export UV_CACHE_DIR="$APP_DIR/.uv_cache"
export HF_HOME="$APP_DIR/models/hf_cache"
export HUGGINGFACE_HUB_CACHE="$APP_DIR/models/hf_cache"
export MPLCONFIGDIR="$APP_DIR/.cache_mpl"

UV_BIN=""
if command -v uv >/dev/null 2>&1; then
  UV_BIN="$(command -v uv)"
elif [ -x "$HOME/.local/bin/uv" ]; then
  UV_BIN="$HOME/.local/bin/uv"
else
  echo ""
  echo "[1/4] Installing uv (fast Python manager)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  UV_BIN="$HOME/.local/bin/uv"
fi

echo ""
echo "[2/4] Setting up self-contained Python 3.12 virtual environment..."
"$UV_BIN" venv "$APP_DIR/.venv" --python 3.12

echo ""
echo "[3/4] Installing PyTorch and AI culling libraries..."
"$UV_BIN" pip install --python "$APP_DIR/.venv/bin/python" torch torchvision
"$UV_BIN" pip install --python "$APP_DIR/.venv/bin/python" -r "$APP_DIR/requirements.txt"

echo ""
echo "[4/4] Downloading AI models for offline use (one-time download)..."
"$APP_DIR/.venv/bin/python" "$APP_DIR/scripts/download_models.py"

chmod +x "$APP_DIR/2_Launch_Mac.command" "$APP_DIR/3_Uninstall_Mac.command" 2>/dev/null || true

echo ""
echo "============================================================"
echo "  Installation Complete! / ติดตั้งเสร็จสมบูรณ์!"
echo "  Installed to: $APP_DIR"
echo "  Double-click '2_Launch_Mac.command' inside that folder."
echo "============================================================"
read -p "Press Enter to close..."
