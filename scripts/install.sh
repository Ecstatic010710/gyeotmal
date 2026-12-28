#!/usr/bin/env bash
# Install 곁말 as an Ubuntu desktop app on Jetson Orin Nano (JetPack 6.x).
#
# Works from both layouts:
#   * release archive : orin-reader/install.sh      (live_gui.py and pipeline/ beside it)
#   * source checkout : <repo>/scripts/install.sh   (app/live_gui.py, pipeline/ in <repo>)
#
# Usage: bash install.sh [/path/to/existing/venv/bin/python]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ -f "$here/pipeline/jetson_nano/client.py" ]]; then
  root="$here"                 # Flat release archive.
  entry="$root/live_gui.py"
elif [[ -f "$here/../pipeline/jetson_nano/client.py" ]]; then
  root="$(cd "$here/.." && pwd -P)"   # Source checkout.
  entry="$root/app/live_gui.py"
else
  echo "pipeline/jetson_nano/client.py를 찾을 수 없습니다. orin-reader.tar.gz를 풀거나 저장소 루트에서 실행하세요." >&2
  exit 1
fi
cd "$root"
if [[ ! -f pipeline/models/nano_ocr/detector.onnx ]]; then
  echo "모델이 없습니다. 릴리스 orin-reader.tar.gz를 사용하거나 'python3 scripts/download_models.py'로 pipeline/models/를 준비하세요." >&2
  exit 1
fi
py=${1:-"$root/pipeline/.venv_orin/bin/python"}
if [[ ! -x "$py" ]]; then
  if [[ $# -gt 0 ]]; then
    echo "기존 Orin 가상환경의 bin/python 경로를 확인하세요." >&2
    exit 1
  fi
  # Native JetPack 6 setup: creates pipeline/.venv_orin with PyTorch CUDA and ONNX Runtime GPU.
  bash pipeline/jetson_nano/run_orin.sh setup
fi
if ! "$py" -c 'import tkinter' || ! command -v espeak-ng >/dev/null || ! { command -v paplay || command -v aplay; } >/dev/null || ! command -v pactl >/dev/null || [[ -z "$(fc-list :lang=ko)" ]]; then
  sudo apt-get update
  sudo apt-get install -y python3-tk espeak-ng alsa-utils pulseaudio-utils fonts-noto-cjk fontconfig
fi
if ! "$py" -c 'from PIL import Image, ImageTk; assert hasattr(Image, "Resampling")'; then
  "$py" -m pip install 'Pillow>=9.1'
fi
"$py" -m pip install 'customtkinter==5.2.2'
font_dir="${XDG_DATA_HOME:-$HOME/.local/share}/fonts/orin-reader"
install -d "$font_dir"
install -m 644 assets/fonts/Pretendard-{Regular,Bold}.otf assets/fonts/Pretendard-LICENSE.txt "$font_dir/"
fc-cache -f "$font_dir"
"$py" - <<'PY'
import tkinter, torch, onnxruntime, cv2, pyclipper, transformers
from PIL import ImageTk
if not torch.cuda.is_available() or "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
    raise SystemExit("기존 Orin GPU 환경의 PyTorch CUDA와 ONNX Runtime GPU를 확인하세요.")
PY
"$py" - "$root" "$entry" <<'PY'
from pathlib import Path
import os, sys
root, entry = Path(sys.argv[1]), Path(sys.argv[2])
def quote(arg):
    value = str(arg).replace("%", "%%")
    for char in ('\\', '"', '`', '$'):
        value = value.replace(char, '\\' + char)
    return '"' + value.replace('\\', '\\\\') + '"'
folder = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "applications"
folder.mkdir(parents=True, exist_ok=True)
desktop = folder / "orin-reader.desktop"
desktop.write_text("\n".join((
    "[Desktop Entry]", "Type=Application", "Name=곁말", "GenericName=Orin OCR Translator",
    "Exec=" + quote(sys.executable) + " " + quote(entry),
    "Icon=" + str(root / "assets/logo/gyeotmal_icon.png").replace("\\", "\\\\"),
    "Terminal=false", "Categories=Graphics;Accessibility;", "",
)), encoding="utf-8")
print("설치 완료. Ubuntu 앱 목록에서 ‘곁말’을 실행하세요.")
PY
