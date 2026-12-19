#!/data/data/com.termux/files/usr/bin/bash
set -eu

if [ -z "${PREFIX:-}" ] || ! command -v pkg >/dev/null 2>&1; then
    echo "Run this script inside Termux." >&2
    exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
    pkg update -y
    pkg install -y python
fi

if ! python3 -c 'import numpy' >/dev/null 2>&1; then
    pkg update -y
    pkg install -y python-numpy
fi

if ! command -v sshd >/dev/null 2>&1; then
    pkg update -y
    pkg install -y openssh
fi

if ! python3 -c 'import cv2' >/dev/null 2>&1; then
    pkg update -y
    pkg install -y x11-repo
    pkg update -y
    if ! pkg install -y opencv-python; then
        pkg install -y opencv
    fi
fi

python3 -m pip install flask

if ! python3 -c 'import av' >/dev/null 2>&1; then
    echo "Installing PyAV (FFmpeg bindings) for H.264 camera streaming..."
    pkg update -y || true
    if pkg install -y ffmpeg pkg-config clang && python3 -m pip install av; then
        echo "PyAV installed."
    else
        echo "WARNING: PyAV installation failed on Termux." >&2
        echo "H.264 streaming will be unavailable; set SOURCE=mjpeg in" >&2
        echo "$HOME/.config/visiongraph/termux_service.conf or pass --source mjpeg." >&2
    fi
fi

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
    echo "Installing ffmpeg for phone-side H.264 recording..."
    pkg update -y || true
    if ! pkg install -y ffmpeg; then
        echo "WARNING: ffmpeg installation failed on Termux." >&2
        echo "Phone-side recording with record_video.py --phone needs ffmpeg." >&2
    fi
fi

if ! python3 -c 'import websockets' >/dev/null 2>&1; then
    if ! python3 -m pip install websockets; then
        echo "WARNING: websockets installation failed on Termux." >&2
    fi
fi

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(dirname "$SCRIPT_DIR")
TARGET_DIR=${VISIONGRAPH_DIR:-$HOME/VisionGraph}
mkdir -p "$TARGET_DIR"
cp "$REPO_ROOT"/*.py "$TARGET_DIR"/ 2>/dev/null || true
if [ -d "$REPO_ROOT/termux" ]; then
    cp "$REPO_ROOT"/termux/*.py "$TARGET_DIR"/ 2>/dev/null || true
fi

python3 - <<'PY'
import numpy
import cv2
import flask

print("numpy", numpy.__version__)
print("cv2", cv2.__version__)
if not hasattr(cv2, "aruco"):
    raise SystemExit("cv2.aruco is missing: install an OpenCV build with contrib modules")
print("aruco available")
print("flask", flask.__version__)
try:
    import av
    import websockets
except ImportError as error:
    print(f"H.264 dependencies missing ({error}); use SOURCE=mjpeg as a fallback")
else:
    print("av", av.__version__)
    print("websockets", websockets.__version__)
PY

install -m 0755 "$REPO_ROOT/termux/visiongraph-service.sh" "$PREFIX/bin/visiongraph-service"
mkdir -p "$HOME/.termux/boot" "$HOME/.config/visiongraph"
install -m 0755 "$REPO_ROOT/termux/boot.sh" "$HOME/.termux/boot/visiongraph"
CONFIG_FILE="$HOME/.config/visiongraph/termux_service.conf"
if [ ! -f "$CONFIG_FILE" ]; then
    printf 'WIDTH=600\nHEIGHT=400\nFPS=2\nCAMERA_ID=\nRES=\nHOST=127.0.0.1\nPORT=5000\nSOURCE=h264\nROI_DETECTION=0\nPREVIOUS_WITH_ROI=0\nGEOMETRIC_DETECTION=0\nMARKER_SIZE_RATIO=1.8\nROI_DEBUG=0\n' > "$CONFIG_FILE"
fi

echo "VisionGraph Termux files installed in $TARGET_DIR"
if ! grep -q "visiongraph-service start" "$HOME/.bashrc" 2>/dev/null; then
    printf '%s\n' \
        "if ! pgrep -x sshd >/dev/null 2>&1; then sshd; fi" \
        "if ! curl -fsS -m 1 http://127.0.0.1:5000/api/status >/dev/null 2>&1; then visiongraph-service start >/dev/null 2>&1; fi" \
        >> "$HOME/.bashrc"
fi

echo "Shell startup hook installed in ~/.bashrc."
echo "Optional boot hook at ~/.termux/boot/visiongraph needs the Termux:Boot app."
"$PREFIX/bin/visiongraph-service" start
