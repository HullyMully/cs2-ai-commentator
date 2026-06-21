#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

PYTHON_BIN="$PROJECT_DIR/venv/bin/python3"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="python3"
fi

# Не используем `source venv/bin/activate`: этот venv был скопирован из соседнего
# проекта, поэтому activate может содержать старый абсолютный путь.
export VIRTUAL_ENV="$PROJECT_DIR/venv"
export PATH="$PROJECT_DIR/venv/bin:$PATH"
unset PYTHONHOME

echo "═══════════════════════════════════════════════════════════"
echo "  CS2 AI COMMENTATOR — REALTIME LAB"
echo "═══════════════════════════════════════════════════════════"
echo "  URL: http://127.0.0.1:7860"
echo "  Режим: видео/экран → YOLO + killfeed → события → LLM/TTS"
echo "═══════════════════════════════════════════════════════════"

"$PYTHON_BIN" -u tools/realtime_lab.py --host 127.0.0.1 --port 7860
