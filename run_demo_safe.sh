#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Запуск Realtime Lab в DEMO-SAFE режиме (рекомендуется для защиты диплома).
#
# Принцип demo-safe: «лучше промолчать, чем сказать неправильный комментарий».
# Включает безопасный пресет (template-LLM, без прогнозов/маршрутов/фоновых
# фраз, жёсткая фильтрация ненадёжных killfeed-only фрагов и слабых разменов).
#
# Включить DeepSeek вручную, не выходя из demo-safe:
#     DEMO_SAFE_LLM=deepseek ./run_demo_safe.sh
# Обычный (НЕ demo-safe) режим:
#     ./run_realtime_lab.sh
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

PYTHON_BIN="$PROJECT_DIR/venv/bin/python3"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="python3"
fi

export VIRTUAL_ENV="$PROJECT_DIR/venv"
export PATH="$PROJECT_DIR/venv/bin:$PATH"
unset PYTHONHOME

# Главный переключатель demo-safe (читается в tools/realtime_lab.py при старте).
export DEMO_SAFE=1

echo "═══════════════════════════════════════════════════════════"
echo "  CS2 AI COMMENTATOR — REALTIME LAB (DEMO-SAFE 🛡)"
echo "═══════════════════════════════════════════════════════════"
echo "  Режим: безопасный для защиты (лучше промолчать, чем ошибиться)"
echo "  URL:   http://127.0.0.1:7860"
echo "  LLM:   template (DeepSeek: DEMO_SAFE_LLM=deepseek ./run_demo_safe.sh)"
echo "═══════════════════════════════════════════════════════════"

"$PYTHON_BIN" -u tools/realtime_lab.py --host 127.0.0.1 --port 7860
