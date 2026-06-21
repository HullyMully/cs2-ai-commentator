"""
Централизованные настройки проекта.

Все параметры, которые могут меняться между средами (локальная разработка / VDS / демо),
собраны здесь. Секреты (API-ключи) читаются из переменных окружения или .env-файла.

Для новичка: pydantic-settings автоматически ищет переменные окружения с именами полей
(DEEPSEEK_API_KEY, SERVER_HOST и т.д.) и подставляет их значения. Если есть файл .env
рядом с проектом — он тоже читается.
"""

from __future__ import annotations

import os
from pathlib import Path

# Корень проекта — папка, в которой лежит config/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Загрузка .env файла ──────────────────────────────────────────────────────
# Python сам НЕ читает .env — нужна библиотека python-dotenv.
# Если она установлена — загружаем переменные из .env в os.environ.
# Если нет — переменные должны быть заданы вручную (export DEEPSEEK_API_KEY=...).
_dotenv_path = PROJECT_ROOT / ".env"
try:
    from dotenv import load_dotenv
    if _dotenv_path.is_file():
        load_dotenv(_dotenv_path)
except ImportError:
    # python-dotenv не установлен — не критично, если переменные заданы через export
    pass

# ── DeepSeek LLM (облачный) ──────────────────────────────────────────────────
# DeepSeek — китайский LLM-провайдер. Работает в России без VPN.
# API совместим с OpenAI: тот же формат /v1/chat/completions.
# TTFT (время до первого токена) ~2-3 сек — компенсируем пре-генерацией.
DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL: str = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# ── Параметры LLM ───────────────────────────────────────────────────────────
# max_tokens=80 → 1 короткое предложение, ~12-15 слов на русском.
#   Старое значение 120 → фразы 18-22 секунды TTS, перекрывали следующие
#   события (главная причина "пропускает эпичные моменты").
#   Trim_to_sentence затем дополнительно обрежет до 140 символов.
# temperature=0.55 → менее склонен к выдумкам (раньше 0.7 → "B сайт", AWP).
#   Few-shot примеры всё равно дают разнообразие за счёт ротации стиля.
LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "90"))
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.6"))

# ── FastAPI-сервер ────────────────────────────────────────────────────────────
SERVER_HOST: str = os.getenv("SERVER_HOST", "0.0.0.0")
SERVER_PORT: int = int(os.getenv("SERVER_PORT", "8000"))

# ── TTS (Text-to-Speech) ─────────────────────────────────────────────────────
# Провайдер TTS: "silero" (локальный, бесплатный), "gtts" (Google, нужен интернет)
# или "elevenlabs" (облачный, платный, высокое качество и низкая латентность ~75 мс).
TTS_PROVIDER: str = os.getenv("TTS_PROVIDER", "silero")
# Папка для временных аудиофайлов
TTS_OUTPUT_DIR: Path = PROJECT_ROOT / "data" / "tts_output"

# ── ElevenLabs TTS (облачный, опционально) ───────────────────────────────────
# Регистрация: https://elevenlabs.io/ → Profile → API Keys.
# В коде используется как третий TTS-провайдер с автоматическим fallback на Silero.
# ELEVENLABS_DEFAULT_VOICE — voice_id, который применяется, если в запросе UI
#   конкретный голос не указан. Можно получить через GET /v1/voices или
#   из URL в личном кабинете ElevenLabs.
# ELEVENLABS_MODEL — модель синтеза:
#   • eleven_flash_v2_5  — ~75 мс латентность, лучший выбор для real-time.
#   • eleven_multilingual_v2 — выше качество, выше латентность (для записи демо).
#   • eleven_v3 — максимально выразительная, но самая медленная.
ELEVENLABS_API_KEY: str = os.getenv("ELEVENLABS_API_KEY", "")
ELEVENLABS_DEFAULT_VOICE: str = os.getenv("ELEVENLABS_DEFAULT_VOICE", "")
ELEVENLABS_MODEL: str = os.getenv("ELEVENLABS_MODEL", "eleven_flash_v2_5")
# Базовый URL API. Менять обычно не нужно; вынесено для тестирования и моков.
ELEVENLABS_BASE_URL: str = os.getenv("ELEVENLABS_BASE_URL", "https://api.elevenlabs.io")
# Таймаут запроса к ElevenLabs (секунды). Если истёк — срабатывает fallback.
ELEVENLABS_TIMEOUT_SEC: float = float(os.getenv("ELEVENLABS_TIMEOUT_SEC", "12.0"))


def _parse_elevenlabs_voices(raw: str) -> list[dict]:
    """
    Разбирает ELEVENLABS_VOICES в список словарей вида {voice_id, name}.

    Принимаемые формы записи (через запятую):
      • "voice_id"
      • "voice_id:Имя для UI"

    Пробелы вокруг разделителей удаляются. Дубли voice_id отбрасываются
    (выигрывает первая запись), пустые элементы игнорируются.
    """
    items: list[dict] = []
    seen: set[str] = set()
    for chunk in (raw or "").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" in chunk:
            voice_id, _, name = chunk.partition(":")
            voice_id = voice_id.strip()
            name = name.strip() or voice_id
        else:
            voice_id = chunk
            name = chunk
        if not voice_id or voice_id in seen:
            continue
        seen.add(voice_id)
        items.append({"voice_id": voice_id, "name": name})
    return items


# «Белый список» голосов: гарантированно отображается в UI, даже если
# /v1/voices не отвечает (например, у API-ключа нет права voices_read).
ELEVENLABS_VOICES: list[dict] = _parse_elevenlabs_voices(os.getenv("ELEVENLABS_VOICES", ""))

# ── YOLO (клиентская часть) ───────────────────────────────────────────────────
YOLO_WEIGHTS: Path = PROJECT_ROOT / "models" / "best.pt"
YOLO_TRACKER: str = "bytetrack.yaml"
YOLO_MIN_CONSECUTIVE: int = 2

# ── Пайплайн ─────────────────────────────────────────────────────────────────
# Интервал между захватами экрана (секунды). 0.5 = 2 FPS — достаточно для комментариев,
# не нагружает CPU так, как полные 30/60 FPS.
CAPTURE_INTERVAL: float = float(os.getenv("CAPTURE_INTERVAL", "0.5"))
# Сколько последних кадров хранить в realtime-буфере событийного слоя.
FRAME_BUFFER_SIZE: int = int(os.getenv("FRAME_BUFFER_SIZE", "30"))
# Минимальный интервал между комментариями (секунды), чтобы не засыпать игрока болтовнёй.
COMMENT_COOLDOWN: float = float(os.getenv("COMMENT_COOLDOWN", "5.0"))
# Минимальный интервал между filler-комментариями (тактическими паузами).
# Раньше был 5 сек → 8 одинаковых "Тактическая пауза" подряд. 10 сек = просторнее.
FILLER_INTERVAL: float = float(os.getenv("FILLER_INTERVAL", "10.0"))
