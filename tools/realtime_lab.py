"""
Realtime Lab: веб-панель для живого тестирования CS2 AI Commentator.

Запуск:
    python3 tools/realtime_lab.py
    open http://127.0.0.1:7860
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Literal

import cv2
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Предсказание событий удалено из проекта (низкая надёжность по экспертной оценке).
from client.dust2_map import DUST2_ZONES
from client import map_zones
from client.kill_attribution import (
    META_LEAK_RE,
    SIDE_CONFIDENCE_RELIABLE,
    fuse_kill_sides,
)
from client.realtime_detector import RealtimeDetector
from client.screen_capture import ScreenCapturer
from client.broadcast_director import BroadcastDirector, event_category
from client.incident_aggregator import (
    IncidentAggregator,
    RoundEndBannerDetector,
    make_round_outcome,
)
from client.demo_safe import (
    DEATH_IN_COMBAT_WINDOW_SEC,
    ENGAGEMENT_AFTER_COMBAT_QUIET_SEC,
    ENGAGEMENT_VOICE_COOLDOWN_SEC,
    MOVEMENT_COOLDOWN_SEC,
    MOVEMENT_MAX_TRANSITION_SEC,
    MOVEMENT_POST_COMBAT_QUIET_SEC,
    POSITION_FRESHNESS_SEC,
    TACTICAL_CONTACT_COOLDOWN_SEC,
    RoundOutcomeMonitor,
    apply_demo_safe_defaults,
    build_round_state,
    contains_banned_phrase,
    demo_safe_template,
    sanitize_comment_text,
    engagement_demo_safe_ok,
    is_demo_safe_requested,
    is_killfeed_only_unreliable,
    movement_transition_allowed,
    new_latency_record,
    player_killed_demo_safe_ok,
    qualifies_tactical_contact,
    should_skip_duplicate_death,
    trade_event_demo_safe_ok,
    zone_locative,
)
from client.tts_engine import (
    BaseTTSEngine,
    ElevenLabsError,
    FallbackTTSEngine,
    create_tts_engine,
)
from config.settings import (
    CAPTURE_INTERVAL,
    COMMENT_COOLDOWN,
    DEEPSEEK_API_KEY,
    FILLER_INTERVAL,
    FRAME_BUFFER_SIZE,
    TTS_PROVIDER,
    YOLO_MIN_CONSECUTIVE,
    YOLO_TRACKER,
    YOLO_WEIGHTS,
)
from server.llm_client import LLMClient
from server.prompt_builder import (
    SYSTEM_PROMPT,
    build_commentary_prompt,
    get_rotated_system_prompt,
    sort_events_by_importance,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("realtime-lab")

DATA_DIR = PROJECT_ROOT / "data" / "realtime_lab"
DATA_DIR.mkdir(parents=True, exist_ok=True)


class StartConfig(BaseModel):
    source_mode: Literal["video", "screen"] = "video"
    # demo-safe: единый «безопасный для защиты» режим. Главный принцип —
    # лучше промолчать, чем сказать неправильный комментарий. Включается
    # из UI (checkbox), через DEMO_SAFE=1 или этим полем в API/CLI.
    # Конкретные флаги пресета выставляет apply_demo_safe_defaults().
    demo_safe: bool = False
    video_path: str = "data/test_video.mp4"
    current_map: Literal["dust2", "mirage", "inferno"] = "dust2"
    radar_fixed: bool = False
    monitor: int = Field(default=1, ge=0, le=8)
    capture_interval: float = Field(default=0.17, ge=0.1, le=3.0)
    cooldown: float = Field(default=0.25, ge=0.1, le=20.0)
    # 2.5 с — классическое окно размена; 4.5 с
    # склеивало независимые фраги в ложные «размены» (оценки 11–12.06).
    trade_grace_sec: float = Field(default=2.5, ge=0.0, le=8.0)
    filler_interval: float = Field(default=15.0, ge=2.0, le=60.0)
    use_fillers: bool = True
    # По умолчанию событийные комментарии идут через DeepSeek — это даёт более
    # живой и эмоциональный текст. Шаблонный режим (fast_event_templates=True)
    # оставлен как резерв на случай отсутствия сети или для быстрых демо: он
    # снимает 1–2 сек задержки LLM, но звучит сухо.
    fast_event_templates: bool = False
    round_end_after_sec: float = Field(default=50.0, ge=20.0, le=120.0)
    player_side: Literal["auto", "CT", "T"] = "auto"
    player_name: str = ""
    llm_mode: Literal["deepseek", "template"] = "deepseek"
    use_tts: bool = True
    tts_provider: Literal["silero", "gtts", "elevenlabs"] = (
        TTS_PROVIDER if TTS_PROVIDER in {"silero", "gtts", "elevenlabs"} else "silero"
    )
    # Идентификатор голоса в рамках выбранного провайдера:
    #   silero     — один из VALID_SPEAKERS (aidar/baya/...)
    #   gtts       — игнорируется
    #   elevenlabs — voice_id из /v1/voices; если пусто, берётся ELEVENLABS_DEFAULT_VOICE
    tts_voice: str = ""
    # Эмоциональность голоса для ElevenLabs (для silero/gtts игнорируется).
    # stability ↓ → больше эмоций, выше — монотоннее.
    # style ↑    → больше характера голоса.
    # similarity_boost — насколько ближе к оригиналу клона.
    tts_stability: float = Field(default=0.30, ge=0.0, le=1.0)
    tts_style: float = Field(default=0.65, ge=0.0, le=1.0)
    tts_similarity_boost: float = Field(default=0.75, ge=0.0, le=1.0)
    # Модель ElevenLabs (для silero/gtts игнорируется).
    tts_model: Literal["eleven_flash_v2_5", "eleven_multilingual_v2", "eleven_v3"] = "eleven_flash_v2_5"
    # Разговорчивость: насколько агрессивно подавляются вторичные комментарии.
    #   minimal  — старое поведение (как было до этой итерации)
    #   balanced — снимает covered_by_recent_visible_kill при свободном TTS
    #   chatty   — снимает covered_by_fight_start и killfeed_only_evidence_only
    #   max      — снимает всё, гарантирует озвучку каждого player_killed
    tts_verbosity: Literal["minimal", "balanced", "chatty", "max"] = "chatty"
    comment_saw_enemy: bool = False
    yolo_conf: float = Field(default=0.20, ge=0.05, le=0.8)
    yolo_imgsz: int = Field(default=512, ge=320, le=1280)
    capture_width: int = Field(default=1280, ge=640, le=2560)
    min_consecutive: int = Field(default=YOLO_MIN_CONSECUTIVE, ge=1, le=5)
    enemy_event_interval: float = Field(default=5.0, ge=1.0, le=30.0)
    enable_killfeed: bool = True
    killfeed_ocr: bool = False
    # Итерация 8: OCR центрального баннера конца раунда («ВЫ ПОБЕДИЛИ»).
    # По умолчанию выключен (тяжёлый OCR не запускаем без нужды). Включите для
    # детекции win/loss раунда на защите.
    round_banner_ocr: bool = False
    auto_screen_crop: bool = True
    enable_minimap: bool = True
    minimap_interval: float = Field(default=0.5, ge=0.3, le=10.0)
    save_evidence: bool = True
    evidence_clip_sec: float = Field(default=5.0, ge=1.0, le=10.0)
    region_enabled: bool = False
    region_left: int = Field(default=0, ge=0)
    region_top: int = Field(default=0, ge=0)
    region_width: int = Field(default=1280, ge=160)
    region_height: int = Field(default=720, ge=120)

    @property
    def region(self) -> tuple[int, int, int, int] | None:
        if not self.region_enabled:
            return None
        return (self.region_left, self.region_top, self.region_width, self.region_height)


class LabelRequest(BaseModel):
    comment_id: int
    label: Literal["good", "early", "late", "wrong", "mute", "note"]
    note: str = ""


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _event_time(event: dict) -> float:
    try:
        return float(event.get("timestamp", 0.0))
    except (TypeError, ValueError):
        return 0.0


def _event_key(event: dict) -> str:
    details = event.get("details") or {}
    event_type = str(event.get("event_type", ""))
    if event_type in {"player_killed", "round_winning_kill", "trade_kill"}:
        return "|".join([
            event_type,
            f"{_event_time(event):.2f}",
            str(details.get("frame_id", "")),
            str(details.get("killer_side", "")),
            str(details.get("victim_side", "")),
        ])
    return "|".join([
        event_type,
        f"{_event_time(event):.2f}",
        str(details.get("track_id", "")),
        str(details.get("t_track_id", "")),
        str(details.get("ct_track_id", "")),
    ])


COMMENTABLE_EVENTS = {
    "bomb_planted",
    "clutch_situation",
    "round_winning_kill",
    "trade_kill",
    "multi_kill",
    "we_died",
    "player_killed",
    "engagement",
    "ongoing_fight",
    "duel_1v1",
    "t_push",
    "flash_blind",
    "saw_enemy",
    "molly_deployed",
    "smoke_deployed",
    # Итерация 6: incident-события (IncidentAggregator).
    "pov_confirmed_kill",
    "possible_trade",
    "contact_then_death",
    "pov_confirmed_death",
}

# Incident-типы, означающие смерть POV (для дедупа смерти).
INCIDENT_DEATH_TYPES = {"possible_trade", "contact_then_death", "pov_confirmed_death"}

VOICE_PRIORITY_EVENTS = {
    "player_killed",
    "pov_confirmed_kill",
    "possible_trade",
    "contact_then_death",
    "pov_confirmed_death",
    "round_winning_kill",
    "trade_kill",
    "multi_kill",
    "we_died",
}

HIGH_IMPACT_EVENTS = VOICE_PRIORITY_EVENTS | {
    "bomb_planted",
    "clutch_situation",
    "smoke_deployed",
    "molly_deployed",
}

FILLER_OPENING_SILENCE_SEC = 18.0
FILLER_POST_HIGH_IMPACT_SEC = 7.0
FILLER_RAW_ENEMY_CONF = 0.18
ROUND_END_LOCK_SEC = 8.0
LOW_PRIORITY_TTS_DELAY_SEC = 0.65
POST_COMBAT_QUIET_SEC = 8.5
FILLER_RECENT_KILL_QUIET_SEC = 16.0
ENGAGEMENT_CONFIRM_WAIT_SEC = 0.75
FIGHT_START_COOLDOWN_SEC = 3.2
FIGHT_START_VISIBLE_RESET_SEC = 1.0
# Подняты по оценкам 11–12.06: ложные «стволы заговорили» шли при conf
# 0.24–0.45, stable_enemy_count=0 и вытянутых рамках (aspect до 5.4 — тени,
# пальмы, элементы декора, а не силуэт игрока).
FIGHT_START_MIN_CONF = 0.34
FIGHT_START_UNSTABLE_MIN_CONF = 0.55
FIGHT_START_MIN_ASPECT = 1.35
FIGHT_START_MAX_ASPECT = 3.6
FIGHT_START_LOW_CONF_CENTER_NORM = 0.22
FIGHT_START_NEAR_CENTER_NORM = 0.46
FIGHT_START_KILL_FOLLOWUP_SUPPRESS_SEC = 1.8
KILLFEED_ONLY_AFTER_VISIBLE_QUIET_SEC = 4.0
# Семантический дедуп: один и тот же смысл («потеряли нашего») не озвучивается
# повторно внутри окна — фикс заметок «уже прокомментировали».
SEMANTIC_DEDUP_WINDOW_SEC = 8.0
RECENT_COMBAT_RISK_WINDOW_SEC = 1.6

PRIORITY_RANK = {
    "background": 0,
    "context": 1,
    "low": 1,
    "medium": 2,
    "high": 3,
    "critical": 4,
}


def _priority_rank(priority: str | None) -> int:
    return PRIORITY_RANK.get(str(priority or "").lower(), 1)

def _is_commentable_event(event: dict) -> bool:
    return str(event.get("event_type", "")) in COMMENTABLE_EVENTS


def _has_voice_priority(events: list[dict]) -> bool:
    for event in events:
        event_type = str(event.get("event_type", ""))
        if event_type in {"round_winning_kill", "trade_kill", "multi_kill", "we_died"}:
            return True
        if event_type == "player_killed":
            return True
    return False


def _has_high_impact(events: list[dict]) -> bool:
    return any(str(event.get("event_type", "")) in HIGH_IMPACT_EVENTS for event in events)


def _speech_speed(events: list[dict], kind: str) -> float:
    event_types = {str(event.get("event_type", "")) for event in events}
    if event_types & {"trade_kill", "multi_kill", "round_winning_kill"}:
        return 1.42
    if len([e for e in events if e.get("event_type") in {"player_killed", "round_winning_kill"}]) >= 2:
        return 1.38
    if any(_event_viewpoint(event).startswith("pov_visible") for event in events):
        return 1.36
    if events and all(_event_viewpoint(event) == "killfeed_only" for event in events):
        return 1.12
    if event_types & {"player_killed", "we_died"}:
        return 1.30
    if event_types & {"smoke_deployed", "molly_deployed", "saw_enemy"}:
        return 1.18
    if kind == "filler":
        return 1.10
    return 1.0


# voice_settings профили для ElevenLabs:
#   hype   — наш фраг, размен в нашу пользу, победа: максимум экспрессии
#   danger — нашего убили, мы умерли, проигрыш раунда: эмоционально, но темнее
#   alert  — engagement, контакт: взвинчивание, средний градус
#   info   — нейтральные события (smoke, molly, saw_enemy, route): спокойно
#   calm   — фоновые филлеры: ровная подача
#
# Низкая stability + высокий style = больше эмоций, акцентов, интонаций.
# Высокая stability + низкий style  = монотонная, спокойная подача.
# similarity_boost держим ~0.75 во всех режимах, чтобы голос оставался узнаваемым.
_EMOTION_VOICE_SETTINGS = {
    "hype":    {"stability": 0.15, "style": 0.95, "similarity_boost": 0.75},
    "triumph": {"stability": 0.20, "style": 0.90, "similarity_boost": 0.75},
    "danger":  {"stability": 0.25, "style": 0.85, "similarity_boost": 0.75},
    "drama":   {"stability": 0.20, "style": 0.85, "similarity_boost": 0.75},
    "alert":   {"stability": 0.30, "style": 0.75, "similarity_boost": 0.75},
    "tempo":   {"stability": 0.30, "style": 0.70, "similarity_boost": 0.75},
    "info":    {"stability": 0.50, "style": 0.40, "similarity_boost": 0.75},
    "tactical": {"stability": 0.55, "style": 0.35, "similarity_boost": 0.75},
    "neutral": {"stability": 0.50, "style": 0.45, "similarity_boost": 0.75},
    "calm":    {"stability": 0.60, "style": 0.30, "similarity_boost": 0.75},
}


def _voice_settings_for_emotion(
    emotion: str | None,
    reason: str | None,
    kind: str,
    event_types: set,
) -> dict:
    """
    Возвращает overrides для ElevenLabs voice_settings под текущую реплику.
    Если режим неизвестен — возвращает пустой dict (значит, не меняем настройки).
    """
    emo = (emotion or "").lower()
    # Прямое попадание по эмоции
    if emo in _EMOTION_VOICE_SETTINGS:
        return dict(_EMOTION_VOICE_SETTINGS[emo])
    # Резервные мэппинги по reason
    if reason == "round_result":
        return dict(_EMOTION_VOICE_SETTINGS["triumph"])
    if reason in {"trade", "visible_frag"}:
        return dict(_EMOTION_VOICE_SETTINGS["hype"])
    if reason in {"pov_death", "visible_death"}:
        return dict(_EMOTION_VOICE_SETTINGS["danger"])
    if reason == "fight_start":
        return dict(_EMOTION_VOICE_SETTINGS["alert"])
    if kind == "filler":
        return dict(_EMOTION_VOICE_SETTINGS["calm"])
    return dict(_EMOTION_VOICE_SETTINGS["neutral"])


def _json_safe(value):
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _media_url(folder: str, name: str) -> str:
    return f"/api/media/{folder}/{name}"


def _trim_comment(text: str | None, max_chars: int = 220) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    text = re.sub(r"\bTONE\s*=\s*[A-Z_]+\b", "", text).strip()
    text = re.sub(
        r"\b(HYPE_MAX|HYPE_HIGH|JOY|SAD|TRIUMPH|DRAMA|ALERT|COMBAT_HOT|TACTICAL)\b",
        "",
        text,
        flags=re.IGNORECASE,
    )
    for bad in (
        r"шок\s+и\s+восторг",
        r"\bна\s+арене\b",
        r"\bадреналин\w*\b",
        r"\bмомент\s+истины\b",
        r"\bфинал\w*\s+Major\w*",
    ):
        text = re.sub(bad, "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip(" ,;:-")
    if len(text) <= max_chars:
        return text
    for sep in (". ", "! ", "? "):
        idx = text.find(sep)
        if 0 < idx <= max_chars:
            return text[:idx + 1].strip()
    return text[:max_chars].rsplit(" ", 1)[0].strip() + "."


def _choose_variant(options: list[str], idx: int, recent: list[str] | None = None) -> str:
    """Берёт вариант без повторения последних фраз."""
    if not options:
        return ""
    recent = recent or []
    start = idx % len(options)
    for offset in range(len(options)):
        candidate = options[(start + offset) % len(options)]
        if candidate not in recent[-8:]:
            return candidate
    return options[start]


def _side_role(side: str | None) -> str:
    if side == "CT":
        return "защита"
    if side == "T":
        return "атака"
    return "команда"


def _side_role_genitive(side: str | None) -> str:
    if side == "CT":
        return "защиты"
    if side == "T":
        return "атаки"
    return "команды"


def _side_title(side: str | None) -> str:
    return side if side in {"CT", "T"} else "команда"


def _kill_line(event: dict) -> str:
    details = event.get("details") or {}
    killer = details.get("killer_side")
    victim = details.get("victim_side")
    if killer and victim:
        return f"{_side_title(killer)} забирает {_side_title(victim)}"
    if killer:
        return f"{_side_title(killer)} находит фраг"
    return "Фраг зафиксирован"


def _kill_sides_reliable(event: dict) -> bool:
    details = event.get("details") if isinstance(event.get("details"), dict) else {}
    killer = details.get("killer_side")
    victim = details.get("victim_side")
    if not killer or not victim:
        return False
    # Мультисигнальная атрибуция (client/kill_attribution.py): согласие >=2
    # независимых сигналов (цвет, дельта живых, рамка POV) даёт conf >= 0.8.
    conf = details.get("side_confidence")
    if conf is not None:
        try:
            return float(conf) >= SIDE_CONFIDENCE_RELIABLE
        except (TypeError, ValueError):
            pass
    # Цветовая эвристика killfeed в одиночку часто путает CT/T на сжатом видео.
    if details.get("source") == "killfeed" and details.get("side_method") == "visual_color":
        return False
    return True


def _semantic_comment_key(events: list[dict]) -> str | None:
    """
    Смысловой ключ комментария для дедупа: «потеря», «наш фраг», «нейтральный
    фраг», «размен»… we_died и подтверждённая смерть нашего в killfeed дают
    ОДИН ключ "loss" — это и был главный источник дублей.
    """
    kill_like = [
        event for event in events
        if event.get("event_type") in {"player_killed", "we_died", "trade_kill", "round_winning_kill"}
    ]
    if not kill_like:
        return None
    parts: list[str] = []
    for event in sort_events_by_importance(kill_like)[:2]:
        etype = str(event.get("event_type", ""))
        details = event.get("details") or {}
        if etype == "we_died":
            parts.append("loss")
        elif etype == "player_killed":
            player_side = details.get("player_side")
            if _kill_sides_reliable(event) and details.get("killer_side"):
                if details.get("killer_side") == player_side:
                    parts.append("our_frag")
                else:
                    parts.append("loss")
            else:
                parts.append("kill_neutral")
        elif etype == "trade_kill":
            parts.append(f"trade:{details.get('trade_order', '')}")
        else:
            parts.append(etype)
    return "|".join(parts) if parts else None


def _relative_kill_line(event: dict, player_side: str | None) -> str:
    """Формулировка фрага относительно стороны наблюдателя."""
    details = event.get("details") or {}
    killer = details.get("killer_side")
    victim = details.get("victim_side")
    if player_side in {"CT", "T"} and _kill_sides_reliable(event):
        if killer == player_side:
            return "фраг за нами"
        if victim == player_side:
            return "минус у нас"
    return _kill_line(event).lower()


def _killfeed_pair_line(events: list[dict]) -> str:
    kills = sorted(events, key=_event_time)
    if len(kills) < 2:
        return _kill_line(kills[0]) if kills else "Фраг зафиксирован"
    first = _kill_line(kills[0])
    second = _kill_line(kills[1])
    return f"{first}, следом {second}."


def _trade_gap_limit(config: StartConfig | None, fallback: float = 3.0) -> float:
    # Жёсткий потолок 3.0 с: при 4.5 с независимые фраги склеивались в ложные
    # «размены» (заметки 11–13.06: «размена не было»). UI может хранить старое
    # значение из сохранённого пресета — потолок защищает от этого.
    if not config:
        return fallback
    return max(0.4, min(3.0, float(config.trade_grace_sec or fallback)))


def _trade_pair_reliable(left: dict, right: dict) -> bool:
    """Не строим размен по одной только цветовой эвристике killfeed."""
    if not _opposite_side_pair(left, right):
        return False
    left_details = left.get("details") or {}
    right_details = right.get("details") or {}
    if left_details.get("side_method") == "ocr" and right_details.get("side_method") == "ocr":
        return True
    viewpoints = {_event_viewpoint(left), _event_viewpoint(right)}
    if "pov_visible_death" in viewpoints:
        return True
    # Видимый фраг + реальная POV-смерть склеиваются отдельным методом
    # _build_recent_death_trade_event. Без этого якоря killfeed-only часто
    # оказывается старой/чужой строкой и даёт ложный размен.
    return False


def _zone_for_speech(zone: str | None) -> str:
    zone = str(zone or "").strip()
    if not zone or zone == "неизвестно":
        return ""
    if zone in {"танел", "тоннель", "тоннели б", "туннель"}:
        return "тоннеля"
    if zone in {"ловер"}:
        return "ловера"
    if zone in {"шорт"}:
        return "шорта"
    if zone in {"мид", "топ мид", "кт мид"}:
        return "мида"
    if zone in {"машина"}:
        return "машины"
    if zone in {"б сайт", "плент б"}:
        return "Б-плента"
    if zone in {"а сайт", "плент а"}:
        return "А-плента"
    return zone


def _event_side(event: dict, key: str) -> str | None:
    side = (event.get("details") or {}).get(key)
    return side if side in {"CT", "T"} else None


def _opposite_side_pair(left: dict, right: dict) -> bool:
    left_side = _event_side(left, "killer_side")
    right_side = _event_side(right, "killer_side")
    return bool(left_side and right_side and left_side != right_side)


def _event_viewpoint(event: dict) -> str:
    details = event.get("details") if isinstance(event.get("details"), dict) else {}
    return str(details.get("viewpoint") or "")


def _comment_viewpoint(events: list[dict]) -> str:
    viewpoints = [_event_viewpoint(event) for event in events if _event_viewpoint(event)]
    if not viewpoints:
        return ""
    for preferred in ("pov_visible_kill", "pov_visible_death", "screen_contact", "killfeed_only"):
        if preferred in viewpoints:
            return preferred
    return viewpoints[0]


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _scene_time(scene: dict) -> float:
    return _safe_float(scene.get("timestamp"), 0.0)


def _is_player_class(class_name: str) -> bool:
    return class_name in {"t-player", "ct-player"}


def _is_enemy_class(class_name: str, player_side: str) -> bool:
    if player_side == "CT":
        return class_name == "t-player"
    if player_side == "T":
        return class_name == "ct-player"
    return False


def _zone_key(zone: str | None) -> str:
    return str(zone or "").strip().lower()


def _fallback_zone_from_position(position) -> str:
    if not isinstance(position, (list, tuple)) or len(position) < 2:
        return ""
    try:
        x = float(position[0])
        y = float(position[1])
    except (TypeError, ValueError):
        return ""
    # Зона по активной карте (полигоны {map}_zones.json или прямоугольники).
    zone = map_zones.get_zone_name_ru(x, y)
    return "" if zone == "неизвестно" else zone


def _template_comment(
    events: list[dict],
    scene: dict,
    comment_index: int = 0,
    recent_texts: list[str] | None = None,
) -> str:
    """Запасной режим без LLM: удобно для проверки детектора и TTS."""
    ordered = sort_events_by_importance(events)
    event_type = ordered[0].get("event_type", "scene_calm") if ordered else "scene_calm"
    details = (ordered[0].get("details") or {}) if ordered else {}
    player_side = scene.get("player_side", "CT")

    if event_type in {"round_winning_kill"}:
        if not details.get("round_result_confirmed"):
            return _choose_variant([
                "Важнейший фраг в концовке — развязка совсем близко!",
                "Серьёзный минус на последних секундах, концовка горячая!",
                "Ключевой фраг в эндшпиле раунда — всё решается прямо сейчас!",
            ], comment_index, recent_texts)
        viewpoint = details.get("viewpoint")
        killer = details.get("killer_side")
        if viewpoint == "pov_visible_kill" and killer == player_side:
            return _choose_variant([
                "ДА! Видит последнего и закрывает раунд! РАУНД НАШ!",
                "ЕСТЬ! Финальный фраг прямо в кадре! Забрали раунд!",
                "ПОСЛЕДНИЙ в прицеле — и его сняли! Раунд за нами, красавцы!",
                "ВОТ ЭТО ВЫСТРЕЛ! Финальный минус, раунд наш!",
            ], comment_index, recent_texts)
        if details.get("round_result_from") == "late_round_trade":
            last_side = details.get("second_killer_side") or details.get("killer_side")
            if last_side == player_side:
                return _choose_variant([
                    "В концовке размен — и ПОСЛЕДНЕЕ СЛОВО ЗА НАМИ! Раунд забрали!",
                    "Двойной фраг, но мы добили последними! РАУНД НАШ!",
                    "Развязка через размен, последний удар наш — есть раунд!",
                ], comment_index, recent_texts)
            if last_side and last_side != player_side:
                return _choose_variant([
                    "Эх… В концовке разменялись, но финальный за соперником. Раунд отдали.",
                    "Двойной фраг, и последний удар не наш. Чёрт, раунд ушёл…",
                    "Развязка через размен — финал за врагом. Этот раунд проигран.",
                ], comment_index, recent_texts)
            return _choose_variant([
                "В концовке размен — раунд закрыт на последних секундах!",
                "Два фрага в концовке решают всё. Развязка!",
                "Финальный обмен фрагами — и раунд завершён.",
            ], comment_index, recent_texts)
        killfeed_kills = [
            event for event in ordered
            if event.get("event_type") in {"player_killed", "round_winning_kill"}
            and (event.get("details") or {}).get("source") == "killfeed"
        ]
        killers = {
            (event.get("details") or {}).get("killer_side")
            for event in killfeed_kills
            if (event.get("details") or {}).get("killer_side")
        }
        if len(killfeed_kills) >= 2 and len(killers) >= 2:
            # Берём последний фраг как решающий
            last_kill = max(killfeed_kills, key=_event_time)
            last_killer = (last_kill.get("details") or {}).get("killer_side")
            if last_killer == player_side:
                return _choose_variant([
                    "В концовке огонь — и ПОСЛЕДНЕЕ СЛОВО ЗА НАМИ! Раунд!",
                    "Быстрая серия фрагов, финальный наш! РАУНД ВЗЯЛИ!",
                    "Развязка на последних секундах — и мы добили последними! ДА!",
                ], comment_index, recent_texts)
            if last_killer and last_killer != player_side:
                return _choose_variant([
                    "Нет… В концовке быстрая серия — последний за соперником. Раунд ушёл.",
                    "Развязка не в нашу пользу, финальный фраг у врага. Тяжело.",
                    "Сразу два фрага в концовке — и нас добили последними. Чёрт…",
                ], comment_index, recent_texts)
            return _choose_variant([
                "В концовке проходят быстрые фраги, раунд закрыт.",
                "Последние секунды решают раунд.",
                "Финальная серия фрагов закрывает раунд.",
            ], comment_index, recent_texts)
        if not _kill_sides_reliable(ordered[0]):
            if killer == player_side:
                return _choose_variant([
                    "Похоже, последний фраг наш — РАУНД ЗА НАМИ!",
                    "Финал, кажется, наш! Закрыли раунд!",
                    "Раунд забрали! Последний минус — у соперника!",
                ], comment_index, recent_texts)
            if killer and killer != player_side:
                return _choose_variant([
                    "Похоже, последний фраг за соперником… Раунд отдали.",
                    "Финал не в нашу пользу. Чёрт, этот раунд ушёл.",
                    "Финальный минус, кажется, у наших. Раунд проигран.",
                ], comment_index, recent_texts)
            return _choose_variant([
                "Финальный фраг закрывает раунд. Развязка!",
                "Раунд завершён последним выстрелом.",
                "Финальный минус — и раунд позади.",
            ], comment_index, recent_texts)
        if killer and killer != player_side:
            return _choose_variant([
                "НЕТ! Раунд проигран, соперник добил последним.",
                "Эх, всё, раунд отдали. Нас добрали в концовке…",
                "Финальный минус по нашим — этот раунд уходит врагу. Тяжко.",
            ], comment_index, recent_texts)
        return _choose_variant([
            "РАУНД ЗА НАМИ! Последний фраг закрывает карту!",
            "ЕСТЬ! Финальный минус — раунд забрали!",
            "ЗАКРЫЛИ РАУНД! Отличный последний выстрел!",
        ], comment_index, recent_texts)
    if event_type in {"trade_kill"}:
        trade_order = details.get("trade_order")
        if details.get("pov_visible"):
            if trade_order == "frag_then_death":
                return _choose_variant([
                    "ЗАБРАЛИ на экране! Но соперник тут же вернул… Размен 1в1.",
                    "Первый фраг НАШ! Но не успел спрятаться — размен один в один.",
                    "Контакт выиграли! Но… в ответку нас сразу сняли. Жёсткий размен.",
                ], comment_index, recent_texts)
            if trade_order == "death_then_answer":
                return _choose_variant([
                    "Сняли нашего, но мы СРАЗУ ОТВЕТИЛИ! Размен!",
                    "Потеряли игрока — но ответка ушла моментально! Один в один.",
                    "Соперник открыл, но наши тут же вернули фраг! Размен 1в1.",
                ], comment_index, recent_texts)
        first_side = details.get("first_killer_side")
        second_side = details.get("second_killer_side")
        if first_side == player_side and second_side and second_side != player_side:
            return _choose_variant([
                "Наш открыл, но соперник тут же отдал ответ! Размен 1в1.",
                "Первый фраг наш! …но в размен соперник всё-таки забрал нашего.",
                "Сначала минус им, потом и нам. Размен один в один.",
            ], comment_index, recent_texts)
        if second_side == player_side and first_side and first_side != player_side:
            return _choose_variant([
                "Сняли нашего, но мы ОТВЕТИЛИ! Размен 1в1.",
                "Соперник открыл, наши ответили моментально — размен!",
                "Минус у нас, но и врагу не сошло с рук. Размен один в один.",
            ], comment_index, recent_texts)
        if first_side and second_side:
            return _choose_variant([
                f"Быстрый размен: сначала {_side_title(first_side)}, ответ от {_side_title(second_side)}.",
                f"Два быстрых фрага: {_side_title(first_side)} открывает, {_side_title(second_side)} отвечает.",
                f"Обмен один в один: первый фраг за {_side_title(first_side)}, следом за {_side_title(second_side)}.",
            ], comment_index, recent_texts)
        return _choose_variant([
            "Размен где-то рядом! Фраг туда, фраг обратно.",
            "Быстрый обмен фрагами, один в один!",
            "Контакт разменяли один в один — где-то вне камеры.",
        ], comment_index, recent_texts)
    if event_type == "player_killed":
        killer = details.get("killer_side")
        victim = details.get("victim_side")
        viewpoint = details.get("viewpoint")
        if viewpoint == "pov_visible_kill" and killer == player_side:
            return _choose_variant([
                "ДА! Соперник в прицеле — и ЗАБРАЛИ! Какой фраг!",
                "ВОТ ТАК! Контакт на экране — и минус у врага! Красава!",
                "ЕСТЬ! Прямо в кадре, прямо в голову — фраг наш!",
                "ВЫСТРЕЛ! Соперник падает! Отличная встреча!",
                "ДАВАЙ! Снял прямо на экране! ЕЩЁ ОДИН минус у них!",
            ], comment_index, recent_texts)
        if viewpoint == "pov_visible_death":
            return _choose_variant([
                "НЕЕЕТ! Соперник оказался быстрее… минус у нас.",
                "Эх! Видимый бой проигран, потеряли игрока. Чёрт.",
                "Соперник выходит в кадр и забирает нашего. Больно.",
                "Не успел… Сняли нашего прямо на экране.",
            ], comment_index, recent_texts)
        if viewpoint == "screen_contact":
            side_reliable = _kill_sides_reliable(ordered[0])
            if not side_reliable:
                return _choose_variant([
                    "Дуэль в кадре решилась — фраг прошёл!",
                    "Контакт на экране, и кто-то уже лёг!",
                    "Бой в кадре закончился мгновенно — минус один на сервере!",
                ], comment_index, recent_texts)
            if killer == player_side:
                return _choose_variant([
                    "Контакт в кадре — и фраг ЗА НАМИ! Красава!",
                    "Бой на экране, минус у соперника! ДА!",
                    "Есть контакт — наши забрали фраг! Отлично!",
                ], comment_index, recent_texts)
            if victim == player_side:
                return _choose_variant([
                    "Эх! Контакт в кадре, минус у нас… Соперник был первым.",
                    "Жёсткий бой на экране, потеряли игрока. Больно.",
                    "Бой на экране, соперник забирает нашего. Чёрт.",
                ], comment_index, recent_texts)
            return _choose_variant([
                "Контакт в кадре — кто-то кого-то снял! Бой решился!",
                "На экране перестрелка, фраг уже прошёл!",
                "Есть контакт на экране, дуэль решилась моментально!",
                "Бой попал в кадр — фраг подтверждён!",
            ], comment_index, recent_texts)
        if viewpoint == "killfeed_only":
            if not _kill_sides_reliable(ordered[0]):
                return _choose_variant([
                    "Где-то на карте проходит фраг — темп не спадает!",
                    "Параллельно идёт замес — ещё один минус на сервере!",
                    "Фраг на другом конце карты — бой кипит повсюду!",
                ], comment_index, recent_texts)
            if killer == player_side:
                return _choose_variant([
                    "Где-то рядом наш СНЯЛ кого-то! Команда работает!",
                    "ЕСТЬ! Параллельно проходит наш фраг — отлично!",
                    "Команда работает! Очередной минус у соперника, пусть и не в кадре.",
                ], comment_index, recent_texts)
            if victim == player_side:
                return _choose_variant([
                    "Эх, нашего где-то добили вне камеры. Минус один…",
                    "Параллельно теряем игрока. Чёрт, не везёт.",
                    "Вне POV сняли кого-то из наших. Больно.",
                ], comment_index, recent_texts)
            relative = _relative_kill_line(ordered[0], player_side)
            return _choose_variant([
                f"В стороне от камеры — {relative}!",
                f"Параллельный фраг: {relative}!",
                f"Вне POV прошёл {relative}!",
            ], comment_index, recent_texts)
        killfeed_kills = [
            event for event in ordered
            if event.get("event_type") == "player_killed"
            and (event.get("details") or {}).get("source") == "killfeed"
        ]
        killers = {
            (event.get("details") or {}).get("killer_side")
            for event in killfeed_kills
            if (event.get("details") or {}).get("killer_side")
        }
        if len(killfeed_kills) >= 2 and len(killers) >= 2:
            if not all(_kill_sides_reliable(event) for event in killfeed_kills):
                return _choose_variant([
                    "Сразу несколько минусов проходят вне камеры — жарко!",
                    "Два быстрых фрага вне нашего POV! Где-то рядом замес!",
                    "Параллельно серия из двух фрагов! Развязка!",
                ], comment_index, recent_texts)
            return _choose_variant([
                _killfeed_pair_line(killfeed_kills),
                f"Быстрая серия: {_killfeed_pair_line(killfeed_kills)}",
                f"Два фрага подряд: {_killfeed_pair_line(killfeed_kills)}",
            ], comment_index, recent_texts)
        if not _kill_sides_reliable(ordered[0]):
            return _choose_variant([
                "Ещё один фраг где-то рядом — рубка идёт нешуточная!",
                "Параллельно проходит новый минус!",
                "Фраг случился вне нашего POV — но он есть!",
            ], comment_index, recent_texts)
        if killer == player_side:
            return _choose_variant([
                "ЕСТЬ! Наши находят фраг! Минус у соперника!",
                f"Команда работает — {_side_title(victim)} теряет игрока. Отлично!",
                "ДА! Очередной минус у врага!",
            ], comment_index, recent_texts)
        if killer and killer != player_side:
            return _choose_variant([
                f"Эх, {_side_title(killer)} забирает {_side_title(victim)}. Минус…",
                f"Фраг ушёл сопернику, минус у наших.",
                f"Чёрт, {_side_title(victim)} теряет игрока.",
            ], comment_index, recent_texts)
        return _choose_variant([
            f"{_side_title(killer)} забирает {_side_title(victim)} — фраг!",
            f"Минус у {_side_role_genitive(victim)}!",
            f"{_kill_line(ordered[0])}!",
        ], comment_index, recent_texts)
    if event_type == "we_died":
        return _choose_variant([
            "ЭХ! Сняли нашего, минус один. Чёрт…",
            "Наш POV упал! Теперь смотрим за тиммейтами.",
            "Нееет, наблюдаемый игрок погиб. Команда без одного ствола.",
            "Не повезло — нашего сняли. Минус.",
        ], comment_index, recent_texts)
    if event_type in {"engagement", "ongoing_fight"}:
        if details.get("source") == "pov_contact_start":
            return _choose_variant([
                "КОНТАКТ! Противник в кадре!",
                "ВНИМАНИЕ! Враг на экране — дуэль!",
                "Соперник в прицеле — палец на курке!",
                "О-о, контакт уже в кадре! Решающий момент!",
                "ЕСТЬ КОНТАКТ! Сейчас будет жарко!",
            ], comment_index, recent_texts)
        return _choose_variant([
            "Идут лоб в лоб — сейчас будет контакт!",
            "Дистанция короткая, вот-вот начнётся перестрелка!",
            "Соперники рядом, напряжение растёт!",
        ], comment_index, recent_texts)
    if event_type == "t_push":
        return _choose_variant([
            "Тэрры ускоряются, готовится выход.",
            "Атака набирает темп, сейчас могут продавить.",
            "Похоже на ускорение, защите нужно держаться.",
        ], comment_index, recent_texts)
    if event_type == "smoke_deployed":
        return _choose_variant([
            "Смок перекрыл обзор.",
            "Дым отрезает линию.",
            "Смоук пошёл, готовят выход.",
            "Обзор закрыт дымом.",
        ], comment_index, recent_texts)
    if event_type == "molly_deployed":
        return _choose_variant([
            "Молли отрезает проход.",
            "Огонь закрывает позицию.",
            "Молотов выдавливает из зоны.",
        ], comment_index, recent_texts)
    if event_type == "saw_enemy":
        enemy_count = int(details.get("enemy_count", 1) or 1)
        if enemy_count > 1:
            return _choose_variant([
                "В кадре несколько врагов, нужно быстро решать.",
                "Видит сразу нескольких, момент опасный.",
                "Контакт массовый, сейчас может начаться замес.",
            ], comment_index, recent_texts)
        return _choose_variant([
            "Видит врага, сейчас может нажать.",
            "Есть контакт, противник в поле зрения.",
            "Враг мелькнул в кадре, можно ловить тайминг.",
            "Цель появилась, тут важна первая пуля.",
        ], comment_index, recent_texts)
    if event_type == "scene_calm":
        minimap = scene.get("minimap") if isinstance(scene.get("minimap"), dict) else {}
        zone = str(minimap.get("player_zone") or "").strip()
        if zone and zone != "неизвестно":
            return _choose_variant([
                f"Держим {zone}, спокойно ждём ошибку соперника.",
                f"Пока тихо: наш игрок на {zone}, угол под контролем.",
                f"Без суеты, {zone} удержан, ждём первый пик.",
                f"Наш на {zone}, команда не спешит и собирает информацию.",
            ], comment_index, recent_texts)
        friendly_zones = str(minimap.get("friendly_zones") or "").strip()
        if friendly_zones:
            return _choose_variant([
                "Команда расставилась, ждём первый настоящий контакт.",
                "Наши держат карту, без лишнего риска.",
                "Пауза рабочая: заняли позиции и ждём ошибку.",
            ], comment_index, recent_texts)
    return _choose_variant([
        "Пока без нового подтверждённого события.",
        "Осторожный отрезок, ждут ошибку.",
        "Темп спокойный, команды не раскрываются.",
        "Пока без нового фрага.",
        "Короткая пауза перед следующим контактом.",
    ], comment_index, recent_texts)


class RealtimeLab:
    def __init__(self):
        self._lock = threading.RLock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._detector: RealtimeDetector | None = None
        self._llm: LLMClient | None = None
        self._comment_executor: ThreadPoolExecutor | None = None
        self._comment_seq = 0
        self._comment_epoch = 0
        # Время постановки комментария в очередь (монотон.), по seq — для
        # измерения queue_wait_ms и end-to-end задержки (задача latency).
        self._submit_monotonic: dict[int, float] = {}
        self._tts = None
        self._tts_thread: threading.Thread | None = None
        self._low_priority_tts_token = 0
        self._tts_ready = False
        self._tts_warming = False
        self._config: StartConfig | None = None
        self._demo_safe = False
        # Итерация 2: заглушённые demo-safe события живут отдельно от comments
        # (их не оценивают как реальные реплики).
        self._skipped_events: list[dict] = []
        # Дедуп смерти и кулдаун engagement (итерация 2).
        self._last_death_voiced_monotonic = 0.0
        self._last_engagement_voiced_monotonic = 0.0
        # Итерация 3: safe-tension и round outcome.
        self._last_contact_monotonic = 0.0        # контакт/фраг (для death-in-combat)
        self._last_safe_tension_monotonic = 0.0
        self._round_monitor = RoundOutcomeMonitor()
        self._round_outcomes: list[dict] = []
        # Итерация 5: автономный broadcast-слой (плотность речи из живых фактов).
        self._broadcast = BroadcastDirector()
        self._round_started_announced = False
        # Итерация 6: IncidentAggregator (осмысленные эпизоды вместо killfeed-темпа).
        self._incident = IncidentAggregator()
        # Итерация 4 (demo-defense): side lock, позиция, tactical_contact, movement.
        self._side_lock = False
        self._free_llm_warning = False
        self._last_round_outcome_monotonic = 0.0   # debounce round banner
        self._locked_player_side: str | None = None
        self._last_good_position: dict | None = None   # {zone, prev_zone, changed_at, last_seen_at, ...}
        self._last_tactical_contact_monotonic = 0.0
        self._last_movement_monotonic = 0.0
        self._round_state: dict = {
            "score_available": False, "alive_available": False,
            "outcome_available": False, "reason": "session_not_started",
        }
        self._recent_semantic_keys: dict[str, float] = {}
        self._auto_player_side = True
        self._resolved_player_side: Literal["CT", "T"] = "CT"
        self._session_started_monotonic = 0.0
        self._session_file: Path | None = None
        self._last_comment_monotonic = 0.0
        self._last_comment_submit_monotonic = 0.0
        self._last_filler_monotonic = 0.0
        self._last_enemy_event_monotonic = 0.0
        self._last_high_impact_monotonic = 0.0
        self._last_combat_event_monotonic = 0.0
        self._killfeed_kills_seen = 0
        self._round_result_emitted = False
        self._round_end_lock_until = 0.0
        self._round_result_source_ts = 0.0
        self._last_filler_block_reason = ""
        self._recent_kill_events: list[dict] = []
        self._recent_we_died_events: list[dict] = []
        self._recent_disappeared_events: list[dict] = []
        self._last_enemy_visible_monotonic = 0.0
        self._last_fight_start_monotonic = 0.0
        self._last_fight_start_source_ts = 0.0
        self._tts_active_priority_rank = -1
        self._tts_active_started_monotonic = 0.0
        self._tts_active_text = ""
        self._pending_events: list[dict] = []
        self._pending_keys: set[str] = set()
        self._pending_added_monotonic: dict[str, float] = {}
        self._events: list[dict] = []
        self._comments: list[dict] = []
        self._errors: list[str] = []
        self._status = "idle"

    def start(self, config: StartConfig) -> dict:
        with self._lock:
            if self._running:
                raise HTTPException(status_code=409, detail="Realtime Lab уже запущен")
            # ── Demo-safe пресет ─────────────────────────────────────────────
            # Если включён (UI/ENV/поле API) — принудительно выставляем
            # безопасные флаги ДО создания детектора/LLM/TTS, чтобы весь
            # дальнейший пайплайн стартовал уже в стабильном режиме.
            self._demo_safe = is_demo_safe_requested(config)
            if self._demo_safe:
                apply_demo_safe_defaults(config)
                logger.info("DEMO-SAFE режим включён: %s", config.model_dump())
            # ── Итерация 8: предупреждение о свободном LLM-режиме ────────────
            # Для защиты используется demo-safe; если пользователь запускает
            # свободный DeepSeek — это даёт мусорные фразы и неверные зоны.
            self._free_llm_warning = bool(not self._demo_safe and config.llm_mode == "deepseek")
            if self._free_llm_warning:
                logger.warning(
                    "WARNING: сейчас включён свободный LLM-режим (deepseek, demo_safe=false). "
                )
            if config.llm_mode == "deepseek" and not DEEPSEEK_API_KEY:
                raise HTTPException(
                    status_code=400,
                    detail="DEEPSEEK_API_KEY не найден. Выбери template-режим или заполни .env.",
                )

            self._config = config
            self._auto_player_side = config.player_side == "auto"
            self._resolved_player_side = config.player_side if config.player_side in {"CT", "T"} else "CT"
            # ── Итерация 8: SIDE LOCK обязателен при явно выбранной стороне ──
            # Фиксируем сторону, если включён demo-safe ИЛИ пользователь выбрал
            # CT/T вручную (в прошлой сессии player_side=CT, но события «плавали»
            # в T — это ломало «наш/нас»). При auto фиксируем резолв (CT).
            explicit_side = config.player_side in {"CT", "T"}
            self._side_lock = bool(self._demo_safe or explicit_side)
            if self._side_lock:
                self._locked_player_side = self._resolved_player_side
                self._auto_player_side = False  # запрещаем смену стороны на лету
                logger.info("SIDE LOCK: сторона зафиксирована = %s", self._locked_player_side)
            else:
                self._locked_player_side = None
            # Ник и сторона POV — в env: их читает OCR-override киллфида.
            # Без этого ник-атрибуция не работает,
            # даже когда killfeed_ocr включён.
            import os as _os
            _os.environ["PLAYER_NAME"] = (config.player_name or "").strip()
            _os.environ["PLAYER_SIDE"] = self._resolved_player_side
            if self._auto_player_side:
                # Внутренняя логика ниже ожидает CT/T; auto остаётся режимом
                # старта, а фактическая сторона обновляется по HUD-иконке.
                config.player_side = self._resolved_player_side
            # Активируем выбранную карту: миникарта и зоны будут считаться по её
            # разметке (data/maps/{map}_zones.json). Прокидывается и в CURRENT_MAP.
            map_zones.set_active_map(config.current_map)
            self._events = []
            self._comments = []
            self._skipped_events = []
            self._last_death_voiced_monotonic = 0.0
            self._last_engagement_voiced_monotonic = 0.0
            self._last_contact_monotonic = 0.0
            self._last_safe_tension_monotonic = 0.0
            self._round_monitor = RoundOutcomeMonitor()
            self._round_outcomes = []
            self._broadcast = BroadcastDirector()
            self._round_started_announced = False
            self._incident = IncidentAggregator()
            self._last_good_position = None
            self._last_tactical_contact_monotonic = 0.0
            self._last_movement_monotonic = 0.0
            self._round_state = {
                "score_available": False, "alive_available": False,
                "outcome_available": False, "reason": "score_and_alive_unavailable",
            }
            self._errors = []
            self._session_started_monotonic = time.monotonic()
            self._last_comment_monotonic = 0.0
            self._last_comment_submit_monotonic = 0.0
            self._last_filler_monotonic = self._session_started_monotonic
            self._last_enemy_event_monotonic = 0.0
            self._last_high_impact_monotonic = 0.0
            self._last_combat_event_monotonic = 0.0
            self._low_priority_tts_token = 0
            self._killfeed_kills_seen = 0
            self._round_result_emitted = False
            self._round_end_lock_until = 0.0
            self._round_result_source_ts = 0.0
            self._last_filler_block_reason = ""
            self._recent_kill_events = []
            self._recent_we_died_events = []
            self._recent_disappeared_events = []
            self._last_enemy_visible_monotonic = 0.0
            self._last_fight_start_monotonic = 0.0
            self._last_fight_start_source_ts = 0.0
            self._tts_active_priority_rank = -1
            self._tts_active_started_monotonic = 0.0
            self._tts_active_text = ""
            self._comment_seq = 0
            self._comment_epoch = 0
            self._session_file = DATA_DIR / f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            self._pending_events = []
            self._pending_keys = set()
            self._pending_added_monotonic = {}
            self._recent_semantic_keys = {}
            self._status = "starting"

            self._detector = RealtimeDetector(
                weights=YOLO_WEIGHTS,
                tracker=YOLO_TRACKER,
                capture_interval=config.capture_interval,
                buffer_size=FRAME_BUFFER_SIZE,
                monitor_index=config.monitor,
                region=config.region if config.source_mode == "screen" else None,
                yolo_conf=config.yolo_conf,
                yolo_imgsz=config.yolo_imgsz,
                capture_width=config.capture_width,
                min_consecutive=config.min_consecutive,
                video_path=config.video_path if config.source_mode == "video" else None,
                player_side=None if self._auto_player_side else config.player_side,
                enable_killfeed=config.enable_killfeed,
                killfeed_ocr=config.killfeed_ocr,
                auto_screen_crop=config.auto_screen_crop,
                enable_minimap=config.enable_minimap,
                minimap_interval=config.minimap_interval,
                radar_fixed=config.radar_fixed,
                auto_player_side=self._auto_player_side,
            )
            self._llm = LLMClient(cache_size=0) if config.llm_mode == "deepseek" else None
            self._comment_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="comment")
            self._tts = self._build_tts_engine(config) if config.use_tts else None
            self._tts_thread = None
            self._tts_ready = not bool(self._tts)
            self._tts_warming = False
            if self._tts:
                self._warm_tts_async(self._tts)

            self._running = True
            self._detector.start()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            logger.info("Realtime Lab started: %s", config.model_dump())
            return {"ok": True, "session_file": str(self._session_file)}

    def stop(self) -> dict:
        with self._lock:
            self._running = False
            self._status = "stopping"
            detector = self._detector
            llm = self._llm
            executor = self._comment_executor
        if detector:
            detector.stop()
        if self._thread:
            self._thread.join(timeout=5.0)
        if executor:
            executor.shutdown(wait=False, cancel_futures=True)
        if llm:
            llm.close()
        with self._lock:
            self._detector = None
            self._llm = None
            self._comment_executor = None
            self._tts = None
            self._tts_thread = None
            self._thread = None
            self._status = "idle"
            self._save_session()
        return {"ok": True}

    def label(self, req: LabelRequest) -> dict:
        with self._lock:
            for comment in self._comments:
                if comment["id"] == req.comment_id:
                    comment["label"] = req.label
                    comment["note"] = req.note
                    self._save_session()
                    return {"ok": True}
        raise HTTPException(status_code=404, detail="Комментарий не найден")

    def feedback_dataset(self) -> dict:
        """Возвращает размеченные комментарии как датасет обратной связи."""
        with self._lock:
            rows = []
            for comment in self._comments:
                label = comment.get("label")
                note = str(comment.get("note") or "").strip()
                if not label and not note:
                    continue
                rows.append({
                    "session_file": str(self._session_file) if self._session_file else None,
                    "comment_id": comment.get("id"),
                    "label": label,
                    "note": note,
                    "text": comment.get("text"),
                    "kind": comment.get("kind"),
                    "events": comment.get("events") or [],
                    "viewpoint": comment.get("viewpoint") or "",
                    "director": comment.get("director") or {},
                    "position": comment.get("position") or "",
                    "at": comment.get("at"),
                    "source_at": comment.get("source_at"),
                    "tts": comment.get("tts"),
                    "tts_skipped": comment.get("tts_skipped"),
                    "media": comment.get("media") or {},
                    "config": self._config.model_dump() if self._config else None,
                })
            return {"count": len(rows), "items": rows}

    def state(self) -> dict:
        with self._lock:
            detector_stats = self._detector.get_stats() if self._detector else {}
            elapsed = time.monotonic() - self._session_started_monotonic if self._running else 0.0
            llm_times = [c["llm_ms"] for c in self._comments if c.get("llm_ms") is not None]
            return {
                "running": self._running,
                "status": self._status,
                "elapsed_sec": round(elapsed, 1),
                "session_file": str(self._session_file) if self._session_file else None,
                "config": self._config.model_dump() if self._config else None,
                "stats": {
                    **detector_stats,
                    "comments": len(self._comments),
                    "events_logged": len(self._events),
                    "llm_avg_ms": round(sum(llm_times) / len(llm_times), 1) if llm_times else 0.0,
                    "filler_block": self._last_filler_block_reason,
                },
                "events": self._events[-80:],
                "comments": list(reversed(self._comments[-80:])),
                "skipped_events": list(reversed(self._skipped_events[-60:])),
                "round_outcomes": list(reversed(self._round_outcomes[-20:])),
                "side_lock": self._side_lock,
                "locked_player_side": self._locked_player_side,
                "round_state": self._round_state,
                "errors": self._errors[-20:],
            }

    def debug_jpeg(self) -> bytes | None:
        with self._lock:
            detector = self._detector
        if not detector:
            return None
        return detector.get_debug_jpeg()

    def _build_tts_engine(self, config: "StartConfig") -> BaseTTSEngine:
        """
        Создаёт TTS-движок согласно выбору пользователя.

        Логика:
        • silero     — основной локальный движок, fallback на gTTS.
        • gtts       — отдельный облачный движок без цепочки.
        • elevenlabs — основной облачный движок, fallback на Silero, а у Silero
          есть свой fallback на gTTS. Так демонстрация не остаётся без голоса.
        """
        provider = config.tts_provider
        voice = (config.tts_voice or "").strip()
        eleven_kwargs = {
            "voice_id": voice or None,
            "model_id": config.tts_model,
            "voice_settings": {
                "stability": config.tts_stability,
                "style": config.tts_style,
                "similarity_boost": config.tts_similarity_boost,
                "use_speaker_boost": True,
            },
        }

        def _silero_with_gtts_fallback() -> BaseTTSEngine:
            primary = create_tts_engine(
                "silero",
                sample_rate=48000,
                voice_id=voice or None,
            )
            secondary = create_tts_engine("gtts")
            return FallbackTTSEngine(primary, secondary)

        if provider == "silero":
            return _silero_with_gtts_fallback()
        if provider == "gtts":
            return create_tts_engine("gtts")
        if provider == "elevenlabs":
            try:
                primary = create_tts_engine("elevenlabs", **eleven_kwargs)
                return FallbackTTSEngine(primary, _silero_with_gtts_fallback())
            except ElevenLabsError as exc:
                logger.warning(
                    "ElevenLabs недоступен (%s), стартую с Silero + gTTS fallback.",
                    exc,
                )
                return _silero_with_gtts_fallback()
        # Любой неизвестный провайдер — безопасный fallback на Silero, затем gTTS.
        logger.warning("Неизвестный TTS-провайдер %r, использую silero", provider)
        return _silero_with_gtts_fallback()

    def _warm_tts_async(self, engine) -> None:
        # Для FallbackTTSEngine прогрев нужно делать у обоих движков.
        if isinstance(engine, FallbackTTSEngine):
            self._warm_tts_async(engine.primary)
            self._warm_tts_async(engine.secondary)
            self._tts_ready = True
            return
        warm = getattr(engine, "_ensure_model", None)
        if not callable(warm):
            self._tts_ready = True
            return
        self._tts_warming = True

        def _run() -> None:
            try:
                warm()
                self._tts_ready = True
            except Exception as exc:
                logger.warning("Не удалось прогреть TTS: %s", exc)
            finally:
                self._tts_warming = False

        threading.Thread(target=_run, daemon=True).start()

    def _session_sec(self) -> float:
        return round(time.monotonic() - self._session_started_monotonic, 2)

    def _session_ms(self, mono: float | None = None) -> float:
        """Время от старта сессии в миллисекундах (единый монотон. клок для
        измерения end-to-end задержки). Если mono не задан — берём текущее."""
        if mono is None:
            mono = time.monotonic()
        return round((mono - self._session_started_monotonic) * 1000.0, 1)

    def _append_event(self, event: dict, source: str) -> None:
        event_type = str(event.get("event_type", ""))
        item = {
            "at": self._session_sec(),
            "source_at": round(_event_time(event), 2),
            "source": source,
            "event_type": event_type,
            "confidence": event.get("confidence"),
            "details": event.get("details") or {},
        }
        if event_type in {
            "player_killed",
            "trade_kill",
            "multi_kill",
            "round_winning_kill",
            "we_died",
            "engagement",
            "ongoing_fight",
        }:
            self._last_combat_event_monotonic = time.monotonic()
        # Контакт (для death-in-combat и safe_tension): фраги/столкновения/враг
        # в кадре, но НЕ наша смерть (иначе «в замесе» сработает всегда).
        if event_type in {"player_killed", "engagement", "ongoing_fight", "saw_enemy"}:
            self._last_contact_monotonic = time.monotonic()
        with self._lock:
            self._events.append(item)
            self._events = self._events[-500:]

    def _loop(self) -> None:
        assert self._detector is not None
        config = self._config
        assert config is not None

        with self._lock:
            self._status = "running"

        while True:
            with self._lock:
                if not self._running:
                    break

            try:
                time.sleep(0.05)
                scene = self._detector.get_current_scene()
                game_state = scene.get("game_state") if isinstance(scene.get("game_state"), dict) else {}
                # Берём СТАБИЛИЗИРОВАННУЮ сторону детектора (гистерезис в
                # RealtimeDetector), а не сырой кадровый детект: раньше сторона
                # скакала CT↔T и инвертировала «наш/враг» в комментариях.
                stable_side = str(game_state.get("player_side") or "")
                if (
                    self._auto_player_side
                    and stable_side in {"CT", "T"}
                    and stable_side != self._resolved_player_side
                ):
                    logger.info(
                        "Сторона POV обновлена детектором: %s → %s",
                        self._resolved_player_side, stable_side,
                    )
                    self._resolved_player_side = stable_side
                    config.player_side = stable_side
                    import os as _os
                    _os.environ["PLAYER_SIDE"] = stable_side
                # SIDE LOCK: в demo-defense сторона зафиксирована.
                effective_side = self._locked_player_side if self._side_lock and self._locked_player_side else self._resolved_player_side
                scene["player_side"] = effective_side
                if isinstance(scene.get("game_state"), dict):
                    scene["game_state"]["player_side"] = effective_side
                # Итерация 4: запоминаем последнюю «хорошую» зону и обновляем round_state.
                self._update_last_good_position(scene, time.monotonic())
                self._update_round_state(scene)

                events = []
                for raw_event in self._detector.get_new_events():
                    event = self._normalize_detector_event(raw_event)
                    if event:
                        events.append(event)
                events = self._attach_viewpoint_context(events, scene)
                events = self._apply_trade_context(events)
                events = self._apply_incident_context(events, scene)
                fight_start_events = self._collect_fight_start_events(scene, events)
                scene_events = self._collect_scene_events(scene)

                for event in events:
                    self._append_event(event, "detector")
                for event in fight_start_events:
                    self._append_event(event, "scene")
                for event in scene_events:
                    self._append_event(event, "scene")

                # Итерация 5: память автономного broadcast-слоя (живые факты).
                if self._demo_safe:
                    _bnow = time.monotonic()
                    self._broadcast.locked_player_side = self._locked_player_side or self._resolved_player_side
                    self._broadcast.round_state = self._round_state
                    self._broadcast.observe_zone(self._scene_zone(scene), _bnow)
                    for event in events + fight_start_events + scene_events:
                        self._broadcast.observe_event(event, _bnow)

                comment_sources = list(events)
                comment_sources.extend(fight_start_events)
                if config.comment_saw_enemy:
                    comment_sources.extend(scene_events)

                commentable = [e for e in comment_sources if _is_commentable_event(e)]
                commentable = self._filter_commentable(commentable)
                for event in commentable:
                    self._add_pending(event)

                self._refresh_pending_trade_context()

                # Итерация 4: кандидаты на tactical_contact / movement (demo-defense).
                tactical_candidate = (
                    self._pick_tactical_contact(events + fight_start_events, scene)
                    if self._demo_safe else None
                )
                movement_candidate = self._pick_movement(scene) if self._demo_safe else None

                now = time.monotonic()
                detector_done = (
                    config.source_mode == "video"
                    and not self._detector.get_stats().get("running", True)
                )

                # ── Итерация 3: исход раунда (надёжный сигнал) ───────────────
                round_event = self._poll_round_outcome(scene, now)
                if round_event is not None:
                    self._append_event(round_event, "round")
                    self._submit_comment([round_event], scene, kind="event")
                    self._round_started_announced = False  # после раунда — можно объявить новый
                    continue

                if self._pending_events and self._pending_ready(now, detector_done):
                    batch = self._pop_pending()
                    self._submit_comment(batch, scene, kind="event")
                    continue

                # ── Итерация 5: автономные «темповые» реплики (живые факты) ───
                broadcast_event = self._pick_broadcast_event(scene, now)

                if self._can_emit_filler(now, commentable, scene):
                    filler = {
                        "timestamp": float(scene.get("timestamp") or self._session_sec()),
                        "event_type": "scene_calm",
                        "details": {"source": "realtime_lab"},
                    }
                    self._append_event(filler, "filler")
                    self._submit_comment([filler], scene, kind="filler")
                # ── Итерация 4: tactical_contact (контакт, НЕ фраг) ──────────
                elif tactical_candidate and self._can_emit_tactical_contact(now):
                    self._append_event(tactical_candidate, "tactical")
                    self._submit_comment([tactical_candidate], scene, kind="event")
                    self._last_tactical_contact_monotonic = now
                # ── Итерация 4: осторожный movement по смене зоны ────────────
                elif movement_candidate and self._can_emit_movement(now):
                    self._append_event(movement_candidate, "movement")
                    self._submit_comment([movement_candidate], scene, kind="event")
                    self._last_movement_monotonic = now
                # ── Итерация 5: killfeed-tempo / round_start_candidate ───────
                elif broadcast_event is not None:
                    self._append_event(broadcast_event, "broadcast")
                    self._submit_comment([broadcast_event], scene, kind="event")

                if detector_done and not self._pending_events:
                    with self._lock:
                        self._running = False
                        self._status = "idle"
                        self._save_session()
                    break

            except Exception as exc:
                logger.exception("Realtime Lab loop error")
                with self._lock:
                    self._errors.append(str(exc))
                    self._errors = self._errors[-50:]
                    self._status = "error"
                time.sleep(1.0)

    def _add_pending(self, event: dict) -> None:
        key = _event_key(event)
        if key in self._pending_keys:
            return
        self._pending_keys.add(key)
        self._pending_added_monotonic[key] = time.monotonic()
        self._pending_events.append(event)
        self._pending_events = sort_events_by_importance(self._pending_events)[0:6]

    def _tts_is_busy(self) -> bool:
        return bool(self._tts_thread and self._tts_thread.is_alive())

    def _round_outcome_debounced(self, now: float) -> bool:
        """True, если round_outcome недавно уже был (не чаще раза в 9 c)."""
        return bool(self._last_round_outcome_monotonic and now - self._last_round_outcome_monotonic < 9.0)

    def _run_banner_ocr(self, frame_bgr) -> str | None:
        """Best-effort OCR верхне-центрального баннера. Лениво подключает движок;
        при отсутствии OCR/ошибке возвращает None (честно, без выдумки)."""
        try:
            import numpy as _np  # noqa: F401
            h, w = frame_bgr.shape[:2]
            x1, x2, y1, y2 = RoundEndBannerDetector.BANNER_CROP
            crop = frame_bgr[int(h * y1):int(h * y2), int(w * x1):int(w * x2)]
            if crop.size == 0:
                return None
            reader = getattr(self, "_banner_ocr_reader", None)
            if reader is None:
                try:
                    import easyocr  # type: ignore
                    reader = easyocr.Reader(["ru", "en"], gpu=False, verbose=False)
                except Exception:  # noqa: BLE001
                    try:
                        import pytesseract  # type: ignore
                        reader = ("tesseract", pytesseract)
                    except Exception:  # noqa: BLE001
                        reader = False  # OCR недоступен — больше не пробуем
                self._banner_ocr_reader = reader
            if not reader:
                return None
            if isinstance(reader, tuple) and reader[0] == "tesseract":
                return reader[1].image_to_string(crop, lang="rus+eng")
            results = reader.readtext(crop, detail=0)  # easyocr
            return " ".join(results) if results else None
        except Exception:  # noqa: BLE001
            return None

    def _poll_round_banner(self, scene: dict, now: float) -> dict | None:
        """Детектит баннер конца раунда («ВЫ ПОБЕДИЛИ») по OCR top-center crop.
        Возвращает round_outcome (win/loss) или None. round_end_unknown логируем,
        но НЕ озвучиваем (без выдумки)."""
        if not self._config or not self._config.round_banner_ocr or not self._detector:
            return None
        if self._round_outcome_debounced(now):
            return None
        frame = self._detector.get_latest_frame_bgr()
        if frame is None:
            return None
        text = self._run_banner_ocr(frame)
        if not text:
            return None
        side = self._effective_player_side()
        verdict = RoundEndBannerDetector.classify_banner(text, side)
        if not verdict:
            return None
        self._last_round_outcome_monotonic = now
        # Evidence-crop в session media (для проверки).
        try:
            import cv2 as _cv2
            media_dir = DATA_DIR / f"{self._session_file.stem}_media"
            media_dir.mkdir(parents=True, exist_ok=True)
            _cv2.imwrite(str(media_dir / f"round_banner_{int(now)}.jpg"), frame)
        except Exception:  # noqa: BLE001
            pass
        if verdict.get("result") not in {"win", "loss"}:
            # Баннер есть, но победитель не определён → unknown, без озвучки.
            with self._lock:
                self._round_outcomes.append({
                    "event_type": "round_end_unknown", "source": "round_banner_ocr",
                    "ocr_text": text, "source_at": self._session_sec(),
                })
            return None
        outcome = make_round_outcome(
            verdict.get("winner_side"), side, "round_banner_ocr", self._session_sec(),
            confidence=verdict.get("confidence", "high"),
        )
        if not outcome:
            return None
        outcome["ocr_text"] = text
        with self._lock:
            self._round_outcomes.append(outcome)
            self._round_outcomes = self._round_outcomes[-60:]
        logger.info("ROUND BANNER: %s (%s) ocr=%r", outcome["result"], outcome["winner_side"], text)
        return {
            "timestamp": float(scene.get("timestamp") or self._session_sec()),
            "event_type": "round_outcome",
            "details": {**outcome, "outcome_source": "round_banner_ocr"},
        }

    def _poll_round_outcome(self, scene: dict, now: float) -> dict | None:
        """Опрашивает баннер конца раунда (OCR) и RoundOutcomeMonitor (счёт/живые).
        Возвращает round_outcome ТОЛЬКО при надёжном сигнале; win/loss не
        выдумываем (итерация 8)."""
        # 1) Баннер «ВЫ ПОБЕДИЛИ» (если включён OCR) — самый надёжный сигнал.
        banner_event = self._poll_round_banner(scene, now)
        if banner_event is not None:
            return banner_event
        gs = scene.get("game_state") if isinstance(scene.get("game_state"), dict) else {}
        player_side = self._effective_player_side()
        outcome = self._round_monitor.update(
            score_t=gs.get("score_t"),
            score_ct=gs.get("score_ct"),
            alive_t=gs.get("alive_t"),
            alive_ct=gs.get("alive_ct"),
            player_side=player_side,
            ts=self._session_sec(),
        )
        if not outcome:
            return None
        # Логируем исход в session JSON (для отчёта/проверки) всегда.
        with self._lock:
            self._round_outcomes.append(outcome)
            self._round_outcomes = self._round_outcomes[-60:]
        # В demo-safe озвучиваем только определённый исход (won/lost).
        if outcome.get("outcome") not in {"round_won", "round_lost"}:
            return None
        return {
            "timestamp": float(scene.get("timestamp") or self._session_sec()),
            "event_type": "round_outcome",
            "details": {
                "source": "round_monitor",
                "outcome": outcome["outcome"],
                "winner_side": outcome.get("winner_side"),
                "player_side": player_side,
                "confidence": outcome.get("confidence"),
                "outcome_source": outcome.get("source"),
            },
        }

    # ── Итерация 4: позиция, round_state, tactical_contact, movement ─────────
    def _scene_zone(self, scene: dict) -> str:
        minimap = scene.get("minimap") if isinstance(scene.get("minimap"), dict) else {}
        return str(minimap.get("player_zone") or "")

    def _position_is_fresh(self, now: float) -> bool:
        pos = self._last_good_position
        return bool(pos and now - pos.get("last_seen_monotonic", 0.0) <= POSITION_FRESHNESS_SEC)

    def _update_last_good_position(self, scene: dict, now: float) -> None:
        """Запоминает последнюю НАДЁЖНУЮ зону игрока (last_good_position_context)."""
        zone = self._scene_zone(scene)
        if not zone_locative(zone):   # пустая/«неизвестно»/нераспознанная — пропускаем
            return
        minimap = scene.get("minimap") if isinstance(scene.get("minimap"), dict) else {}
        marker = str(minimap.get("player_marker_source") or "")
        # Низкоуверенный fallback-маркер не считаем надёжным источником зоны.
        if marker.endswith("_fallback"):
            return
        prev = self._last_good_position or {}
        prev_zone = prev.get("zone")
        changed = prev_zone != zone
        # Итерация 6: счётчик стабильности — сколько подряд тиков держится зона.
        # Зона считается «стабильной» только после нескольких подтверждений (не
        # мгновенный флик миникарты, который давал ложные «кэтволк»).
        seen_count = 1 if changed else int(prev.get("seen_count", 1)) + 1
        self._last_good_position = {
            "zone": zone,
            "prev_zone": prev_zone if changed else prev.get("prev_zone"),
            "changed_at": self._session_sec() if changed else prev.get("changed_at"),
            "last_seen_at": self._session_sec(),
            "last_seen_monotonic": now,
            "seen_count": seen_count,
            "stable": seen_count >= 3,   # ~1.5 c при minimap_interval 0.5
            "player_side": self._locked_player_side or self._resolved_player_side,
            "source": marker or "minimap",
            "is_known": True,
        }

    def _zone_is_trustworthy(self, now: float) -> bool:
        """Зона надёжна для голоса: свежая И стабильная (не мгновенный флик)."""
        pos = self._last_good_position
        return bool(pos and self._position_is_fresh(now) and pos.get("stable"))

    # ── Итерация 7: единая сторона + incident-приоритет + zone-voice gate ────
    def _effective_player_side(self) -> str:
        """Единая «наша» сторона: locked имеет приоритет над config.player_side
        (который может остаться 'auto'). Используется везде в incident-логике."""
        if self._locked_player_side in {"CT", "T"}:
            return self._locked_player_side
        if self._resolved_player_side in {"CT", "T"}:
            return self._resolved_player_side
        cfg_side = getattr(self._config, "player_side", "CT") if self._config else "CT"
        return cfg_side if cfg_side in {"CT", "T"} else "CT"

    @staticmethod
    def _has_event_type(events: list[dict], event_type: str) -> bool:
        return any(str(e.get("event_type") or "") == event_type for e in events)

    # Incident-типы по приоритету (выше = важнее).
    _INCIDENT_PRIORITY = [
        "round_outcome",
        "possible_trade",
        "pov_confirmed_kill",
        "contact_then_death",
        "pov_confirmed_death",
    ]

    def _find_primary_incident(self, events: list[dict]) -> dict | None:
        """Возвращает incident-событие наивысшего приоритета из batch (или None).
        Он ОБЯЗАН перебивать engagement/saw_enemy/movement как primary."""
        for inc_type in self._INCIDENT_PRIORITY:
            for e in events:
                if str(e.get("event_type") or "") == inc_type:
                    return e
        return None

    def _zone_voice_allowed(self, pos: dict | None) -> bool:
        """Можно ли называть зону голосом. При radar_fixed=false или ненадёжном
        маркере — НЕТ (для demo-safe полностью отключаем зону в голосе)."""
    
        if not self._config or not self._config.radar_fixed:
            return False
        if not pos or not pos.get("stable"):
            return False
        zone = str(pos.get("zone") or "").strip().lower()
        if zone in {"", "неизвестно", "unknown"}:
            return False
        marker = str(pos.get("source") or "").lower()
        bad_markers = ("fallback", "missing_slot", "rotating", "unknown", "spectator_static")
        if any(b in marker for b in bad_markers):
            return False
        return True

    def _tactical_context(self, now: float) -> dict:
        """Собирает tactical_context (зона/контакт/возможный размен) для карточки.
        Зону отдаём ТОЛЬКО если она надёжна (иначе говорим без позиции)."""
        trustworthy = self._zone_is_trustworthy(now)
        pos = self._last_good_position if trustworthy else None
        recent_contact = bool(
            self._last_contact_monotonic and now - self._last_contact_monotonic <= DEATH_IN_COMBAT_WINDOW_SEC
        )
        return {
            "zone": (pos or {}).get("zone", ""),
            "prev_zone": (pos or {}).get("prev_zone", ""),
            "movement": "",
            "recent_contact": recent_contact,
            "possible_trade": False,
            "after_contact": recent_contact,
            "confidence": "medium" if pos else "low",
        }

    def _update_round_state(self, scene: dict) -> None:
        gs = scene.get("game_state") if isinstance(scene.get("game_state"), dict) else {}
        self._round_state = build_round_state(
            score_t=gs.get("score_t"), score_ct=gs.get("score_ct"),
            alive_t=gs.get("alive_t"), alive_ct=gs.get("alive_ct"),
        )

    def _pick_tactical_contact(self, events: list[dict], scene: dict) -> dict | None:
        """Из сильных, но НЕ подтверждённых как kill сигналов делает контакт-реплику
        (опасность, без утверждения фрага). Итерация 4, задача 5."""
        now = time.monotonic()
        has_zone = self._position_is_fresh(now)
        for ev in events:
            if qualifies_tactical_contact(ev, has_zone=has_zone):
                det = ev.get("details") or {}
                zone = det.get("player_zone") or (self._last_good_position or {}).get("zone") or ""
                if not zone_locative(zone):
                    zone = ""
                return {
                    "timestamp": float(scene.get("timestamp") or self._session_sec()),
                    "event_type": "tactical_contact",
                    "details": {"source": "tactical_contact", "zone": zone,
                                "from_event": ev.get("event_type")},
                }
        return None

    def _pick_movement(self, scene: dict) -> dict | None:
        """Осторожный movement по смене зоны (whitelist Dust2). Итерация 6:
        озвучиваем только если новая зона СТАБИЛЬНА (не мгновенный флик)."""
        pos = self._last_good_position
        if not pos or not pos.get("stable"):
            return None
        prev_zone, zone = pos.get("prev_zone"), pos.get("zone")
        if not movement_transition_allowed(prev_zone, zone):
            return None
        changed_at = pos.get("changed_at")
        # Переход должен быть свежим (<=8 c).
        if changed_at is not None and (self._session_sec() - float(changed_at)) > MOVEMENT_MAX_TRANSITION_SEC:
            return None
        return {
            "timestamp": float(scene.get("timestamp") or self._session_sec()),
            "event_type": "movement",
            "details": {"source": "movement", "zone": zone, "prev_zone": prev_zone},
        }

    def _can_emit_tactical_contact(self, now: float) -> bool:
        if self._tts and (not self._tts_ready or self._tts_is_busy()):
            return False
        if self._pending_events or self._round_end_locked(now):
            return False
        if self._last_tactical_contact_monotonic and now - self._last_tactical_contact_monotonic < TACTICAL_CONTACT_COOLDOWN_SEC:
            return False
        if self._last_combat_event_monotonic and now - self._last_combat_event_monotonic < ENGAGEMENT_AFTER_COMBAT_QUIET_SEC:
            return False
        return True

    def _can_emit_movement(self, now: float) -> bool:
        if self._tts and (not self._tts_ready or self._tts_is_busy()):
            return False
        if self._pending_events or self._round_end_locked(now):
            return False
        if self._last_movement_monotonic and now - self._last_movement_monotonic < MOVEMENT_COOLDOWN_SEC:
            return False
        # Не сразу после death/kill.
        if self._last_combat_event_monotonic and now - self._last_combat_event_monotonic < MOVEMENT_POST_COMBAT_QUIET_SEC:
            return False
        return True

    def _pick_broadcast_event(self, scene: dict, now: float) -> dict | None:
        """Итерация 6: voiced killfeed_tempo и round_start_candidate ОТКЛЮЧЕНЫ —
        они давали общие/бредовые фразы. Осмысленные эпизоды теперь строит
        IncidentAggregator (pov_confirmed_kill / possible_trade / contact_then_death).
        Метод оставлен как no-op для совместимости (debug-контекст — в _broadcast)."""
        return None

    def _can_emit_filler(self, now: float, commentable: list[dict], scene: dict) -> bool:
        """Фоновая речь идёт только когда экран действительно спокойный."""
        if not self._config or not self._config.use_fillers:
            self._last_filler_block_reason = "disabled"
            return False
        if self._pending_events or commentable:
            self._last_filler_block_reason = "event_pending"
            return False
        if self._tts and (not self._tts_ready or self._tts_is_busy()):
            self._last_filler_block_reason = "tts_busy"
            return False
        if self._round_end_locked(now):
            self._last_filler_block_reason = "round_end_lock"
            return False
        if _scene_time(scene) < FILLER_OPENING_SILENCE_SEC:
            self._last_filler_block_reason = "opening_silence"
            return False
        if now - self._last_high_impact_monotonic < FILLER_POST_HIGH_IMPACT_SEC:
            self._last_filler_block_reason = "post_high_impact"
            return False
        if now - self._last_combat_event_monotonic < POST_COMBAT_QUIET_SEC:
            self._last_filler_block_reason = "post_combat_event"
            return False
        if self._scene_has_recent_killfeed_activity(scene):
            self._last_filler_block_reason = "recent_killfeed"
            return False
        if self._scene_is_probably_round_over(scene):
            self._last_filler_block_reason = "late_round_no_filler"
            return False
        if self._recent_scene_has_combat_risk(scene):
            self._last_filler_block_reason = "recent_combat_risk"
            return False
        if self._scene_has_combat_risk(scene):
            self._last_filler_block_reason = "combat_risk"
            return False
        last_comment_time = max(self._last_comment_monotonic, self._last_comment_submit_monotonic)
        if now - max(last_comment_time, self._last_filler_monotonic) < self._config.filler_interval:
            self._last_filler_block_reason = "interval"
            return False
        self._last_filler_block_reason = ""
        return True

    def _scene_contact_stats(self, scene: dict) -> dict:
        """Оценивает ранний POV-контакт до killfeed: враг появился и насколько близко к центру."""
        if not self._config:
            return {"visible": False, "enemy_count": 0, "best_conf": 0.0, "near_crosshair": False, "center_dist_norm": 9.0}

        player_side = self._config.player_side
        enemy_class = "t-player" if player_side == "CT" else "ct-player"

        frame_w = float(max(1, self._config.capture_width))
        frame_h = float(max(1, round(frame_w * 9 / 16)))
        cx0, cy0 = frame_w / 2.0, frame_h / 2.0
        best_conf = 0.0
        best_dist = 9.0
        valid_enemy_count = 0
        stable_enemy_count = 0
        best_aspect = 0.0
        detections = scene.get("detections") if isinstance(scene.get("detections"), list) else []
        for det in detections:
            if not isinstance(det, dict) or str(det.get("class", "")) != enemy_class:
                continue
            conf = _safe_float(det.get("confidence"), 0.0)
            bbox = det.get("bbox") if isinstance(det.get("bbox"), list) else []
            aspect = 0.0
            dist = 9.0
            if len(bbox) >= 4:
                x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
                width = max(1.0, x2 - x1)
                height = max(1.0, y2 - y1)
                aspect = height / width
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                dx = (cx - cx0) / max(cx0, 1.0)
                dy = (cy - cy0) / max(cy0, 1.0)
                dist = (dx * dx + dy * dy) ** 0.5
            # Силуэт игрока: выше ширины, но не «столб» (тени/пальмы дают 4-5+).
            upright = FIGHT_START_MIN_ASPECT <= aspect <= FIGHT_START_MAX_ASPECT
            stable = bool(det.get("stable"))
            strong_unstable = conf >= FIGHT_START_UNSTABLE_MIN_CONF
            low_conf_centered = (
                conf >= FIGHT_START_MIN_CONF * 0.85
                and dist <= FIGHT_START_LOW_CONF_CENTER_NORM
            )
            if upright and (stable or strong_unstable or low_conf_centered):
                valid_enemy_count += 1
                stable_enemy_count += 1 if stable else 0
                best_conf = max(best_conf, conf)
                best_aspect = max(best_aspect, aspect)
                best_dist = min(best_dist, dist)

        visible = valid_enemy_count > 0
        near_crosshair = visible and best_dist <= FIGHT_START_NEAR_CENTER_NORM
        return {
            "visible": visible,
            "enemy_count": valid_enemy_count,
            "stable_enemy_count": stable_enemy_count,
            "best_conf": best_conf,
            "best_aspect": best_aspect,
            "near_crosshair": near_crosshair,
            "center_dist_norm": best_dist,
        }

    def _collect_fight_start_events(self, scene: dict, current_events: list[dict]) -> list[dict]:
        """Создаёт ранний engagement, когда враг только появляется в POV."""
        if not self._config:
            return []
        if any(event.get("event_type") in {"player_killed", "trade_kill", "round_winning_kill", "we_died"} for event in current_events):
            return []
        if self._round_end_locked():
            return []

        now = time.monotonic()
        scene_ts = _scene_time(scene)
        stats = self._scene_contact_stats(scene)
        if not stats["visible"]:
            return []

        was_visible = now - self._last_enemy_visible_monotonic <= FIGHT_START_VISIBLE_RESET_SEC
        self._last_enemy_visible_monotonic = now
        if now - self._last_fight_start_monotonic < FIGHT_START_COOLDOWN_SEC:
            return []
        if now - self._last_high_impact_monotonic < 1.2:
            return []
        if was_visible and not stats["near_crosshair"]:
            return []
        if stats["best_conf"] < FIGHT_START_MIN_CONF and not stats["near_crosshair"]:
            return []

        self._last_fight_start_monotonic = now
        minimap = scene.get("minimap") if isinstance(scene.get("minimap"), dict) else {}
        return [{
            "timestamp": scene_ts or self._session_sec(),
            "event_type": "engagement",
            "details": {
                "source": "pov_contact_start",
                "enemy_count": stats["enemy_count"],
                "stable_enemy_count": stats["stable_enemy_count"],
                "enemy_best_conf": round(stats["best_conf"], 3),
                "enemy_best_aspect": round(stats["best_aspect"], 2),
                "near_crosshair": stats["near_crosshair"],
                "center_dist_norm": round(stats["center_dist_norm"], 3),
                "player_zone": minimap.get("player_zone"),
                "player_side": self._config.player_side,
            },
        }]

    def _recent_scene_has_combat_risk(self, scene: dict) -> bool:
        """Блокирует filler, если враг мелькнул в последних кадрах, но текущий кадр уже пустой."""
        scene_ts = _scene_time(scene)
        if scene_ts <= 0 or not self._detector:
            return False
        try:
            frames = self._detector.get_frame_buffer()
        except Exception:
            return False
        cutoff = scene_ts - RECENT_COMBAT_RISK_WINDOW_SEC
        for frame in frames:
            ts = _scene_time(frame)
            if cutoff <= ts <= scene_ts and self._scene_has_combat_risk(frame):
                return True
        return False

    def _scene_has_recent_killfeed_activity(self, scene: dict) -> bool:
        """Не даёт filler поверх недавних killfeed-событий, даже если они уже обработаны."""
        scene_ts = _scene_time(scene)
        if scene_ts <= 0:
            return False
        recent_ts = [
            _event_time(event)
            for event in self._recent_kill_events
            if _event_time(event) > 0
        ]
        if not recent_ts:
            return False
        return scene_ts - max(recent_ts) < FILLER_RECENT_KILL_QUIET_SEC

    def _scene_is_probably_round_over(self, scene: dict) -> bool:
        """После ожидаемого конца раунда лучше молчать, пока не пришёл новый event."""
        if not self._config:
            return False
        scene_ts = _scene_time(scene)
        if scene_ts <= 0:
            return False
        if scene_ts < self._config.round_end_after_sec:
            return False
        return self._killfeed_kills_seen > 0 or bool(self._recent_kill_events)

    def _round_end_locked(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        return bool(self._round_end_lock_until and now < self._round_end_lock_until)

    def _enter_round_end_lock(self, source_ts: float = 0.0) -> None:
        self._round_result_emitted = True
        self._round_result_source_ts = source_ts
        self._round_end_lock_until = max(
            self._round_end_lock_until,
            time.monotonic() + ROUND_END_LOCK_SEC,
        )

    def _scene_has_combat_risk(self, scene: dict) -> bool:
        if not self._config:
            return False

        game_state = scene.get("game_state") if isinstance(scene.get("game_state"), dict) else {}
        if game_state.get("we_died"):
            return True

        player_side = self._config.player_side
        raw_counts = scene.get("raw_counts") if isinstance(scene.get("raw_counts"), dict) else {}
        stable_counts = scene.get("stable_counts") if isinstance(scene.get("stable_counts"), dict) else {}
        enemy_key = "t_count" if player_side == "CT" else "ct_count"
        if int(raw_counts.get(enemy_key, 0) or 0) > 0:
            return True
        if int(stable_counts.get(enemy_key, 0) or 0) > 0:
            return True

        detections = scene.get("detections") if isinstance(scene.get("detections"), list) else []
        has_t = False
        has_ct = False
        for det in detections:
            if not isinstance(det, dict):
                continue
            class_name = str(det.get("class", ""))
            if not _is_player_class(class_name):
                continue
            conf = _safe_float(det.get("confidence"), 0.0)
            if class_name == "t-player":
                has_t = True
            if class_name == "ct-player":
                has_ct = True
            if _is_enemy_class(class_name, player_side) and conf >= FILLER_RAW_ENEMY_CONF:
                return True

        return has_t and has_ct

    def _attach_viewpoint_context(self, events: list[dict], scene: dict) -> list[dict]:
        if not events:
            return events
        return [self._annotate_kill_viewpoint(event, scene) for event in events]

    def _annotate_kill_viewpoint(self, event: dict, scene: dict) -> dict:
        if not self._config:
            return event
        if event.get("event_type") not in {"player_killed", "round_winning_kill"}:
            return event

        details = dict(event.get("details") or {})
        if details.get("source") != "killfeed":
            return event

        player_side = self._config.player_side
        killer = details.get("killer_side")
        victim = details.get("victim_side")
        stats = self._visible_enemy_stats(event, scene)

        # ── Мультисигнальная атрибуция стороны фрага (этап P1 плана) ──
        # Цвет killfeed + дельта счётчиков живых + красная рамка POV +
        # контекст экрана. Направленная реплика — только при conf >= 0.8.
        alive_side = details.get("alive_victim_side")
        if alive_side not in {"CT", "T"} and self._detector is not None:
            try:
                event_ts = _safe_float(details.get("source_frame_time"), _event_time(event))
                alive_side = self._detector.get_alive_victim_side(event_ts)
            except Exception:  # noqa: BLE001
                alive_side = None
        # Ник игрока, прочитанный OCR в строке киллфида, — сильнейший сигнал:
        # текст и есть истина. При уверенном совпадении сторона надёжна сразу.
        nick_ratio = _safe_float(details.get("nick_match_ratio"), 0.0)
        nick_role = str(details.get("nick_match_role") or "")
        if nick_ratio >= 0.78 and nick_role in {"killer", "victim"} and player_side in {"CT", "T"}:
            enemy_side = "T" if player_side == "CT" else "CT"
            killer = player_side if nick_role == "killer" else enemy_side
            victim = enemy_side if nick_role == "killer" else player_side
            details["killer_side"] = killer
            details["victim_side"] = victim
            details["side_confidence"] = 0.9 if nick_ratio < 0.9 else 0.95
            details["side_sources"] = [f"nick_ocr:{nick_ratio:.2f}"]
            details["side_method"] = "ocr_nick"
            fusion = None
        else:
            fusion = fuse_kill_sides(
                color_killer=killer,
                color_victim=victim,
                player_side=player_side,
                pov_highlight=bool(details.get("pov_highlight")),
                highlight_strength=_safe_float(details.get("pov_highlight_strength"), 0.0),
                we_died=bool(stats["we_died"]),
                enemy_visible=bool(stats["enemy_visible"]),
                alive_victim_side=alive_side if alive_side in {"CT", "T"} else None,
            )
        if fusion is not None:
            details["side_confidence"] = fusion["confidence"]
            details["side_sources"] = fusion["sources"]
            if fusion["killer_side"] in {"CT", "T"}:
                if fusion["corrected"] and fusion["confidence"] >= SIDE_CONFIDENCE_RELIABLE:
                    # Независимые сигналы уверенно противоречат цвету — исправляем,
                    # исходное цветовое решение сохраняем для отладки.
                    details["killer_side_color"] = killer
                    details["victim_side_color"] = victim
                    details["killer_side"] = fusion["killer_side"]
                    details["victim_side"] = fusion["victim_side"]
                    details["side_corrected"] = True
                    killer = fusion["killer_side"]
                    victim = fusion["victim_side"]
                elif not killer or not victim:
                    details["killer_side"] = fusion["killer_side"]
                    details["victim_side"] = fusion["victim_side"]
                    killer = fusion["killer_side"]
                    victim = fusion["victim_side"]

        if killer == player_side and stats["enemy_visible"]:
            viewpoint = "pov_visible_kill"
        elif victim == player_side and stats["we_died"]:
            viewpoint = "pov_visible_death"
        elif stats["enemy_visible"] or stats["has_both_sides"]:
            viewpoint = "screen_contact"
        else:
            viewpoint = "killfeed_only"

        details.update({
            "viewpoint": viewpoint,
            "screen_enemy_visible": stats["enemy_visible"],
            "screen_enemy_frames": stats["enemy_frames"],
            "screen_enemy_conf": round(stats["enemy_best_conf"], 3),
            "screen_has_duel": stats["has_both_sides"],
            "screen_we_died": stats["we_died"],
            "viewpoint_window_sec": stats["window_sec"],
        })
        minimap = scene.get("minimap") if isinstance(scene.get("minimap"), dict) else {}
        if minimap.get("player_zone"):
            details["player_zone"] = minimap.get("player_zone")

        enriched = dict(event)
        enriched["details"] = details
        return enriched

    def _visible_enemy_stats(self, event: dict, scene: dict) -> dict:
        player_side = self._config.player_side if self._config else "CT"
        event_ts = _safe_float((event.get("details") or {}).get("source_frame_time"), _event_time(event))
        if event_ts <= 0:
            event_ts = _scene_time(scene)

        frames: list[dict] = []
        if self._detector:
            try:
                frames = self._detector.get_frame_buffer()
            except Exception:
                frames = []
        frames.append(scene)

        before_sec = 1.25
        after_sec = 0.45
        window_frames = []
        for frame in frames:
            ts = _scene_time(frame)
            if ts <= 0:
                continue
            if event_ts - before_sec <= ts <= event_ts + after_sec:
                window_frames.append(frame)
        if not window_frames:
            window_frames = [scene]

        enemy_key = "t_count" if player_side == "CT" else "ct_count"
        enemy_frames = 0
        enemy_best_conf = 0.0
        has_both_sides = False
        we_died = False

        for frame in window_frames:
            raw_counts = frame.get("raw_counts") if isinstance(frame.get("raw_counts"), dict) else {}
            stable_counts = frame.get("stable_counts") if isinstance(frame.get("stable_counts"), dict) else {}
            raw_enemy_count = int(raw_counts.get(enemy_key, 0) or 0)
            stable_enemy_count = int(stable_counts.get(enemy_key, 0) or frame.get(enemy_key, 0) or 0)
            frame_enemy_visible = raw_enemy_count > 0 or stable_enemy_count > 0
            frame_has_t = int(raw_counts.get("t_count", 0) or stable_counts.get("t_count", 0) or frame.get("t_count", 0) or 0) > 0
            frame_has_ct = int(raw_counts.get("ct_count", 0) or stable_counts.get("ct_count", 0) or frame.get("ct_count", 0) or 0) > 0

            detections = frame.get("detections") if isinstance(frame.get("detections"), list) else []
            for det in detections:
                if not isinstance(det, dict):
                    continue
                class_name = str(det.get("class", ""))
                if class_name == "t-player":
                    frame_has_t = True
                elif class_name == "ct-player":
                    frame_has_ct = True
                if _is_enemy_class(class_name, player_side):
                    conf = _safe_float(det.get("confidence"), 0.0)
                    enemy_best_conf = max(enemy_best_conf, conf)
                    if conf >= FILLER_RAW_ENEMY_CONF:
                        frame_enemy_visible = True

            if frame_enemy_visible:
                enemy_frames += 1
            if frame_has_t and frame_has_ct:
                has_both_sides = True
            game_state = frame.get("game_state") if isinstance(frame.get("game_state"), dict) else {}
            we_died = we_died or bool(game_state.get("we_died"))

        return {
            "enemy_visible": enemy_frames > 0,
            "enemy_frames": enemy_frames,
            "enemy_best_conf": enemy_best_conf,
            "has_both_sides": has_both_sides,
            "we_died": we_died,
            "window_sec": round(before_sec + after_sec, 2),
        }

    def _killfeed_kill_events(self, events: list[dict]) -> list[dict]:
        return [
            event for event in events
            if event.get("event_type") in {"player_killed", "round_winning_kill", "trade_kill"}
            and (event.get("details") or {}).get("source") == "killfeed"
        ]

    def _has_opposite_kill_pair(self, events: list[dict], max_gap: float | None = None) -> bool:
        killfeed_kills = self._killfeed_kill_events(events)
        if len(killfeed_kills) < 2:
            return False
        if max_gap is None:
            max_gap = _trade_gap_limit(self._config, 3.0)
        for idx, left in enumerate(killfeed_kills):
            left_side = (left.get("details") or {}).get("killer_side")
            left_ts = _event_time(left)
            if not left_side or left_ts <= 0:
                continue
            for right in killfeed_kills[idx + 1:]:
                right_side = (right.get("details") or {}).get("killer_side")
                right_ts = _event_time(right)
                if not right_side or right_ts <= 0 or right_side == left_side:
                    continue
                if abs(right_ts - left_ts) <= max_gap:
                    if not _trade_pair_reliable(left, right):
                        continue
                    return True
        return False

    def _build_trade_event_from_pair(self, left: dict, right: dict, reason: str) -> dict | None:
        if not self._config or not _opposite_side_pair(left, right):
            return None

        left_ts = _event_time(left)
        right_ts = _event_time(right)
        if left_ts <= 0 or right_ts <= 0:
            return None

        first, second = (left, right) if left_ts <= right_ts else (right, left)
        first_side = _event_side(first, "killer_side")
        second_side = _event_side(second, "killer_side")
        player_side = self._config.player_side
        if first_side == player_side and second_side != player_side:
            order = "frag_then_death"
        elif first_side != player_side and second_side == player_side:
            order = "death_then_answer"
        else:
            order = "generic"

        first_details = first.get("details") or {}
        second_details = second.get("details") or {}
        first_viewpoint = _event_viewpoint(first)
        second_viewpoint = _event_viewpoint(second)
        pov_visible = first_viewpoint.startswith("pov_visible") or second_viewpoint.startswith("pov_visible")
        player_zone = (
            second_details.get("player_zone")
            or first_details.get("player_zone")
            or ""
        )
        return {
            "timestamp": round(max(left_ts, right_ts), 3),
            "event_type": "trade_kill",
            "details": {
                "source": "killfeed",
                "viewpoint": "pov_visible_trade" if pov_visible else "killfeed_only_trade",
                "pov_visible": pov_visible,
                "first_viewpoint": first_viewpoint,
                "second_viewpoint": second_viewpoint,
                "player_side": player_side,
                "trade_reason": reason,
                "trade_order": order,
                "first_killer_side": first_side,
                "first_victim_side": _event_side(first, "victim_side"),
                "second_killer_side": second_side,
                "second_victim_side": _event_side(second, "victim_side"),
                "first_frame_id": first_details.get("frame_id"),
                "second_frame_id": second_details.get("frame_id"),
                "first_ts": round(_event_time(first), 3),
                "second_ts": round(_event_time(second), 3),
                "trade_gap_sec": round(abs(right_ts - left_ts), 2),
                "player_zone": player_zone,
            },
        }

    def _build_general_trade_event(self, events: list[dict], max_gap: float | None = None) -> dict | None:
        # Итерация 3: в demo-safe trade как отдельная voiced-реплика отключён
        # (слишком частый источник wrong «размен честный»). Озвучиваем смерть.
        if self._demo_safe:
            return None
        if any(event.get("event_type") == "round_winning_kill" for event in events):
            return None
        killfeed_kills = [
            event for event in self._killfeed_kill_events(events)
            if event.get("event_type") == "player_killed"
        ]
        if len(killfeed_kills) < 2:
            return None
        if max_gap is None:
            max_gap = _trade_gap_limit(self._config, 3.0)
        best_pair: tuple[float, dict, dict] | None = None
        kills = sorted(killfeed_kills, key=_event_time)
        for idx, left in enumerate(kills):
            for right in kills[idx + 1:]:
                if not _opposite_side_pair(left, right):
                    continue
                if not _trade_pair_reliable(left, right):
                    continue
                gap = abs(_event_time(right) - _event_time(left))
                if gap <= max_gap and (best_pair is None or gap < best_pair[0]):
                    best_pair = (gap, left, right)
        if not best_pair:
            return None
        return self._build_trade_event_from_pair(best_pair[1], best_pair[2], "opposite_kill_pair")

    def _build_recent_trade_event(self, event: dict) -> dict | None:
        if self._demo_safe:
            return None
        if event.get("event_type") != "player_killed":
            return None
        if (event.get("details") or {}).get("source") != "killfeed":
            return None
        event_ts = _event_time(event)
        if event_ts <= 0:
            return None

        max_gap = _trade_gap_limit(self._config, 3.0)
        best_pair: tuple[float, dict] | None = None
        recent_events = self._recent_kill_events + self._pending_events
        if any(recent.get("event_type") == "round_winning_kill" for recent in recent_events):
            return None
        for recent in self._killfeed_kill_events(recent_events):
            if recent is event or recent.get("event_type") != "player_killed":
                continue
            if not _opposite_side_pair(recent, event):
                continue
            if not _trade_pair_reliable(recent, event):
                continue
            gap = abs(event_ts - _event_time(recent))
            if gap <= max_gap and (best_pair is None or gap < best_pair[0]):
                best_pair = (gap, recent)
        if not best_pair:
            return None
        return self._build_trade_event_from_pair(best_pair[1], event, "recent_opposite_kill")

    def _build_pov_trade_event(self, events: list[dict]) -> dict | None:
        """Собирает POV-trade только если есть наша смерть и ответный фраг рядом."""
        if self._demo_safe:
            return None
        if not self._config:
            return None
        player_side = self._config.player_side
        if player_side not in {"CT", "T"}:
            return None

        we_died_events = [event for event in events if event.get("event_type") == "we_died"]
        killfeed_kills = self._killfeed_kill_events(events)
        if not we_died_events or len(killfeed_kills) < 2:
            return None

        enemy_kills = [
            event for event in killfeed_kills
            if (event.get("details") or {}).get("killer_side") not in {None, player_side}
        ]
        friendly_kills = [
            event for event in killfeed_kills
            if (event.get("details") or {}).get("killer_side") == player_side
        ]
        if not enemy_kills or not friendly_kills:
            return None

        death_window_sec = 1.15
        reply_window_sec = _trade_gap_limit(self._config, 3.0)
        best_trade: dict | None = None
        best_score: float | None = None

        for enemy_event in enemy_kills:
            enemy_ts = _event_time(enemy_event)
            if enemy_ts <= 0:
                continue
            for death_event in we_died_events:
                death_ts = _event_time(death_event)
                if death_ts <= 0 or abs(enemy_ts - death_ts) > death_window_sec:
                    continue
                for friendly_event in friendly_kills:
                    friendly_ts = _event_time(friendly_event)
                    if friendly_ts <= 0 or abs(friendly_ts - enemy_ts) > reply_window_sec:
                        continue

                    score = abs(enemy_ts - death_ts) + abs(friendly_ts - enemy_ts)
                    if best_score is not None and score >= best_score:
                        continue

                    order = "frag_then_death" if friendly_ts < enemy_ts else "death_then_answer"
                    best_score = score
                    best_trade = {
                        "timestamp": round(max(enemy_ts, death_ts, friendly_ts), 3),
                        "event_type": "trade_kill",
                        "details": {
                            "source": "killfeed",
                            "viewpoint": "pov_visible_trade",
                            "pov_visible": True,
                            "enemy_viewpoint": _event_viewpoint(enemy_event),
                            "friendly_viewpoint": _event_viewpoint(friendly_event),
                            "player_side": player_side,
                            "trade_reason": "pov_death_answer_window",
                            "trade_order": order,
                            "enemy_kill_side": (enemy_event.get("details") or {}).get("killer_side"),
                            "friendly_kill_side": (friendly_event.get("details") or {}).get("killer_side"),
                            "enemy_kill_frame_id": (enemy_event.get("details") or {}).get("frame_id"),
                            "friendly_kill_frame_id": (friendly_event.get("details") or {}).get("frame_id"),
                            "enemy_kill_ts": round(enemy_ts, 3),
                            "friendly_kill_ts": round(friendly_ts, 3),
                            "we_died_ts": round(death_ts, 3),
                            "trade_gap_sec": round(abs(friendly_ts - enemy_ts), 2),
                            "death_gap_sec": round(abs(enemy_ts - death_ts), 2),
                        },
                    }
        return best_trade

    def _pending_has_death_anchor(self, events: list[dict]) -> bool:
        if not self._config:
            return False
        player_side = self._config.player_side
        if player_side not in {"CT", "T"}:
            return False
        death_times = [_event_time(event) for event in events if event.get("event_type") == "we_died"]
        enemy_kill_times = [
            _event_time(event)
            for event in self._killfeed_kill_events(events)
            if (event.get("details") or {}).get("killer_side") not in {None, player_side}
        ]
        return any(
            death_ts > 0 and kill_ts > 0 and abs(death_ts - kill_ts) <= 1.15
            for death_ts in death_times
            for kill_ts in enemy_kill_times
        )

    def _single_kill_wait_sec(self) -> float:
        # Live-режим: одиночный killfeed озвучиваем сразу.
        # Если следом появляется ответный фраг, он соберётся в trade_kill и
        # прервёт прошлую реплику через director/interrupt.
        return 0.0

    def _opposite_kill_pair_ready(self, now: float) -> bool:
        if not self._has_opposite_kill_pair(self._pending_events):
            return False
        if not self._config:
            return True

        player_side = self._config.player_side
        enemy_added_times = [
            self._pending_added_monotonic.get(_event_key(event), now)
            for event in self._killfeed_kill_events(self._pending_events)
            if (event.get("details") or {}).get("killer_side") not in {None, player_side}
        ]
        if enemy_added_times and now - max(enemy_added_times) < 0.15:
            return False
        return True

    def _pending_ready(self, now: float, detector_done: bool) -> bool:
        if not self._pending_events:
            return False
        if detector_done:
            return True
        if not self._config:
            return False

        event_types = {str(event.get("event_type", "")) for event in self._pending_events}
        urgent_event_types = {
            "player_killed",
            "trade_kill",
            "we_died",
            "round_winning_kill",
            "multi_kill",
            # Итерация 6: incident-события озвучиваем сразу.
            "pov_confirmed_kill",
            "possible_trade",
            "contact_then_death",
            "pov_confirmed_death",
        }
        last_comment_time = max(self._last_comment_monotonic, self._last_comment_submit_monotonic)
        if not (event_types & urgent_event_types) and now - last_comment_time < self._config.cooldown:
            return False
        if event_types <= {"engagement", "ongoing_fight"}:
            oldest = min(
                self._pending_added_monotonic.get(_event_key(event), now)
                for event in self._pending_events
            )
            return now - oldest >= ENGAGEMENT_CONFIRM_WAIT_SEC
        if event_types & {"trade_kill", "multi_kill", "bomb_planted"}:
            return True
        if self._build_general_trade_event(self._pending_events):
            return True
        if self._build_pov_trade_event(self._pending_events):
            return True
        if self._opposite_kill_pair_ready(now):
            return True

        if event_types & {"we_died"}:
            oldest = min(
                self._pending_added_monotonic.get(_event_key(event), now)
                for event in self._pending_events
                if event.get("event_type") == "we_died"
            )
            wait_sec = 0.35 if self._pending_has_death_anchor(self._pending_events) else 0.25
            return now - oldest >= wait_sec

        # Одиночный killfeed-фраг больше не держим в буфере: говорим сразу,
        # а последующий trade_kill перебивает предыдущую реплику.
        if event_types & {"player_killed", "round_winning_kill"}:
            oldest = min(
                self._pending_added_monotonic.get(_event_key(event), now)
                for event in self._pending_events
            )
            return now - oldest >= self._single_kill_wait_sec()

        return True

    def _pop_pending(self) -> list[dict]:
        batch = self._pending_events[:6]
        event_types = {str(event.get("event_type", "")) for event in batch}
        round_result = self._build_round_result_event(batch)
        if round_result:
            batch = [round_result]
        elif "round_winning_kill" in event_types:
            batch = [
                event for event in batch
                if event.get("event_type") == "round_winning_kill"
            ][:1]
        elif "trade_kill" in event_types:
            batch = [
                event for event in batch
                if event.get("event_type") not in {"player_killed", "round_winning_kill", "we_died"}
            ]
        elif event_types & {"we_died"}:
            batch = [
                event for event in batch
                if event.get("event_type") == "we_died"
                or (
                    event.get("event_type") == "player_killed"
                    and _kill_sides_reliable(event)
                    and not (event.get("details") or {}).get("screen_we_died")
                )
            ]
        elif event_types & {"player_killed", "round_winning_kill", "multi_kill"}:
            batch = [
                event for event in batch
                if event.get("event_type") in {"player_killed", "round_winning_kill", "multi_kill"}
            ]
        general_trade = self._build_general_trade_event(batch)
        if general_trade:
            batch = [general_trade]
        pov_trade = self._build_pov_trade_event(batch)
        if pov_trade:
            batch = [pov_trade]
        self._pending_events = []
        self._pending_keys = set()
        self._pending_added_monotonic = {}
        return batch

    def _build_round_result_event(self, events: list[dict]) -> dict | None:
        confirmed = [
            event for event in events
            if event.get("event_type") == "round_winning_kill"
            and (event.get("details") or {}).get("round_result_confirmed")
        ]
        if confirmed:
            result = max(confirmed, key=_event_time)
            self._enter_round_end_lock(_event_time(result))
            return result

        # В прошлой версии late kill/trade после round_end_after_sec превращался
        # в "round_winning_kill". На реальном 5-минутном прогоне это давало
        # ложные "раунд проигран", когда POV просто умер или случился размен.
        # Пока нет HUD/banner-подтверждения конца раунда, не объявляем результат.
        return None

    def _normalize_detector_event(self, event: dict) -> dict | None:
        """Нормализует detector-событие без догадки о результате раунда."""
        if not self._config:
            return event
        event = dict(event)
        details = dict(event.get("details") or {})
        event["details"] = details

        # ── Итерация 4: SIDE LOCK ────────────────────────────────────────────
        # Если сторона зафиксирована, а в сыром событии пришла другая —
        # сохраняем сырое значение в raw_player_side, но для комментария
        # используем locked (allegiance не должна «плавать»).
        if self._side_lock and self._locked_player_side:
            raw_side = details.get("player_side")
            if raw_side and raw_side != self._locked_player_side:
                details["raw_player_side"] = raw_side
            details["player_side"] = self._locked_player_side

        # Итог раунда без HUD-подтверждения не объявляем: неподтверждённый
        # round_winning_kill понижается до обычного player_killed. Фикс
        # ложных «проиграли раунд» (оценки 12.06, сессия 22:04 id=5).
        if (
            event.get("event_type") == "round_winning_kill"
            and not details.get("round_result_confirmed")
        ):
            event["event_type"] = "player_killed"
            details["round_end_candidate"] = True

        if event.get("event_type") == "player_killed" and details.get("source") == "killfeed":
            self._killfeed_kills_seen += 1
            if self._round_end_locked():
                logger.info("killfeed-фраг после конца раунда пропущен: %s", details)
                return None
            details["killfeed_kills_seen"] = self._killfeed_kills_seen
        return event

    def _apply_trade_context(self, events: list[dict]) -> list[dict]:
        """Сохраняет недавний контекст киллов/смертей без преждевременной склейки."""
        if not events:
            return events

        now_events: list[dict] = []
        for raw_event in events:
            event = dict(raw_event)
            if event.get("event_type") == "we_died":
                death_trade = self._build_recent_death_trade_event(event)
                if death_trade:
                    now_events.append(death_trade)
                    continue
                if self._is_duplicate_we_died(event):
                    logger.info("we_died пропущен как дубль killfeed-смерти")
                    continue
            trade_event = self._build_recent_trade_event(event)
            now_events.append(trade_event or event)

        for event in now_events:
            if event.get("event_type") == "we_died":
                self._recent_we_died_events.append(event)
            if event.get("event_type") == "player_disappeared":
                self._recent_disappeared_events.append(event)
            if event.get("event_type") in {"player_killed", "round_winning_kill", "trade_kill"}:
                self._recent_kill_events.append(event)

        cutoff = max([_event_time(event) for event in now_events] + [0.0]) - 8.0
        self._recent_kill_events = [event for event in self._recent_kill_events if _event_time(event) >= cutoff]
        self._recent_we_died_events = [event for event in self._recent_we_died_events if _event_time(event) >= cutoff]
        self._recent_disappeared_events = [event for event in self._recent_disappeared_events if _event_time(event) >= cutoff]
        return now_events

    def _apply_incident_context(self, events: list[dict], scene: dict) -> list[dict]:
        """Итерация 6: превращает сырые события в осмысленные incidents.
        • our POV-фраг (по экрану) → pov_confirmed_kill (раньше пропускался);
        • we_died → possible_trade / contact_then_death / pov_confirmed_death.
        Прочие события не трогаем."""
        if not self._demo_safe or not events:
            return events
        now = time.monotonic()
        side = self._effective_player_side()
        self._incident.locked_player_side = side
        out: list[dict] = []
        for ev in events:
            et = str(ev.get("event_type") or "")
            if et == "player_killed":
                self._incident.observe_kill(ev)
                inc = self._incident.kill_incident(ev)
                if inc:
                    d = dict(ev.get("details") or {})
                    d.update({
                        "confidence": inc["confidence"],
                        "incident": True,
                        "zone": inc.get("zone", ""),
                        "from_event": "player_killed",
                    })
                    out.append({
                        "timestamp": _event_time(ev),
                        "event_type": "pov_confirmed_kill",
                        "details": d,
                    })
                    continue
            elif et == "we_died":
                had_contact = bool(
                    self._last_contact_monotonic
                    and now - self._last_contact_monotonic <= DEATH_IN_COMBAT_WINDOW_SEC
                )
                had_movement = bool(
                    self._last_movement_monotonic
                    and now - self._last_movement_monotonic <= 6.0
                )
                zone = (self._last_good_position or {}).get("zone", "") if self._position_is_fresh(now) else ""
                inc = self._incident.death_incident(
                    ev, had_contact=had_contact, had_movement=had_movement, zone=zone,
                )
                d = dict(ev.get("details") or {})
                d.update({
                    "confidence": inc.get("confidence"),
                    "possible_trade": inc.get("possible_trade", False),
                    "after_movement": inc.get("after_movement", False),
                    "after_contact": had_contact,
                    "zone": inc.get("zone", ""),
                    "incident": True,
                    "from_event": "we_died",
                })
                out.append({
                    "timestamp": _event_time(ev),
                    "event_type": inc["incident_type"],
                    "details": d,
                })
                continue
            out.append(ev)
        return out

    def _build_recent_death_trade_event(self, event: dict) -> dict | None:
        """Склеивает 'наш фраг -> POV умер' в размен, даже если второй killfeed не распознан."""
        # Итерация 3: в demo-safe не склеиваем размен вообще — пусть we_died
        # озвучивается как честная смерть (death-in-combat), без выдумки размена.
        if self._demo_safe:
            return None
        if not self._config or event.get("event_type") != "we_died":
            return None
        death_ts = _event_time(event)
        if death_ts <= 0:
            return None
        player_side = self._config.player_side
        max_gap = _trade_gap_limit(self._config, 3.0)
        candidates = []
        for recent in self._killfeed_kill_events(self._recent_kill_events + self._pending_events):
            if recent.get("event_type") != "player_killed":
                continue
            details = recent.get("details") or {}
            if details.get("killer_side") != player_side:
                continue
            # Итерация 2: в demo-safe НЕ склеиваем размен, если дружеский фраг
            # был только в killfeed (ненадёжно). Тогда we_died озвучивается как
            # честная смерть нашего игрока, без выдумки «первый фраг наш».
            if self._demo_safe and _event_viewpoint(recent) not in {
                "pov_visible_kill", "pov_visible_death", "screen_contact"
            }:
                continue
            gap = death_ts - _event_time(recent)
            if gap < 0.45:
                continue
            if not _kill_sides_reliable(recent) and gap < 0.9:
                continue
            if 0 <= gap <= max_gap:
                candidates.append((gap, recent))
        if not candidates:
            return None
        _, first = min(candidates, key=lambda item: item[0])
        first_details = first.get("details") or {}
        first_ts = _event_time(first)
        return {
            "timestamp": round(death_ts, 3),
            "event_type": "trade_kill",
            "details": {
                "source": "pov_death",
                "viewpoint": "pov_visible_trade",
                "pov_visible": True,
                "first_viewpoint": _event_viewpoint(first),
                "second_viewpoint": "pov_visible_death",
                "player_side": player_side,
                "trade_reason": "friendly_frag_then_pov_death",
                "trade_order": "frag_then_death",
                "first_killer_side": first_details.get("killer_side"),
                "first_victim_side": first_details.get("victim_side"),
                "second_killer_side": "T" if player_side == "CT" else "CT",
                "second_victim_side": player_side,
                "first_frame_id": first_details.get("frame_id"),
                "second_frame_id": (event.get("details") or {}).get("frame_id"),
                "first_ts": round(first_ts, 3),
                "second_ts": round(death_ts, 3),
                "trade_gap_sec": round(death_ts - first_ts, 2),
                "player_zone": first_details.get("player_zone") or "",
            },
        }

    def _is_duplicate_we_died(self, event: dict) -> bool:
        if not self._config:
            return False
        death_ts = _event_time(event)
        if death_ts <= 0:
            return False
        player_side = self._config.player_side
        nearby_kills = self._killfeed_kill_events(self._recent_kill_events + self._pending_events)
        for kill in nearby_kills:
            kill_ts = _event_time(kill)
            details = kill.get("details") or {}
            victim = details.get("victim_side")
            killer = details.get("killer_side")
            if kill_ts <= 0 or abs(death_ts - kill_ts) > 1.25:
                continue
            if not _kill_sides_reliable(kill):
                continue
            if victim == player_side or (killer and killer != player_side):
                return True
        return False

    def _refresh_pending_trade_context(self) -> None:
        """Пока только держит pending-список упорядоченным."""
        if self._pending_events:
            self._pending_events = sort_events_by_importance(self._pending_events)[0:6]

    def _filter_commentable(self, events: list[dict]) -> list[dict]:
        """Убирает слабые события, если рядом есть более важные."""
        if not events:
            return []
        # Smoke/molly, помеченные spatial-debounce как дубль рядом, не озвучиваем
        # (они остаются в session JSON через _append_event, но не идут в комментарий).
        events = [
            e for e in events
            if not (e.get("details") or {}).get("deduped_by_spatial_debounce")
        ]
        if not events:
            return []
        kill_types = {
            "player_killed",
            "round_winning_kill",
            "trade_kill",
            "multi_kill",
            "we_died",
        }
        fight_start_types = {"engagement", "ongoing_fight"}
        utility_types = {"smoke_deployed", "molly_deployed"}
        if any(e.get("event_type") in kill_types for e in events):
            return [e for e in events if e.get("event_type") in kill_types]
        if any(e.get("event_type") in fight_start_types for e in events):
            return [e for e in events if e.get("event_type") in fight_start_types]
        if any(e.get("event_type") in utility_types for e in events):
            return [e for e in events if e.get("event_type") in utility_types]
        if time.monotonic() - self._last_high_impact_monotonic < 3.0:
            return []
        return events

    def _collect_scene_events(self, scene: dict) -> list[dict]:
        """Если YOLO стабильно видит врага, создаём событие saw_enemy."""
        if not self._config:
            return []
        now = time.monotonic()
        scene_ts = float(scene.get("timestamp") or self._session_sec())
        player_side = self._config.player_side
        enemy_count = int(scene.get("t_count", 0) if player_side == "CT" else scene.get("ct_count", 0))
        ally_count = int(scene.get("ct_count", 0) if player_side == "CT" else scene.get("t_count", 0))
        if enemy_count <= 0:
            return []
        if now - self._last_high_impact_monotonic < 3.0:
            return []
        if now - self._last_enemy_event_monotonic < self._config.enemy_event_interval:
            return []
        self._last_enemy_event_monotonic = now
        return [{
            "timestamp": scene_ts,
            "event_type": "saw_enemy",
            "details": {
                "enemy_count": enemy_count,
                "ally_count": ally_count,
                "player_side": player_side,
                "source": "scene_counts",
            },
        }]

    def _covered_by_recent_fight_start(self, events: list[dict]) -> bool:
        if self._last_fight_start_source_ts <= 0:
            return False
        kill_events = [
            event for event in events
            if event.get("event_type") == "player_killed"
            and _event_viewpoint(event) in {"pov_visible_kill", "pov_visible_death", "screen_contact"}
        ]
        if not kill_events:
            return False
        event_ts = max(_event_time(event) for event in kill_events)
        gap = event_ts - self._last_fight_start_source_ts
        return 0 <= gap <= FIGHT_START_KILL_FOLLOWUP_SUPPRESS_SEC

    def _stale_killfeed_followup(self, events: list[dict]) -> bool:
        killfeed_only = [
            event for event in events
            if event.get("event_type") == "player_killed"
            and _event_viewpoint(event) == "killfeed_only"
        ]
        if not killfeed_only:
            return False
        current_ts = max(_event_time(event) for event in killfeed_only)
        for recent in self._recent_kill_events:
            if recent in events or recent.get("event_type") != "player_killed":
                continue
            if _event_viewpoint(recent) not in {"pov_visible_kill", "pov_visible_death", "screen_contact"}:
                continue
            gap = current_ts - _event_time(recent)
            if 0 < gap <= KILLFEED_ONLY_AFTER_VISIBLE_QUIET_SEC:
                return True
        return False

    # Причины заглушки, специфичные для demo-safe. В отличие от обычных silent
    # drop'ов, такие события ОСТАЮТСЯ в session JSON с указанной причиной
    # (требование ТЗ: muted/skipped всё равно логируем).
    DEMO_SAFE_MUTE_REASONS = {
        "killfeed_only_unreliable",
        "kill_low_confidence",
        "trade_low_confidence",
        "engagement_low_confidence",
        "engagement_cooldown",
        "duplicate_death_comment",
        "round_winning_kill_unconfirmed",
        "player_disappeared_demo_safe",
    }

    def _demo_safe_gate(
        self,
        events: list[dict],
        event_types: set[str],
        base_decision: dict,
        now: float,
    ) -> dict | None:
        """
        Demo-safe политика молчания. Возвращает заглушённое решение, если
        событие небезопасно озвучивать, иначе None (обычная обработка).
        Итерация 2: строже kill/engagement/trade + дедуп смерти.
        """
        def _mute(reason: str) -> dict:
            decision = dict(base_decision)
            decision.update({
                "priority": "low",
                "emotion": "info",
                "interrupt": False,
                "voice_allowed": False,
                "skip_reason": reason,
                "reason": reason,
                "demo_safe_muted": True,
            })
            return decision

        # 1. player_disappeared не озвучиваем (часто это просто уход из кадра).
        if event_types and event_types <= {"player_disappeared"}:
            return _mute("player_disappeared_demo_safe")

        # 2. Дедуп смерти: одну смерть не комментируем дважды (we_died vs
        #    player_killed pov_visible_death) в окне 3 c.
        death_like = (
            bool(event_types & ({"we_died"} | INCIDENT_DEATH_TYPES))
            or any(
                e.get("event_type") == "player_killed"
                and _event_viewpoint(e) == "pov_visible_death"
                for e in events
            )
        )
        if should_skip_duplicate_death(death_like, now, self._last_death_voiced_monotonic):
            return _mute("duplicate_death_comment")

        # 3. trade_kill — только надёжный (оба компонента не killfeed_only,
        #    направление известно, gap<=3). Иначе молчим.
        trade_events = [e for e in events if e.get("event_type") == "trade_kill"]
        if trade_events and not all(trade_event_demo_safe_ok(e) for e in trade_events):
            return _mute("trade_low_confidence")

        # 4. engagement — строгие пороги + кулдауны (контакт ≠ убийство).
        engage_events = [
            e for e in events if e.get("event_type") in {"engagement", "ongoing_fight"}
        ]
        if engage_events and not (event_types - {"engagement", "ongoing_fight"}):
            if not any(engagement_demo_safe_ok(e) for e in engage_events):
                return _mute("engagement_low_confidence")
            # Кулдаун: не чаще раза в 6 c и не сразу после боя (2 c).
            if (
                self._last_engagement_voiced_monotonic
                and now - self._last_engagement_voiced_monotonic < ENGAGEMENT_VOICE_COOLDOWN_SEC
            ):
                return _mute("engagement_cooldown")
            if (
                self._last_combat_event_monotonic
                and now - self._last_combat_event_monotonic < ENGAGEMENT_AFTER_COMBAT_QUIET_SEC
            ):
                return _mute("engagement_cooldown")

        # 5. player_killed — строгая проверка уверенности/подтверждения.
        kill_events = [e for e in events if e.get("event_type") == "player_killed"]
        if kill_events and not (
            event_types
            & {"trade_kill", "we_died", "round_winning_kill", "multi_kill"}
        ):
            if all(is_killfeed_only_unreliable(e) for e in kill_events):
                return _mute("killfeed_only_unreliable")
            # Хоть один kill не проходит строгий порог → молчим (молчать лучше).
            if not all(player_killed_demo_safe_ok(e) for e in kill_events):
                return _mute("kill_low_confidence")

        return None

    def _director_decision(self, events: list[dict], kind: str, now: float) -> dict:
        event_types = {str(event.get("event_type", "")) for event in events}
        # Защита: round_winning_kill без подтверждения итога не получает
        # critical-приоритет «round_result» — обрабатывается как обычный фраг.
        if "round_winning_kill" in event_types:
            confirmed = all(
                (event.get("details") or {}).get("round_result_confirmed")
                for event in events
                if event.get("event_type") == "round_winning_kill"
            )
            if not confirmed:
                event_types = (event_types - {"round_winning_kill"}) | {"player_killed"}
        viewpoint = _comment_viewpoint(events)
        age_since_comment = now - self._last_comment_monotonic if self._last_comment_monotonic else 999.0
        age_since_high = now - self._last_high_impact_monotonic if self._last_high_impact_monotonic else 999.0

        decision = {
            "priority": "low",
            "emotion": "neutral",
            "interrupt": False,
            "voice_allowed": True,
            "skip_reason": None,
            "reason": "default",
            "speech_speed": _speech_speed(events, kind),
        }

        # ── Demo-safe гейт: «лучше промолчать, чем ошибиться» ────────────────
        # Применяется ДО обычных веток. Возвращает заглушённое решение
        # (voice_allowed=False + skip_reason), но событие всё равно попадёт
        # в session JSON (см. _comment: demo-safe причины не дропаются молча).
        if self._demo_safe:
            muted = self._demo_safe_gate(events, event_types, decision, now)
            if muted is not None:
                return muted

        if "round_winning_kill" in event_types:
            decision.update({
                "priority": "critical",
                "emotion": "triumph" if viewpoint != "pov_visible_death" else "drama",
                "interrupt": True,
                "reason": "round_result",
                "speech_speed": max(decision["speech_speed"], 1.42),
            })
            return decision

        # Итерация 8: итог раунда (баннер/счёт) — критический приоритет, перебивает.
        if "round_outcome" in event_types:
            res = str((events[0].get("details") or {}).get("result") or "")
            decision.update({
                "priority": "critical",
                "emotion": "triumph" if res == "win" else "drama",
                "interrupt": True,
                "reason": "round_outcome",
                "speech_speed": max(decision["speech_speed"], 1.4),
            })
            return decision

        if "trade_kill" in event_types:
            decision.update({
                "priority": "high",
                "emotion": "hype" if viewpoint.startswith("pov_visible") else "tempo",
                "interrupt": True,
                "reason": "trade",
                "speech_speed": max(decision["speech_speed"], 1.38),
            })
            return decision

        # ── Итерация 6: incident-события — высокий приоритет, по делу ────────
        if "pov_confirmed_kill" in event_types:
            decision.update({
                "priority": "high", "emotion": "hype", "interrupt": True,
                "reason": "pov_confirmed_kill",
                "speech_speed": max(decision["speech_speed"], 1.36),
            })
            return decision
        if "possible_trade" in event_types:
            decision.update({
                "priority": "high", "emotion": "tempo", "interrupt": True,
                "reason": "possible_trade",
                "speech_speed": max(decision["speech_speed"], 1.34),
            })
            return decision
        if event_types & {"we_died", "contact_then_death", "pov_confirmed_death"}:
            decision.update({
                "priority": "high",
                "emotion": "danger",
                "interrupt": True,
                "reason": "pov_death",
                "speech_speed": max(decision["speech_speed"], 1.3),
            })
            return decision

        if event_types & {"engagement", "ongoing_fight"}:
            source = str((events[0].get("details") or {}).get("source") or "")
            decision.update({
                "priority": "high",
                "emotion": "alert",
                "interrupt": True,
                "reason": "fight_start" if source == "pov_contact_start" else "engagement",
                "speech_speed": max(decision["speech_speed"], 1.36),
            })
            return decision

        # Уровень разговорчивости. Чем выше — тем больше player_killed озвучивается.
        # Старое поведение соответствует "minimal".
        verbosity = getattr(self._config, "tts_verbosity", "balanced") if self._config else "balanced"
        verbosity_rank = {"minimal": 0, "balanced": 1, "chatty": 2, "max": 3}.get(verbosity, 1)

        if "player_killed" in event_types:
            # При chatty/max снимаем подавление "сразу после fight_start" — иначе
            # 6 из 7 фрагов в напряжённом раунде уйдут в тишину.
            if verbosity_rank < 2 and self._covered_by_recent_fight_start(events):
                decision.update({
                    "priority": "medium",
                    "emotion": "info",
                    "interrupt": False,
                    "voice_allowed": False,
                    "skip_reason": "covered_by_fight_start",
                    "reason": "kill_after_fight_start",
                })
                return decision
            if viewpoint == "pov_visible_kill":
                decision.update({
                    "priority": "high",
                    "emotion": "hype",
                    "interrupt": True,
                    "reason": "visible_frag",
                    "speech_speed": max(decision["speech_speed"], 1.36),
                })
            elif viewpoint == "pov_visible_death":
                decision.update({
                    "priority": "high",
                    "emotion": "danger",
                    "interrupt": True,
                    "reason": "visible_death",
                    "speech_speed": max(decision["speech_speed"], 1.34),
                })
            elif viewpoint == "killfeed_only":
                # Чем выше verbosity — тем чаще озвучиваем фраги "вне POV".
                #   minimal/balanced — подавляем (как раньше).
                #   chatty — озвучивает ТОЛЬКО фраги с надёжной стороной;
                #            «чей-то фраг где-то» молчит (оценка 13.06:
                #            «информация только в килфиде — не важно» ×5).
                #   max    — озвучивает и нейтральные (шаблоном).
                sides_known = all(
                    _kill_sides_reliable(event)
                    for event in events
                    if event.get("event_type") == "player_killed"
                )
                if verbosity_rank == 2 and not sides_known:
                    decision.update({
                        "priority": "low",
                        "emotion": "info",
                        "interrupt": False,
                        "reason": "killfeed_only_unreliable",
                    })
                    decision["voice_allowed"] = False
                    decision["skip_reason"] = "killfeed_only_unreliable"
                    return decision
                if verbosity_rank >= 2:
                    decision.update({
                        "priority": "medium",
                        "emotion": "info",
                        "interrupt": False,
                        "reason": "killfeed_only_chatty",
                        "speech_speed": max(decision["speech_speed"], 1.18),
                    })
                    if verbosity_rank < 3 and self._stale_killfeed_followup(events):
                        decision["voice_allowed"] = False
                        decision["skip_reason"] = "covered_by_recent_visible_kill"
                    elif verbosity_rank < 3 and age_since_high < 0.6:
                        decision["voice_allowed"] = False
                        decision["skip_reason"] = "director_after_high_impact"
                    elif age_since_comment < 0.35:
                        # Совсем впритык — даже max не должен говорить два слова
                        # одновременно (TTS физически не успеет).
                        decision["voice_allowed"] = False
                        decision["skip_reason"] = "director_min_spacing"
                else:
                    decision.update({
                        "priority": "low",
                        "emotion": "info",
                        "interrupt": False,
                        "reason": "killfeed_only",
                        "speech_speed": max(decision["speech_speed"], 1.16),
                    })
                    decision["voice_allowed"] = False
                    decision["skip_reason"] = "killfeed_only_evidence_only"
                    if self._stale_killfeed_followup(events):
                        decision["voice_allowed"] = False
                        decision["skip_reason"] = "covered_by_recent_visible_kill"
                    elif age_since_high < 0.8:
                        decision["voice_allowed"] = False
                        decision["skip_reason"] = "director_after_high_impact"
                    elif age_since_comment < 0.8:
                        decision["voice_allowed"] = False
                        decision["skip_reason"] = "director_low_priority_spacing"
            else:
                decision.update({
                    "priority": "high",
                    "emotion": "tempo",
                    "interrupt": True,
                    "reason": "killfeed_with_screen_context",
                    "speech_speed": max(decision["speech_speed"], 1.3),
                })
            return decision

        if event_types & {"smoke_deployed", "molly_deployed"}:
            decision.update({
                "priority": "medium",
                "emotion": "tactical",
                "interrupt": False,
                "reason": "utility",
            })
            return decision

        if kind == "filler":
            decision.update({
                "priority": "background",
                "emotion": "calm",
                "interrupt": False,
                "reason": "filler",
            })
        return decision

    def _submit_comment(self, events: list[dict], scene: dict, kind: str) -> None:
        """Ставит генерацию комментария в отдельный поток, не блокируя capture loop."""
        executor = self._comment_executor
        if not executor:
            self._comment(events, scene, kind)
            return

        event_types = {str(event.get("event_type", "")) for event in events}
        supersedes_previous = bool(
            event_types & {"trade_kill", "we_died", "round_winning_kill", "multi_kill"}
        )

        with self._lock:
            self._comment_seq += 1
            seq = self._comment_seq
            if supersedes_previous:
                self._comment_epoch += 1
            epoch = self._comment_epoch
            submit_mono = time.monotonic()
            self._last_comment_submit_monotonic = submit_mono
            self._submit_monotonic[seq] = submit_mono
            # Не даём словарю расти бесконечно.
            if len(self._submit_monotonic) > 200:
                for old in sorted(self._submit_monotonic)[:-100]:
                    self._submit_monotonic.pop(old, None)

        events_copy = _json_safe(events)
        scene_copy = _json_safe(scene)
        executor.submit(self._comment_worker, seq, epoch, events_copy, scene_copy, kind)

    def _comment_worker(
        self,
        seq: int,
        epoch: int,
        events: list[dict],
        scene: dict,
        kind: str,
    ) -> None:
        try:
            self._comment(events, scene, kind, seq=seq, epoch=epoch)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Comment worker error")
            with self._lock:
                self._errors.append(str(exc))
                self._errors = self._errors[-50:]

    def _generate_llm_comment(self, system: str, user: str) -> tuple[str, float]:
        """Генерирует первый готовый live-кусок через streaming."""
        assert self._llm is not None
        t0 = time.monotonic()
        buffer = ""
        try:
            for token in self._llm.stream_tokens(system, user):
                if not token:
                    continue
                buffer += token
                compact = " ".join(buffer.split()).strip()
                word_count = len(re.findall(r"\w+", compact, flags=re.UNICODE))
                ended = bool(compact and compact[-1] in ".!?")
                # Для Silero нам всё равно нужен фраг текста целиком, но ждать
                # финальные 1-2 секунды полной генерации не обязательно.
                if word_count >= 10 and (ended or len(compact) >= 125):
                    break
                if len(compact) >= 180:
                    break
            text = " ".join(buffer.split()).strip()
            if not text:
                text = self._llm.generate(system, user)
            elif text[-1] not in ".!?":
                text += "!"
        finally:
            llm_ms = (time.monotonic() - t0) * 1000
        return text, llm_ms

    def _record_skipped_event(
        self,
        events: list[dict],
        kind: str,
        director: dict,
        *,
        detected_at: float | None = None,
        comment_created_at: float | None = None,
        queue_wait_ms: float | None = None,
        reason: str | None = None,
    ) -> None:
        """Регистрирует demo-safe заглушённое событие БЕЗ человекочитаемого
        текста — отдельно от comments, чтобы пользователь не оценивал его как
        реальную реплику (итерация 2, задача 1)."""
        reason = reason or director.get("skip_reason") or director.get("reason") or "muted"
        src_times = [_event_time(e) for e in events if _event_time(e) > 0]
        record = {
            "id": f"s{len(self._skipped_events) + 1}",
            "at": self._session_sec(),
            "source_at": round(max(src_times), 2) if src_times else None,
            "kind": "skipped_event",
            "text": None,
            "events": [e.get("event_type", "") for e in events],
            "viewpoint": _comment_viewpoint(events),
            "skip_reason": reason,
            "mute_reason": reason,
            "drop_reason": reason,
            "tts_skipped": reason,
            "tts": False,
            "was_dropped": True,
            "demo_safe": True,
            "director": {
                "priority": director.get("priority"),
                "reason": director.get("reason"),
            },
            "detected_at": detected_at,
            "comment_created_at": comment_created_at,
            "queue_wait_ms": queue_wait_ms,
            "created_at": _now_iso(),
        }
        with self._lock:
            self._skipped_events.append(record)
            self._skipped_events = self._skipped_events[-300:]
            self._save_session()
        logger.info("skipped_event [%s] reason=%s", ", ".join(record["events"]), reason)

    def _comment(
        self,
        events: list[dict],
        scene: dict,
        kind: str,
        *,
        seq: int = 0,
        epoch: int = 0,
    ) -> None:
        assert self._config is not None
        t0 = time.monotonic()
        llm_ms = 0.0
        # ── Latency tracking (задача 7) ──────────────────────────────────────
        # Единый монотонный клок: миллисекунды от старта сессии.
        comment_created_at = self._session_ms(t0)
        submit_mono = self._submit_monotonic.pop(seq, t0) if seq else t0
        detected_at = self._session_ms(submit_mono)
        queue_wait_ms = round(max(0.0, comment_created_at - detected_at), 1)
        llm_start_at: float | None = None
        llm_end_at: float | None = None

        # ── Семантический дедуп: тот же смысл не озвучиваем повторно ──
        # Фикс заметок «уже прокомментировали» (один фраг приходит дважды:
        # killfeed-строка + we_died или повторная строка ленты).
        if kind == "event":
            sem_key = _semantic_comment_key(events)
            if sem_key:
                src_ts = max(
                    [_event_time(event) for event in events if _event_time(event) > 0]
                    or [0.0]
                )
                last_ts = self._recent_semantic_keys.get(sem_key)
                if (
                    last_ts is not None
                    and 0 <= src_ts - last_ts <= SEMANTIC_DEDUP_WINDOW_SEC
                ):
                    logger.info("Семантический дубль (%s) — комментарий пропущен", sem_key)
                    return
                if src_ts > 0:
                    self._recent_semantic_keys[sem_key] = src_ts

        # ── Итерация 2: ранний demo-safe отсев ───────────────────────────────
        # Если событие заглушено demo-safe гейтом — НЕ генерируем текст и НЕ
        # создаём карточку-комментарий. Кладём в skipped_events (без текста),
        # чтобы пользователь оценивал только реально озвученные реплики.
        if self._demo_safe and kind == "event":
            early = self._director_decision(events, kind, time.monotonic())
            if not early.get("voice_allowed", True):
                self._record_skipped_event(
                    events, kind, early,
                    detected_at=detected_at,
                    comment_created_at=comment_created_at,
                    queue_wait_ms=queue_wait_ms,
                )
                return

        use_template = (
            self._config.llm_mode == "template"
            or kind == "filler"
            or (kind == "event" and self._config.fast_event_templates)
        )
        # killfeed-фраг без надёжной стороны: LLM нечего добавить к факту
        # «где-то прошёл фраг» — мгновенный нейтральный шаблон вместо 2-3 с
        # генерации (фикс класса «ждём подтверждения», ~25% wrong 12.06).
        if not use_template and kind == "event" and events:
            only_unreliable_killfeed = all(
                event.get("event_type") == "player_killed"
                and _event_viewpoint(event) == "killfeed_only"
                and not _kill_sides_reliable(event)
                for event in events
            )
            if only_unreliable_killfeed:
                use_template = True
        tactical_context = None
        if use_template and self._demo_safe and kind == "event":
            # Живые demo-safe шаблоны: болеем за команду, с конкретикой по зоне.
            recent_texts = [c.get("text", "") for c in self._comments[-6:]]
            # Итерация 7: incident-событие ВСЕГДА становится primary (перебивает
            # engagement/saw_enemy/movement), иначе possible_trade звучал как контакт.
            primary = (
                self._find_primary_incident(events)
                or (sort_events_by_importance(events)[0] if events else {"event_type": "scene_calm", "details": {}})
            )
            player_side = scene.get("player_side") if isinstance(scene, dict) else None
            # tactical_context: зона из last_good_position + признак недавнего контакта.
            tactical_context = self._tactical_context(time.monotonic())
            # Итерация 7: наличие incident в ЛЮБОМ месте batch принудительно
            # выставляет правильный context (даже если primary почему-то не incident).
            incident_ev = self._find_primary_incident(events)
            if incident_ev is not None:
                inc_d = incident_ev.get("details") if isinstance(incident_ev.get("details"), dict) else {}
                inc_type = str(incident_ev.get("event_type") or "")
                tactical_context["incident_type"] = inc_type
                if inc_d.get("confidence"):
                    tactical_context["confidence"] = inc_d.get("confidence")
                if inc_type == "possible_trade":
                    tactical_context["possible_trade"] = True
                elif inc_type == "pov_confirmed_kill":
                    tactical_context["pov_visible"] = True
                elif inc_type == "contact_then_death":
                    tactical_context["after_contact"] = True
                if inc_d.get("after_movement"):
                    tactical_context["after_movement"] = True
                if inc_d.get("zone"):
                    tactical_context["zone"] = inc_d.get("zone")
            # death-in-combat: смерть рядом с недавним контактом → «в замесе».
            if "we_died" in {e.get("event_type") for e in events}:
                tactical_context["after_contact"] = bool(
                    self._last_contact_monotonic
                    and (time.monotonic() - self._last_contact_monotonic) <= DEATH_IN_COMBAT_WINDOW_SEC
                )
                # possible_trade: рядом со смертью был фраг (не утверждаем жёстко).
                tactical_context["possible_trade"] = bool(
                    self._broadcast.possible_trade_for_death(time.monotonic())
                )
                # Зона смерти: используем последнюю известную (black screen зону не даёт).
                if not tactical_context.get("zone"):
                    tactical_context["zone"] = (self._last_good_position or {}).get("zone", "")
            # ── Итерация 7: unsafe-зоны не озвучиваем (radar_fixed=false и т.п.) ──
            if not self._zone_voice_allowed(self._last_good_position):
                tactical_context["zone"] = ""
                tactical_context["prev_zone"] = ""
            text = demo_safe_template(
                primary, player_side, recent_texts=recent_texts,
                in_combat=bool(tactical_context.get("after_contact")),
                context=tactical_context,
            )
        elif use_template:
            recent_texts = [c.get("text", "") for c in self._comments[-6:]]
            text = _template_comment(
                events,
                scene,
                comment_index=len(self._comments),
                recent_texts=recent_texts,
            )
        else:
            assert self._llm is not None
            system = get_rotated_system_prompt(len(self._comments)) if len(self._comments) else SYSTEM_PROMPT
            game_state = scene.get("game_state") if isinstance(scene.get("game_state"), dict) else None
            recent_texts = [c.get("text", "") for c in self._comments[-6:]]
            user = build_commentary_prompt(
                events,
                scene,
                game_state=game_state,
                recent_comments=recent_texts,
                use_hype_phrase=False,
            )
            try:
                llm_start_at = self._session_ms()
                text, llm_ms = self._generate_llm_comment(system, user)
                llm_end_at = self._session_ms()
            except Exception as exc:
                llm_end_at = self._session_ms()
                logger.warning("LLM недоступен, fallback на шаблон: %s", exc)
                recent_texts = [c.get("text", "") for c in self._comments[-6:]]
                text = _template_comment(
                    events,
                    scene,
                    comment_index=len(self._comments),
                    recent_texts=recent_texts,
                )

        text = _trim_comment(text)
        if not text:
            text = _template_comment([{"event_type": "scene_calm", "details": {}}], scene)
        # ── Итерация 8: санитайзер (особенно для свободного LLM/DeepSeek) ────
        # «кто кого / фраг прошёл / замес», зона при radar_fixed=false, win/loss
        # без round_outcome → заменяем безопасным demo-safe шаблоном.
        if kind == "event" and text:
            zone_ok = self._zone_voice_allowed(self._last_good_position)
            round_present = "round_outcome" in {e.get("event_type") for e in events}
            if sanitize_comment_text(text, zone_voice_allowed=zone_ok,
                                     round_outcome_present=round_present) is None:
                logger.info("Санитайзер: реплика LLM заменена шаблоном ('%s')", text)
                recent_texts = [c.get("text", "") for c in self._comments[-6:]]
                primary = sort_events_by_importance(events)[0] if events else {"event_type": "scene_calm", "details": {}}
                ps = scene.get("player_side") if isinstance(scene, dict) else None
                text = _trim_comment(demo_safe_template(primary, ps, recent_texts=recent_texts))
                if not text:
                    text = _template_comment([{"event_type": "scene_calm", "details": {}}], scene)
        # ── Защита от мета-утечек: кастер не говорит про киллфид/подтверждение.
        if kind == "event" and text and META_LEAK_RE.search(text):
            logger.info("Мета-утечка в реплике ('%s') — заменяю шаблоном", text)
            recent_texts = [c.get("text", "") for c in self._comments[-6:]]
            text = _trim_comment(_template_comment(
                events,
                scene,
                comment_index=len(self._comments),
                recent_texts=recent_texts,
            ))
            if not text:
                text = _template_comment([{"event_type": "scene_calm", "details": {}}], scene)
        # ── Итерация 2: demo-safe запрет техничных слов (POV/killfeed/«в кадре»…)
        # Применяется и к LLM-выходу (если DeepSeek включён вручную в demo-safe).
        if self._demo_safe and kind == "event" and contains_banned_phrase(text):
            logger.info("Техничная фраза в demo-safe ('%s') — заменяю живым шаблоном", text)
            recent_texts = [c.get("text", "") for c in self._comments[-6:]]
            primary = sort_events_by_importance(events)[0] if events else {"event_type": "scene_calm", "details": {}}
            player_side = scene.get("player_side") if isinstance(scene, dict) else None
            text = _trim_comment(demo_safe_template(primary, player_side, recent_texts=recent_texts))
        now = time.monotonic()
        event_types = {str(event.get("event_type", "")) for event in events}
        # ── Итерация 5: анти-повтор (точный текст 45 c + кулдаун категории) ───
        # death — без кулдауна (high priority). Заглушённое идёт в skipped.
        if self._demo_safe and kind == "event" and text:
            primary_et = (sort_events_by_importance(events)[0].get("event_type")
                          if events else "")
            category = event_category(str(primary_et))
            if category != "death" and not self._broadcast.anti_repeat_ok(text, category, now):
                logger.info("Анти-повтор: реплика подавлена (%s): %s", category, text)
                self._record_skipped_event(
                    events, kind,
                    {"skip_reason": "anti_repeat", "reason": "anti_repeat", "priority": "low"},
                    detected_at=detected_at,
                    comment_created_at=comment_created_at,
                    queue_wait_ms=queue_wait_ms,
                    reason="anti_repeat",
                )
                return
            self._broadcast.note_comment(text, category, now)
        with self._lock:
            running = self._running
            current_epoch = self._comment_epoch
        superseded = bool(
            seq
            and epoch < current_epoch
            and not (event_types & {"trade_kill", "we_died", "round_winning_kill", "multi_kill"})
        )
        if not running or superseded:
            logger.info(
                "Комментарий устарел и не будет озвучен: '%s' (seq=%s epoch=%s current=%s)",
                text,
                seq,
                epoch,
                current_epoch,
            )
            return

        minimap = scene.get("minimap") if isinstance(scene.get("minimap"), dict) else {}
        position_summary = ""
        if minimap:
            bits = []
            player_zone = minimap.get("player_zone")
            friendly_zones = minimap.get("friendly_zones")
            enemy_zones = minimap.get("enemy_zones")
            marker_source = minimap.get("player_marker_source")
            player_color = minimap.get("player_color_ru") or minimap.get("player_color")
            if marker_source:
                bits.append(f"маркер POV: {marker_source}")
            if player_color:
                bits.append(f"цвет POV: {player_color}")
            if player_zone and player_zone != "неизвестно":
                bits.append(f"игрок: {player_zone}")
            if friendly_zones:
                bits.append(f"свои: {friendly_zones}")
            if enemy_zones:
                bits.append(f"враги: {enemy_zones}")
            position_summary = " | ".join(bits)

        tts_available = bool(self._tts)
        tts_busy = self._tts_is_busy()
        viewpoint = _comment_viewpoint(events)
        director = self._director_decision(events, kind, now)
        voice_priority = bool(director.get("interrupt"))
        priority_rank = _priority_rank(str(director.get("priority") or "low"))
        speech_speed = float(director.get("speech_speed") or _speech_speed(events, kind))
        voice_allowed = bool(director.get("voice_allowed", True))
        should_speak = tts_available and self._tts_ready and voice_allowed and not tts_busy
        tts_skipped = None
        current_tts_rank = self._tts_active_priority_rank if tts_busy else -1
        current_tts_age = now - self._tts_active_started_monotonic if tts_busy and self._tts_active_started_monotonic else 999.0
        # Фраг/смерть после реплики "контакт!" важнее полного дослушивания
        # контакта. screen_contact тоже считаем видимым: игрок видел дуэль,
        # а killfeed подтвердил исход.
        visible_kill_event = any(
            event.get("event_type") == "player_killed"
            and _event_viewpoint(event) in {"pov_visible_kill", "pov_visible_death", "screen_contact"}
            for event in events
        )
        urgent_kill_or_death = bool(
            visible_kill_event
            or event_types & {"trade_kill", "we_died", "round_winning_kill", "multi_kill"}
        )
        same_rank_interruptors = {"trade_kill", "we_died", "round_winning_kill", "multi_kill"}
        if urgent_kill_or_death:
            same_rank_interruptors = same_rank_interruptors | {"player_killed"}
            same_rank_min_age = 0.20
        else:
            same_rank_min_age = 1.0
        can_interrupt_tts = bool(
            voice_priority
            and tts_busy
            and (
                priority_rank >= PRIORITY_RANK["critical"]
                or (priority_rank > current_tts_rank and current_tts_rank <= PRIORITY_RANK["context"])
                or (
                    urgent_kill_or_death
                    and priority_rank >= PRIORITY_RANK["high"]
                    and current_tts_rank <= PRIORITY_RANK["high"]
                    and current_tts_age >= same_rank_min_age
                )
                or (
                    priority_rank >= PRIORITY_RANK["high"]
                    and current_tts_rank == priority_rank
                    and current_tts_age >= same_rank_min_age
                    and event_types & same_rank_interruptors
                )
            )
        )
        if tts_available and not self._tts_ready:
            tts_skipped = "tts_warming"
        elif tts_available and not voice_allowed:
            tts_skipped = str(director.get("skip_reason") or "director_muted")
        elif tts_available and tts_busy:
            if can_interrupt_tts:
                should_speak = True
            else:
                # В live-режиме не ставим реплики в очередь: когда TTS освободится,
                # они уже будут звучать как запоздалый пересказ.
                tts_skipped = "busy_live_drop"
        evidence_pending = bool(self._config.save_evidence and self._detector)
        source_times = [_event_time(event) for event in events if _event_time(event) > 0]
        # ── Итерация 2: в demo-safe всё, что НЕ будет озвучено, уходит в
        # skipped_events БЕЗ текста — пользователь оценивает только то, что
        # реально услышал. Это убирает «фантомные» карточки (busy/warming и т.п.).
        if self._demo_safe and kind == "event" and not should_speak:
            self._record_skipped_event(
                events, kind, director,
                detected_at=detected_at,
                comment_created_at=comment_created_at,
                queue_wait_ms=queue_wait_ms,
                reason=tts_skipped or "not_voiced",
            )
            return
        drop_silent_reasons = {
            "busy_low_priority",
            "busy_live_drop",
            "director_after_high_impact",
            "director_low_priority_spacing",
            "covered_by_fight_start",
            "covered_by_recent_visible_kill",
            "killfeed_only_evidence_only",
            # Чужой фраг без надёжной стороны: ни озвучки, ни карточки —
            # чтобы не засорять журнал оценок (просьба эксперта 13.06).
            "killfeed_only_unreliable",
        }
        # Важные POV-события (видимый фраг, видимая смерть, размен, победный килл)
        # всегда оставляем в журнале — даже если TTS их не озвучит. Иначе они
        # уходят в silent drop, и в экспертной оценке выглядит, будто система
        # вообще не видела момента.
        protected_event_types = {
            "trade_kill",
            "we_died",
            "round_winning_kill",
            "multi_kill",
        }
        keep_in_log = (
            event_types & protected_event_types
            or visible_kill_event
            # В demo-safe заглушённые события ДОЛЖНЫ оставаться в журнале с
            # причиной (требование ТЗ), чтобы при защите было видно: система
            # момент заметила, но осознанно промолчала.
            or (self._demo_safe and tts_skipped in self.DEMO_SAFE_MUTE_REASONS)
        )
        if tts_available and tts_skipped in drop_silent_reasons and not keep_in_log:
            logger.info("Комментарий подавлен без карточки: '%s' (%s)", text, tts_skipped)
            return

        if any(
            event.get("event_type") == "engagement"
            and (event.get("details") or {}).get("source") == "pov_contact_start"
            for event in events
        ):
            self._last_fight_start_source_ts = max(source_times) if source_times else _scene_time(scene)

        self._last_comment_monotonic = now
        if kind == "filler":
            self._last_filler_monotonic = now
        if kind == "event" and _has_high_impact(events):
            self._last_high_impact_monotonic = now
        # Итерация 2/6: отметки для дедупа смерти и кулдауна engagement.
        if should_speak and kind == "event":
            if (event_types & ({"we_died"} | INCIDENT_DEATH_TYPES)) or any(
                e.get("event_type") == "player_killed"
                and _event_viewpoint(e) == "pov_visible_death"
                for e in events
            ):
                self._last_death_voiced_monotonic = now
            if event_types & {"engagement", "ongoing_fight"}:
                self._last_engagement_voiced_monotonic = now

        # ── Итерация 5/6: честный источник комментария ───────────────────────
        _incident_types = {"pov_confirmed_kill", "possible_trade", "contact_then_death", "pov_confirmed_death"}
        _broadcast_types = {"killfeed_tempo", "round_start_candidate"}
        if event_types & _incident_types:
            comment_source = "incident_aggregator"
        elif event_types & _broadcast_types:
            comment_source = "broadcast_director"
        elif use_template:
            comment_source = "autonomous_detector"
        else:
            comment_source = "llm"
        entry = {
            "id": len(self._comments) + 1,
            "at": self._session_sec(),
            "source_at": round(max(source_times), 2) if source_times else None,
            "kind": kind,
            "text": text,
            "comment_source": comment_source,
            "tactical_context": tactical_context,
            "events": [e.get("event_type", "") for e in events],
            "viewpoint": viewpoint,
            "director": {
                "priority": director.get("priority"),
                "emotion": director.get("emotion"),
                "reason": director.get("reason"),
                "interrupt": director.get("interrupt"),
            },
            "llm_ms": round(llm_ms, 1),
            "tts": should_speak,
            "tts_skipped": tts_skipped,
            "speech_speed": round(speech_speed, 2),
            "position": position_summary,
            "label": None,
            "note": "",
            "media": None,
            "evidence_pending": evidence_pending,
            "created_at": _now_iso(),
            # ── Demo-safe / диагностика ──────────────────────────────────────
            "demo_safe": self._demo_safe,
            "mute_reason": tts_skipped if not should_speak else None,
            "skip_reason": tts_skipped if not should_speak else None,
            # ── End-to-end latency (мс от старта сессии, единый клок) ─────────
            # source_at — время события на клоке источника (видео/захват),
            # оставлено для трассировки; latency считаем по detected_at, чтобы
            # клок был один (см. _session_ms). tts_* заполнит _record_tts_timing.
            **new_latency_record(
                detected_at=detected_at,
                comment_created_at=comment_created_at,
                queue_wait_ms=queue_wait_ms,
                llm_start_at=llm_start_at,
                llm_end_at=llm_end_at,
                was_interrupted=bool(can_interrupt_tts),
                was_dropped=(not should_speak) and bool(tts_skipped),
                drop_reason=tts_skipped if (not should_speak) else None,
            ),
        }
        with self._lock:
            self._comments.append(entry)
            self._comments = self._comments[-500:]
            self._save_session()

        if evidence_pending:
            self._start_comment_artifacts(entry["id"], events, scene)

        logger.info("[%s] %s", ", ".join(entry["events"]), text)
        if self._tts and should_speak:
            # Динамические voice_settings под эмоцию события. Перед каждой репликой
            # подменяем stability/style/similarity_boost в ElevenLabs, чтобы хайповые
            # моменты звучали взвинченно, нейтральные — спокойно. Для не-ElevenLabs
            # движков (Silero/gTTS) метод update_voice_settings безопасно отсутствует.
            try:
                overrides = _voice_settings_for_emotion(
                    director.get("emotion"),
                    director.get("reason"),
                    kind,
                    event_types,
                )
                if overrides:
                    update = getattr(self._tts, "update_voice_settings", None)
                    if callable(update):
                        update(overrides)
            except Exception as exc:  # noqa: BLE001
                logger.warning("update_voice_settings не сработал: %s", exc)
            self._speak_comment_async(
                text,
                speech_speed,
                voice_priority=voice_priority,
                priority_rank=priority_rank,
                allow_interrupt=can_interrupt_tts,
                delay_low_priority=(kind == "filler"),
                entry=entry,
            )
        elif tts_skipped:
            logger.info("TTS пропущен для '%s': %s", text, tts_skipped)

    def _record_tts_timing(self, entry: dict | None, play_thread) -> None:
        """Фиксирует tts_start_at/tts_end_at/tts_ms и end-to-end задержку в
        карточке комментария (задача 7). Конец синтеза дожидается в отдельном
        daemon-потоке, чтобы не блокировать capture loop."""
        if entry is None:
            return
        start_ms = self._session_ms()
        detected = entry.get("detected_at")
        with self._lock:
            entry["tts_start_at"] = start_ms
            if detected is not None:
                entry["end_to_end_latency_ms"] = round(start_ms - detected, 1)
            self._save_session()

        def _monitor() -> None:
            if play_thread is not None:
                try:
                    play_thread.join()
                except Exception:  # noqa: BLE001
                    pass
            end_ms = self._session_ms()
            with self._lock:
                entry["tts_end_at"] = end_ms
                entry["tts_ms"] = round(end_ms - start_ms, 1)
                if detected is not None:
                    entry["total_done_latency_ms"] = round(end_ms - detected, 1)
                self._save_session()

        threading.Thread(target=_monitor, daemon=True).start()

    def _speak_comment_async(
        self,
        text: str,
        speech_speed: float,
        *,
        voice_priority: bool,
        priority_rank: int,
        allow_interrupt: bool,
        delay_low_priority: bool,
        entry: dict | None = None,
    ) -> None:
        if not self._tts:
            return

        if voice_priority or not delay_low_priority:
            self._low_priority_tts_token += 1
            if allow_interrupt:
                interrupt = getattr(self._tts, "interrupt", None)
                if callable(interrupt):
                    interrupt()
            self._tts_active_priority_rank = priority_rank
            self._tts_active_started_monotonic = time.monotonic()
            self._tts_active_text = text
            self._tts_thread = self._tts.speak_async(text, speed=speech_speed)
            self._record_tts_timing(entry, self._tts_thread)
            return

        self._low_priority_tts_token += 1
        token = self._low_priority_tts_token

        def _delayed_low_priority() -> None:
            time.sleep(LOW_PRIORITY_TTS_DELAY_SEC)
            with self._lock:
                still_current = token == self._low_priority_tts_token and self._running
            if not still_current:
                logger.info("TTS low-priority отменён до синтеза: %s", text)
                return
            if time.monotonic() - self._last_high_impact_monotonic < FILLER_POST_HIGH_IMPACT_SEC:
                logger.info("TTS low-priority отменён после high-impact: %s", text)
                return
            current = threading.current_thread()
            active = self._tts_thread
            if active is not None and active is not current and active.is_alive():
                logger.info("TTS low-priority пропущен: busy_after_delay: %s", text)
                return

            self._tts_active_priority_rank = priority_rank
            self._tts_active_started_monotonic = time.monotonic()
            self._tts_active_text = text
            play_thread = self._tts.speak_async(text, speed=speech_speed)
            with self._lock:
                if token == self._low_priority_tts_token:
                    self._tts_thread = play_thread
            self._record_tts_timing(entry, play_thread)

        delay_thread = threading.Thread(target=_delayed_low_priority, daemon=True)
        self._tts_thread = delay_thread
        delay_thread.start()

    def _start_comment_artifacts(self, comment_id: int, events: list[dict], scene: dict) -> None:
        config = self._config
        detector = self._detector
        session_file = self._session_file
        if not config or not config.save_evidence or not detector or not session_file:
            return

        events_copy = _json_safe(events)
        scene_copy = _json_safe(scene)
        clip_sec = float(config.evidence_clip_sec)
        session_stem = session_file.stem

        thread = threading.Thread(
            target=self._save_comment_artifacts,
            args=(comment_id, detector, session_stem, events_copy, scene_copy, clip_sec),
            daemon=True,
        )
        thread.start()

    def _save_comment_artifacts(
        self,
        comment_id: int,
        detector: RealtimeDetector,
        session_stem: str,
        events: list[dict],
        scene: dict,
        clip_sec: float,
    ) -> None:
        media_dir = DATA_DIR / f"{session_stem}_media"
        stem = f"comment_{comment_id:03d}"
        try:
            result = detector.save_debug_artifacts(media_dir, stem, clip_seconds=clip_sec)
            metadata_path = media_dir / f"{stem}.json"
            with self._lock:
                comment_snapshot = next(
                    (dict(comment) for comment in self._comments if comment.get("id") == comment_id),
                    {},
                )
            metadata = {
                "saved_at": _now_iso(),
                "comment_id": comment_id,
                "comment": _json_safe(comment_snapshot),
                "clip_seconds": clip_sec,
                "events": events,
                "scene": scene,
                "detector_stats": result.get("stats") or {},
                "clip_frames": result.get("clip_frames", 0),
            }
            metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

            media = {
                "screenshot": result.get("screenshot"),
                "clip": result.get("clip"),
                "metadata": str(metadata_path),
                "screenshot_url": _media_url(media_dir.name, f"{stem}.jpg") if result.get("screenshot") else None,
                "clip_url": _media_url(media_dir.name, f"{stem}.mp4") if result.get("clip") else None,
                "metadata_url": _media_url(media_dir.name, f"{stem}.json"),
                "clip_frames": result.get("clip_frames", 0),
            }

            with self._lock:
                for comment in self._comments:
                    if comment.get("id") == comment_id:
                        comment["media"] = media
                        comment["evidence_pending"] = False
                        break
                self._save_session()
        except Exception as exc:
            logger.warning("Не удалось сохранить evidence для комментария %s: %s", comment_id, exc)
            with self._lock:
                for comment in self._comments:
                    if comment.get("id") == comment_id:
                        comment["evidence_pending"] = False
                        comment["evidence_error"] = str(exc)
                        break
                self._errors.append(f"evidence #{comment_id}: {exc}")
                self._errors = self._errors[-50:]
                self._save_session()

    def _save_session(self) -> None:
        if not self._session_file:
            return
        payload = {
            "saved_at": _now_iso(),
            "config": self._config.model_dump() if self._config else None,
            "events": self._events,
            "comments": self._comments,
            # Итерация 2: заглушённые события — отдельно, НЕ как комментарии.
            "skipped_events": self._skipped_events,
            # Итерация 3: исходы раундов (надёжный сигнал).
            "round_outcomes": self._round_outcomes,
            # Итерация 4 (demo-defense): side lock, состояние раунда, позиция.
            "side_lock": self._side_lock,
            "locked_player_side": self._locked_player_side,
            "round_state": self._round_state,
            "last_good_position": self._last_good_position,
            # Итерация 8: предупреждение о свободном LLM-режиме (для анализатора).
            "free_llm_warning": self._free_llm_warning,
            "autonomous_detector_running": bool(
                self._detector and self._detector.get_stats().get("running", False)
            ),
            "errors": self._errors,
        }
        self._session_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


lab = RealtimeLab()
app = FastAPI(title="CS2 AI Commentator Realtime Lab", version="1.0")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML


@app.post("/api/start")
def api_start(config: StartConfig) -> dict:
    return lab.start(config)


@app.post("/api/stop")
def api_stop() -> dict:
    return lab.stop()


@app.get("/api/state")
def api_state() -> dict:
    return lab.state()


@app.post("/api/label")
def api_label(req: LabelRequest) -> dict:
    return lab.label(req)


@app.get("/api/feedback")
def api_feedback() -> dict:
    return lab.feedback_dataset()


@app.get("/api/preview.jpg")
def api_preview(
    source_mode: Literal["video", "screen"] = Query(default="video"),
    video_path: str = Query(default="data/test_video.mp4"),
    auto_screen_crop: bool = Query(default=True),
    monitor: int = Query(default=1, ge=0, le=8),
    region_enabled: bool = Query(default=False),
    left: int = Query(default=0, ge=0),
    top: int = Query(default=0, ge=0),
    width: int = Query(default=1280, ge=160),
    height: int = Query(default=720, ge=120),
) -> Response:
    if source_mode == "video":
        path = Path(video_path).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise HTTPException(status_code=404, detail=f"Видео не найдено: {path}")
            ok, frame = cap.read()
            if not ok:
                raise HTTPException(status_code=500, detail=f"Не удалось прочитать кадр: {path}")
            if frame.shape[1] != 960:
                scale = 960 / frame.shape[1]
                frame = cv2.resize(frame, (960, max(1, int(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        finally:
            cap.release()
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            raise HTTPException(status_code=500, detail="Не удалось закодировать preview")
        return Response(content=encoded.tobytes(), media_type="image/jpeg")

    region = (left, top, width, height) if region_enabled else None
    capturer = ScreenCapturer(monitor_index=monitor, region=region)
    try:
        frame = capturer.capture()
        if auto_screen_crop and not region_enabled:
            frame, _ = RealtimeDetector.crop_to_16_9(frame)
        if frame.shape[1] != 960:
            scale = 960 / frame.shape[1]
            frame = cv2.resize(frame, (960, max(1, int(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    finally:
        capturer.close()
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        raise HTTPException(status_code=500, detail="Не удалось закодировать preview")
    return Response(content=encoded.tobytes(), media_type="image/jpeg")


@app.get("/api/debug_frame.jpg")
def api_debug_frame() -> Response:
    data = lab.debug_jpeg()
    if not data:
        raise HTTPException(status_code=404, detail="YOLO debug frame is not ready yet")
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/media/{folder}/{name}")
def api_media(folder: str, name: str, request: Request) -> Response:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", folder) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise HTTPException(status_code=400, detail="Некорректный путь media")
    path = DATA_DIR / folder / name
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Media не найден")
    media_type = None
    if path.suffix.lower() == ".mp4":
        media_type = "video/mp4"
    elif path.suffix.lower() in {".jpg", ".jpeg"}:
        media_type = "image/jpeg"
    elif path.suffix.lower() == ".json":
        media_type = "application/json"
    if path.suffix.lower() == ".mp4":
        range_header = request.headers.get("range")
        file_size = path.stat().st_size
        if range_header:
            match = re.match(r"bytes=(\d*)-(\d*)", range_header)
            if not match:
                raise HTTPException(status_code=416, detail="Некорректный Range")
            start_s, end_s = match.groups()
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else file_size - 1
            end = min(end, file_size - 1)
            if start >= file_size or start > end:
                raise HTTPException(status_code=416, detail="Range вне файла")
            with path.open("rb") as fh:
                fh.seek(start)
                data = fh.read(end - start + 1)
            return Response(
                content=data,
                status_code=206,
                media_type="video/mp4",
                headers={
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes {start}-{end}/{file_size}",
                    "Content-Length": str(len(data)),
                },
            )

    return FileResponse(path, media_type=media_type, headers={"Accept-Ranges": "bytes"})


# ── TTS-голоса и предпрослушивание ──────────────────────────────────────────
# Эти эндпоинты используются панелью настроек: после смены провайдера UI
# подгружает доступные голоса, а кнопка "Прослушать" возвращает короткий WAV-сэмпл.

# Папка под сэмплы голосов вне основной /data/realtime_lab — чтобы не путать
# с медиа экспертной оценки.
_VOICE_SAMPLES_DIR = DATA_DIR / "voice_samples"
# Тестовая фраза для предпрослушивания в комментаторском контексте.
_VOICE_SAMPLE_TEXT_DEFAULT = "Размен пошёл! Наш забрал, но и мы минус один."
# Кеш для GET /api/voices, чтобы не дёргать ElevenLabs на каждом фокусе UI.
_VOICES_RESPONSE_CACHE: dict[str, tuple[float, list[dict]]] = {}
_VOICES_CACHE_TTL_SEC = 180.0


def _list_voices_for_provider(provider: str) -> list[dict]:
    """Возвращает голоса провайдера, обходя FallbackTTSEngine кешированием."""
    provider = provider.strip().lower()
    cached = _VOICES_RESPONSE_CACHE.get(provider)
    now = time.time()
    if cached and (now - cached[0]) < _VOICES_CACHE_TTL_SEC:
        return list(cached[1])

    try:
        engine = create_tts_engine(provider)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=400,
            detail=f"Не удалось создать TTS-движок '{provider}': {exc}",
        )

    try:
        voices = engine.list_voices()
    except ElevenLabsError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"ElevenLabs недоступен: {exc}",
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка списка голосов: {exc}",
        )

    voices = list(voices or [])
    _VOICES_RESPONSE_CACHE[provider] = (now, voices)
    return list(voices)


@app.get("/api/voices")
def api_voices(
    provider: Literal["silero", "gtts", "elevenlabs"] = Query(default="silero"),
) -> dict:
    """Список доступных голосов для провайдера TTS."""
    voices = _list_voices_for_provider(provider)
    return {"provider": provider, "voices": voices, "count": len(voices)}


class VoiceSampleRequest(BaseModel):
    provider: Literal["silero", "gtts", "elevenlabs"]
    voice_id: str = ""
    text: str = ""
    # Опциональные настройки для ElevenLabs — чтобы кнопка "Прослушать"
    # звучала с теми же параметрами, что и боевой синтез.
    model: str = ""
    stability: float | None = None
    style: float | None = None
    similarity_boost: float | None = None


@app.post("/api/voice/sample")
def api_voice_sample(req: VoiceSampleRequest) -> dict:
    """
    Синтезирует короткий тестовый WAV выбранным голосом и сохраняет в
    data/realtime_lab/voice_samples/. Возвращает URL для воспроизведения в UI.
    """
    text = (req.text or _VOICE_SAMPLE_TEXT_DEFAULT).strip()
    if len(text) > 240:
        text = text[:240]

    _VOICE_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    voice_id = (req.voice_id or "").strip()
    # Нормализуем имя файла, чтобы не попасть в путь-перебор.
    safe_voice = re.sub(r"[^A-Za-z0-9_.-]", "_", voice_id or "default") or "default"
    filename = f"{req.provider}__{safe_voice}.wav"
    out_path = _VOICE_SAMPLES_DIR / filename

    # Собираем настройки голоса (актуально только для ElevenLabs, остальные молча игнорируют).
    voice_settings = None
    if req.provider == "elevenlabs":
        voice_settings = {}
        if req.stability is not None:
            voice_settings["stability"] = req.stability
        if req.style is not None:
            voice_settings["style"] = req.style
        if req.similarity_boost is not None:
            voice_settings["similarity_boost"] = req.similarity_boost
        if not voice_settings:
            voice_settings = None

    factory_kwargs: dict = {"voice_id": voice_id or None}
    if req.provider == "elevenlabs":
        if req.model:
            factory_kwargs["model_id"] = req.model
        if voice_settings is not None:
            factory_kwargs["voice_settings"] = voice_settings

    # Готовим движок: для ElevenLabs обходимся без fallback на этом эндпоинте,
    # чтобы пользователь сразу увидел сетевую ошибку и понял почему сэмпл не звучит.
    try:
        engine = create_tts_engine(req.provider, **factory_kwargs)
    except ElevenLabsError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"TTS init error: {exc}")

    # Установим голос явно (на случай движков, читающих self.voice_id).
    if voice_id:
        try:
            engine.set_voice(voice_id)
        except Exception:  # noqa: BLE001
            pass

    try:
        synthesize = getattr(engine, "synthesize")
        # ElevenLabsTTSEngine.synthesize принимает voice_override; Silero — speaker_override.
        if req.provider == "elevenlabs":
            result_path = synthesize(text, out_path, voice_override=voice_id or None)
        elif req.provider == "silero" and voice_id:
            result_path = synthesize(text, out_path, speaker_override=voice_id)
        else:
            result_path = synthesize(text, out_path)
    except ElevenLabsError as exc:
        raise HTTPException(status_code=502, detail=f"ElevenLabs: {exc}")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Не удалось синтезировать сэмпл: {exc}")

    filename = result_path.name

    return {
        "provider": req.provider,
        "voice_id": voice_id,
        "url": f"/api/voice/sample/{filename}",
        "text": text,
    }


@app.get("/api/voice/sample/{name}")
def api_voice_sample_file(name: str) -> Response:
    """Отдаёт сохранённый WAV-сэмпл по имени файла."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise HTTPException(status_code=400, detail="Некорректное имя файла")
    path = _VOICE_SAMPLES_DIR / name
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Сэмпл не найден")
    suffix = path.suffix.lower()
    media_type = "audio/wav" if suffix == ".wav" else "audio/mpeg"
    return FileResponse(path, media_type=media_type)


HTML = r"""
<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CS2 AI Commentator Lab</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #111417;
      --panel: #191d22;
      --panel-2: #20262c;
      --line: #343c45;
      --text: #eef2f4;
      --muted: #9aa6af;
      --accent: #56b6a4;
      --warn: #d6aa55;
      --bad: #d66c6c;
      --blue: #72a7d8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    header {
      height: 56px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 18px;
      border-bottom: 1px solid var(--line);
      background: #15191d;
      position: sticky;
      top: 0;
      z-index: 2;
    }
    h1 {
      font-size: 18px;
      margin: 0;
      letter-spacing: 0;
      font-weight: 700;
    }
    .status {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      color: var(--muted);
      font-size: 13px;
    }
    .dot {
      width: 9px;
      height: 9px;
      border-radius: 999px;
      background: var(--bad);
    }
    .dot.running { background: var(--accent); }
    main {
      display: grid;
      grid-template-columns: 360px minmax(0, 1fr);
      min-height: calc(100vh - 56px);
    }
    aside {
      border-right: 1px solid var(--line);
      padding: 16px;
      background: #15191d;
      overflow: auto;
    }
    section {
      min-width: 0;
      padding: 16px;
      overflow: auto;
    }
    .group {
      border: 1px solid var(--line);
      background: var(--panel);
      border-radius: 8px;
      padding: 12px;
      margin-bottom: 12px;
    }
    .group h2 {
      font-size: 13px;
      margin: 0 0 10px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0;
    }
    label {
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin: 10px 0 5px;
    }
    input, select {
      width: 100%;
      height: 34px;
      background: #101316;
      color: var(--text);
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 0 9px;
      font: inherit;
    }
    input[type="checkbox"] {
      width: 16px;
      height: 16px;
      vertical-align: middle;
      margin-right: 7px;
    }
    .row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    .check {
      display: flex;
      align-items: center;
      color: var(--text);
      font-size: 13px;
      margin-top: 10px;
    }
    button {
      height: 36px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: var(--panel-2);
      color: var(--text);
      font: inherit;
      cursor: pointer;
    }
    button.primary {
      background: #1d6f63;
      border-color: #2d9182;
    }
    button.danger {
      background: #693232;
      border-color: #914646;
    }
    button:disabled {
      opacity: 0.55;
      cursor: default;
    }
    .actions {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
      margin-top: 12px;
    }
    .preview {
      width: 100%;
      display: block;
      background: #080a0c;
      border: 1px solid var(--line);
      border-radius: 8px;
      aspect-ratio: 16 / 9;
      object-fit: contain;
    }
    .image-label {
      color: var(--muted);
      font-size: 12px;
      margin: 10px 0 5px;
    }
    .stats {
      display: grid;
      grid-template-columns: repeat(4, minmax(120px, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }
    .stat {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 11px;
      min-height: 68px;
    }
    .stat b {
      display: block;
      font-size: 22px;
      line-height: 1.1;
      margin-top: 3px;
    }
    .stat.wide { grid-column: span 2; }
    .stat.wide b {
      font-size: 13px;
      line-height: 1.25;
      overflow-wrap: anywhere;
    }
    .stat span {
      color: var(--muted);
      font-size: 12px;
    }
    .grid {
      display: grid;
      grid-template-columns: minmax(0, 1.35fr) minmax(320px, 0.65fr);
      gap: 12px;
    }
    .feed, .events {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      min-height: 520px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
    .feed h2, .events h2 {
      font-size: 14px;
      margin: 0;
      padding: 12px;
      border-bottom: 1px solid var(--line);
    }
    .list {
      overflow: auto;
      padding: 10px;
      flex: 1;
    }
    .comment, .event {
      background: #12161a;
      border: 1px solid #29313a;
      border-radius: 8px;
      padding: 10px;
      margin-bottom: 8px;
    }
    .comment.label-good { border-color: #2f9e76; box-shadow: inset 3px 0 0 #2f9e76; }
    .comment.label-early { border-color: #b88a3d; box-shadow: inset 3px 0 0 #b88a3d; }
    .comment.label-late { border-color: #8d78d6; box-shadow: inset 3px 0 0 #8d78d6; }
    .comment.label-wrong { border-color: #c95e5e; box-shadow: inset 3px 0 0 #c95e5e; }
    .comment.label-mute { border-color: #69737c; box-shadow: inset 3px 0 0 #69737c; }
    .comment.label-note { border-color: #94a3b8; box-shadow: inset 3px 0 0 #94a3b8; }
    .comment .meta, .event .meta {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 7px;
    }
    .comment p {
      margin: 0 0 9px;
      font-size: 16px;
    }
    .pill {
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 2px 7px;
      color: var(--muted);
    }
    .pill.event { color: var(--accent); }
    .pill.filler { color: var(--warn); }
    .labels {
      display: grid;
      grid-template-columns: repeat(5, 1fr);
      gap: 6px;
    }
    .labels button {
      height: 30px;
      font-size: 12px;
    }
    .labels button.selected {
      color: #fff;
      font-weight: 700;
      border-width: 1px;
    }
    .labels button.good.selected { background: #1f7a5d; border-color: #3cc193; }
    .labels button.early.selected { background: #7b5a23; border-color: #d6a64f; }
    .labels button.late.selected { background: #5d4ba0; border-color: #9e8df0; }
    .labels button.wrong.selected { background: #803636; border-color: #e17171; }
    .labels button.mute.selected { background: #4b535b; border-color: #7b8792; }
    .labels button.note.selected { background: #334155; border-color: #94a3b8; }
    .feedbackNote {
      width: 100%;
      box-sizing: border-box;
      margin-top: 10px;
      min-height: 44px;
      resize: vertical;
      border-radius: 8px;
      border: 1px solid #34404c;
      background: #0d1116;
      color: var(--text);
      padding: 9px 10px;
      font: inherit;
      font-size: 13px;
      line-height: 1.35;
    }
    .feedbackNote:focus {
      outline: 1px solid var(--blue);
      border-color: var(--blue);
    }
    .media {
      margin-top: 9px;
      border-top: 1px solid #29313a;
      padding-top: 8px;
    }
    .mediaHead {
      color: var(--muted);
      font-size: 12px;
    }
    .mediaHead a {
      color: var(--blue);
      margin-left: 8px;
    }
    .mediaGrid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
      margin-top: 8px;
    }
    .media img, .media video {
      width: 100%;
      aspect-ratio: 16 / 9;
      object-fit: contain;
      background: #080a0c;
      border: 1px solid var(--line);
      border-radius: 6px;
    }
    .media a {
      color: var(--blue);
      font-size: 12px;
    }
    .pending {
      color: var(--muted);
      font-size: 12px;
      margin-top: 8px;
    }
    .position {
      color: var(--muted);
      font-size: 12px;
      margin: -2px 0 8px;
    }
    .event code {
      color: var(--blue);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
      overflow-wrap: anywhere;
    }
    .empty {
      color: var(--muted);
      padding: 18px;
    }
    @media (max-width: 980px) {
      main, .grid { grid-template-columns: 1fr; }
      aside { border-right: 0; border-bottom: 1px solid var(--line); }
      .stats { grid-template-columns: repeat(2, minmax(120px, 1fr)); }
    }
  </style>
</head>
<body>
  <header>
    <h1>CS2 AI Commentator Lab</h1>
    <div class="status"><span id="statusDot" class="dot"></span><span id="statusText">idle</span></div>
  </header>
  <main>
    <aside>
      <div class="group">
        <h2>Запуск</h2>
        <label>Источник</label>
        <select id="sourceMode"><option value="video">Видео-файл</option><option value="screen">Экран</option></select>
        <label>Путь к видео</label>
        <input id="videoPath" type="text" value="data/test_video.mp4">
        <label>Карта</label>
        <select id="currentMap"><option value="dust2">Dust2</option><option value="mirage">Mirage</option><option value="inferno">Inferno</option></select>
        <label>Сторона</label>
        <select id="playerSide"><option value="auto">Авто</option><option value="CT">CT</option><option value="T">T</option></select>
        <div class="row">
          <div><label>LLM</label><select id="llmMode"><option value="deepseek">DeepSeek</option><option value="template">Template</option></select></div>
          <div><label>TTS</label><select id="ttsProvider"><option value="silero">Silero</option><option value="gtts">gTTS</option><option value="elevenlabs">ElevenLabs</option></select></div>
        </div>
        <label>Голос</label>
        <div style="display:flex; gap:6px; align-items:center;">
          <select id="ttsVoice" style="flex:1 1 auto; min-width:0;"><option value="">по умолчанию</option></select>
          <button id="ttsSample" type="button" title="Прослушать выбранный голос" style="white-space:nowrap;">▶ Прослушать</button>
        </div>
        <div id="ttsVoiceStatus" class="pending" style="margin-top:4px;"></div>
        <!-- Эмоциональность ElevenLabs. Для silero/gtts игнорируется на сервере. -->
        <div id="ttsElevenSettings" class="row" style="display:none;">
          <div style="grid-column: 1 / -1;">
            <label>Модель ElevenLabs</label>
            <select id="ttsModel">
              <option value="eleven_flash_v2_5">Flash v2.5 — реалтайм (~75 мс)</option>
              <option value="eleven_multilingual_v2">Multilingual v2 — выше качество</option>
              <option value="eleven_v3">v3 — макс. выразительность</option>
            </select>
          </div>
          <div><label>Стабильность <span id="ttsStabilityVal">0.30</span></label>
            <input id="ttsStability" type="range" min="0" max="1" step="0.05" value="0.30"></div>
          <div><label>Стиль <span id="ttsStyleVal">0.65</span></label>
            <input id="ttsStyle" type="range" min="0" max="1" step="0.05" value="0.65"></div>
          <div><label>Похожесть <span id="ttsSimilarityVal">0.75</span></label>
            <input id="ttsSimilarity" type="range" min="0" max="1" step="0.05" value="0.75"></div>
          <div><label>Разговорчивость</label>
            <select id="ttsVerbosity">
              <option value="minimal">minimal — как раньше</option>
              <option value="balanced">balanced</option>
              <option value="chatty" selected>chatty — все фраги</option>
              <option value="max">max — без подавлений</option>
            </select>
          </div>
        </div>
        <audio id="ttsSampleAudio" preload="none" style="display:none;"></audio>
        <label class="check"><input id="useTts" type="checkbox" checked>Озвучка</label>
        <label class="check"><input id="enableKillfeed" type="checkbox" checked>Killfeed-детектор</label>
        <label class="check"><input id="enableMinimap" type="checkbox" checked>Позиции по миникарте</label>
        <label class="check" title="POV в реальном времени: включите, если в игре cl_radar_rotate 0 и cl_radar_always_centered 0 (фиксированный радар)"><input id="radarFixed" type="checkbox">Фиксированный радар (POV, не вращается)</label>

        <!-- Все тонкие настройки спрятаны, чтобы не загромождать интерфейс.
             Элементы остаются в DOM (их читает JS), но скрыты под спойлером. -->
        <details style="margin-top:10px;">
          <summary style="cursor:pointer; font-weight:600;">Дополнительно (тонкая настройка)</summary>
          <div style="margin-top:8px;">
            <div class="row">
              <div><label>Монитор</label><input id="monitor" type="number" min="0" value="1"></div>
              <div><label>Захват, сек</label><input id="captureInterval" type="number" min="0.1" max="3" step="0.01" value="0.17"></div>
            </div>
            <div class="row">
              <div><label>Кулдаун, сек</label><input id="cooldown" type="number" min="0.1" max="20" step="0.05" value="0.25"></div>
              <div><label>Окно размена, сек</label><input id="tradeGraceSec" type="number" min="0" max="8" step="0.1" value="4.5"></div>
            </div>
            <div class="row">
              <div><label>Фоновая фраза, сек</label><input id="fillerInterval" type="number" min="2" max="60" step="1" value="8"></div>
            </div>
            <label class="check" style="font-weight:600;"><input id="demoSafe" type="checkbox"> DEMO-SAFE </label>
            <label class="check"><input id="useFillers" type="checkbox" checked>Фоновые фразы</label>
            <label class="check"><input id="fastEventTemplates" type="checkbox">События через шаблоны без LLM</label>
            <label class="check"><input id="commentSawEnemy" type="checkbox">Озвучивать saw_enemy</label>
            <div class="row">
              <div><label>YOLO conf</label><input id="yoloConf" type="number" min="0.05" max="0.8" step="0.05" value="0.2"></div>
              <div><label>YOLO imgsz</label><input id="yoloImgsz" type="number" min="320" max="1280" step="32" value="512"></div>
            </div>
            <div class="row">
              <div><label>Ширина кадра</label><input id="captureWidth" type="number" min="640" max="2560" step="160" value="1280"></div>
              <div><label>Стабильность</label><input id="minConsecutive" type="number" min="1" max="5" step="1" value="2"></div>
            </div>
            <div class="row">
              <div><label>Интервал saw_enemy, сек</label><input id="enemyEventInterval" type="number" min="1" max="30" step="1" value="5"></div>
              <div><label>Финал после, сек</label><input id="roundEndAfterSec" type="number" min="20" max="120" step="1" value="50"></div>
            </div>
            <label class="check"><input id="killfeedOcr" type="checkbox">OCR-проверка killfeed</label>
            <label class="check"><input id="roundBannerOcr" type="checkbox">OCR баннера конца раунда («ВЫ ПОБЕДИЛИ») — для win/loss</label>
            <label class="check"><input id="autoScreenCrop" type="checkbox" checked>Авто 16:9 кроп экрана</label>
            <label>Миникарта, сек</label>
            <input id="minimapInterval" type="number" min="0.3" max="10" step="0.1" value="0.5">
            <label class="check"><input id="saveEvidence" type="checkbox" checked>Сохранять момент</label>
            <label>Клип момента, сек</label>
            <input id="evidenceClipSec" type="number" min="1" max="10" step="0.5" value="5">

            <h2 style="margin-top:12px;">Область экрана</h2>
            <label class="check"><input id="regionEnabled" type="checkbox">Кроп экрана</label>
            <div class="row">
              <div><label>Left</label><input id="regionLeft" type="number" min="0" value="0"></div>
              <div><label>Top</label><input id="regionTop" type="number" min="0" value="0"></div>
            </div>
            <div class="row">
              <div><label>Width</label><input id="regionWidth" type="number" min="160" value="1280"></div>
              <div><label>Height</label><input id="regionHeight" type="number" min="120" value="720"></div>
            </div>
            <button id="previewBtn" style="width:100%;margin-top:10px;">Preview</button>
            <div class="image-label">Raw preview</div>
            <img id="preview" class="preview" alt="capture preview">
            <div class="image-label">YOLO debug</div>
            <img id="debugFrame" class="preview" alt="YOLO debug frame">
          </div>
        </details>

        <div class="actions">
          <button id="startBtn" class="primary">Старт</button>
          <button id="stopBtn" class="danger">Стоп</button>
        </div>
      </div>
    </aside>

    <section>
      <div class="stats">
        <div class="stat"><span>Кадры</span><b id="frames">0</b></div>
        <div class="stat"><span>FPS обработки</span><b id="fps">0</b></div>
        <div class="stat"><span>События</span><b id="eventsCount">0</b></div>
        <div class="stat"><span>LLM avg, ms</span><b id="llmAvg">0</b></div>
        <!-- Отладочные показатели скрыты, чтобы не загромождать экран (элементы
             остаются в DOM — их обновляет JS). -->
        <div class="stat" style="display:none;"><span>YOLO raw</span><b id="rawCounts">0</b></div>
        <div class="stat" style="display:none;"><span>YOLO stable</span><b id="stableCounts">0</b></div>
        <div class="stat" style="display:none;"><span>Кроп</span><b id="cropInfo">—</b></div>
        <div class="stat" style="display:none;"><span>Кадр</span><b id="frameInfo">—</b></div>
        <div class="stat wide" style="display:none;"><span>Позиции</span><b id="positionInfo">—</b></div>
        <div class="stat" style="display:none;"><span>Предсказания всего</span><b id="predTotal">0</b></div>
        <div class="stat" style="display:none;"><span>Сбылись</span><b id="predFulfilled">0</b></div>
        <div class="stat" style="display:none;"><span>Не сбылись</span><b id="predExpired">0</b></div>
        <div class="stat" style="display:none;"><span>Точность</span><b id="predAccuracy">—</b></div>
      </div>

      <div class="grid">
        <div class="feed">
          <h2>Комментарии</h2>
          <div id="comments" class="list"><div class="empty">Комментариев пока нет.</div></div>
          <h2 style="margin-top:14px;color:var(--muted);font-size:13px;">Заглушено (demo-safe) — не оценивается</h2>
          <div id="skippedEvents" class="list"><div class="empty">Заглушённых событий нет.</div></div>
        </div>
        <div class="events">
          <h2>События</h2>
          <div id="events" class="list"><div class="empty">Событий пока нет.</div></div>
        </div>
      </div>

    </section>
  </main>

  <script>
    const $ = (id) => document.getElementById(id);
    const number = (id) => Number($(id).value);
    const checked = (id) => $(id).checked;
    let lastCommentsSignature = "";
    let lastSkippedSignature = "";
    let lastEventsSignature = "";
    let commentLabels = new Map();

    function config() {
      return {
        demo_safe: checked("demoSafe"),
        source_mode: $("sourceMode").value,
        video_path: $("videoPath").value,
        current_map: $("currentMap").value,
        monitor: number("monitor"),
        capture_interval: number("captureInterval"),
        cooldown: number("cooldown"),
        trade_grace_sec: number("tradeGraceSec"),
        filler_interval: number("fillerInterval"),
        use_fillers: checked("useFillers"),
        fast_event_templates: checked("fastEventTemplates"),
        player_side: $("playerSide").value,
        llm_mode: $("llmMode").value,
        use_tts: checked("useTts"),
        tts_provider: $("ttsProvider").value,
        tts_voice: $("ttsVoice").value,
        tts_model: $("ttsModel").value,
        tts_stability: Number($("ttsStability").value),
        tts_style: Number($("ttsStyle").value),
        tts_similarity_boost: Number($("ttsSimilarity").value),
        tts_verbosity: $("ttsVerbosity").value,
        comment_saw_enemy: checked("commentSawEnemy"),
        yolo_conf: number("yoloConf"),
        yolo_imgsz: number("yoloImgsz"),
        capture_width: number("captureWidth"),
        min_consecutive: number("minConsecutive"),
        enemy_event_interval: number("enemyEventInterval"),
        round_end_after_sec: number("roundEndAfterSec"),
        enable_killfeed: checked("enableKillfeed"),
        killfeed_ocr: checked("killfeedOcr"),
        round_banner_ocr: checked("roundBannerOcr"),
        auto_screen_crop: checked("autoScreenCrop"),
        enable_minimap: checked("enableMinimap"),
        radar_fixed: checked("radarFixed"),
        minimap_interval: number("minimapInterval"),
        save_evidence: checked("saveEvidence"),
        evidence_clip_sec: number("evidenceClipSec"),
        region_enabled: checked("regionEnabled"),
        region_left: number("regionLeft"),
        region_top: number("regionTop"),
        region_width: number("regionWidth"),
        region_height: number("regionHeight"),
      };
    }


    async function postJSON(url, payload) {
      const res = await fetch(url, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload || {})
      });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.detail || res.statusText);
      }
      return res.json();
    }

    async function start() {
      const cfg = config();  
      $("startBtn").disabled = true;
      try { await postJSON("/api/start", cfg); }
      catch (e) { alert(e.message); $("startBtn").disabled = false; }
    }

    async function stop() {
      $("stopBtn").disabled = true;
      try { await postJSON("/api/stop"); }
      catch (e) { alert(e.message); }
      finally { $("stopBtn").disabled = false; $("startBtn").disabled = false; }
    }

    function preview() {
      const c = config();
      const qs = new URLSearchParams({
        source_mode: c.source_mode,
        video_path: c.video_path,
        auto_screen_crop: c.auto_screen_crop,
        monitor: c.monitor,
        region_enabled: c.region_enabled,
        left: c.region_left,
        top: c.region_top,
        width: c.region_width,
        height: c.region_height,
        t: Date.now()
      });
      $("preview").src = "/api/preview.jpg?" + qs.toString();
    }

    function refreshDebugFrame() {
      $("debugFrame").src = "/api/debug_frame.jpg?t=" + Date.now();
    }

    function noteValue(commentId) {
      const el = document.querySelector(`[data-note-id="${commentId}"]`);
      return el ? el.value : "";
    }

    async function label(commentId, label) {
      await postJSON("/api/label", {comment_id: commentId, label, note: noteValue(commentId)});
      commentLabels.set(commentId, label);
      await refresh({force: true});
    }

    async function saveNote(commentId) {
      const note = noteValue(commentId).trim();
      const currentLabel = commentLabels.get(commentId) || "note";
      await postJSON("/api/label", {comment_id: commentId, label: currentLabel, note});
      commentLabels.set(commentId, currentLabel);
      await refresh({force: true});
    }

    function isMediaActive() {
      return Array.from(document.querySelectorAll("#comments video")).some(v => !v.paused && !v.ended);
    }

    function listScrollSnapshot() {
      return {
        windowY: window.scrollY,
        commentsY: $("comments").scrollTop,
        eventsY: $("events").scrollTop,
      };
    }

    function restoreListScroll(snapshot) {
      requestAnimationFrame(() => {
        window.scrollTo(0, snapshot.windowY);
        $("comments").scrollTop = snapshot.commentsY;
        $("events").scrollTop = snapshot.eventsY;
      });
    }

    function commentsSignature(items) {
      return JSON.stringify(items.map(c => [
        c.id,
        c.at,
        c.source_at,
        c.kind,
        c.text,
        c.tts,
        c.label,
        c.note,
        c.tts_skipped,
        c.viewpoint,
        c.director && c.director.priority,
        c.director && c.director.emotion,
        c.director && c.director.reason,
        c.position,
        c.evidence_pending,
        (c.events || []).join("|"),
        c.media && c.media.screenshot_url,
        c.media && c.media.clip_url,
        c.media && c.media.clip_frames,
      ]));
    }

    function eventsSignature(items) {
      return JSON.stringify(items.map(e => [
        e.at,
        e.source_at,
        e.source,
        e.event_type,
        e.confidence,
      ]));
    }

    function renderMedia(c) {
      if (c.evidence_pending) {
        return '<div class="pending">Сохраняю скрин/клип момента...</div>';
      }
      const media = c.media || {};
      if (!media.screenshot_url && !media.clip_url && !media.metadata_url) return "";
      const frames = media.clip_frames ? ` · ${media.clip_frames} кадров` : "";
      const links = [
        media.screenshot_url ? `<a href="${escapeHTML(media.screenshot_url)}" target="_blank" rel="noreferrer">скрин</a>` : "",
        media.clip_url ? `<a href="${escapeHTML(media.clip_url)}" target="_blank" rel="noreferrer">клип</a>` : "",
        media.metadata_url ? `<a href="${escapeHTML(media.metadata_url)}" target="_blank" rel="noreferrer">json</a>` : "",
      ].filter(Boolean).join("");
      const shot = media.screenshot_url
        ? `<img src="${escapeHTML(media.screenshot_url)}" alt="debug screenshot">`
        : "";
      const clip = media.clip_url
        ? `<video controls muted preload="metadata" src="${escapeHTML(media.clip_url)}"></video>`
        : "";
      return `
        <div class="media">
          <div class="mediaHead">Момент: скрин + клип${frames}${links}</div>
          <div class="mediaGrid">${shot}${clip}</div>
        </div>
      `;
    }

    function renderComments(items) {
      if (!items.length) {
        $("comments").innerHTML = '<div class="empty">Комментариев пока нет.</div>';
        return;
      }
      commentLabels = new Map(items.map(c => [c.id, c.label]).filter(([_, label]) => label));
      $("comments").innerHTML = items.map(c => `
        <div class="comment ${c.label ? `label-${c.label}` : ""}">
          <div class="meta">
            <span class="pill ${c.kind === "event" ? "event" : "filler"}">${c.kind}</span>
            <span>${c.at}s</span>
            ${c.source_at != null ? `<span>src ${c.source_at}s</span>` : ""}
            <span>${c.llm_ms || 0} ms</span>
            <span>${(c.events || []).join(", ")}</span>
            ${c.viewpoint ? `<span class="pill">${escapeHTML(c.viewpoint)}</span>` : ""}
            ${c.director && c.director.priority ? `<span class="pill">${escapeHTML(c.director.priority)} · ${escapeHTML(c.director.emotion || "")}</span>` : ""}
            ${c.label ? `<span class="pill">${c.label}</span>` : ""}
            ${c.tts_skipped ? `<span class="pill">tts: ${c.tts_skipped}</span>` : ""}
          </div>
          <p>${escapeHTML(c.text)}</p>
          ${c.position ? `<div class="position">${escapeHTML(c.position)}</div>` : ""}
          <div class="labels">
            <button class="good ${c.label === "good" ? "selected" : ""}" title="Комментарий подходит к моменту" onclick="label(${c.id}, 'good')">OK</button>
            <button class="early ${c.label === "early" ? "selected" : ""}" title="Комментарий прозвучал раньше события" onclick="label(${c.id}, 'early')">Рано</button>
            <button class="late ${c.label === "late" ? "selected" : ""}" title="Комментарий опоздал относительно события" onclick="label(${c.id}, 'late')">Поздно</button>
            <button class="wrong ${c.label === "wrong" ? "selected" : ""}" title="Комментарий описал не то событие" onclick="label(${c.id}, 'wrong')">Мимо</button>
            <button class="mute ${c.label === "mute" ? "selected" : ""}" title="Комментарий лучше было не произносить" onclick="label(${c.id}, 'mute')">Лишнее</button>
          </div>
          <textarea
            class="feedbackNote"
            data-note-id="${c.id}"
            placeholder="Комментарий к оценке: что именно не так и как лучше сказать?"
            onblur="saveNote(${c.id})"
          >${escapeHTML(c.note || "")}</textarea>
          ${renderMedia(c)}
        </div>
      `).join("");
    }

    function renderSkippedEvents(items) {
      const el = $("skippedEvents");
      if (!el) return;
      if (!items || !items.length) {
        el.innerHTML = '<div class="empty">Заглушённых событий нет.</div>';
        return;
      }
      // Служебные карточки: серые, БЕЗ кнопок оценки и без текста реплики.
      el.innerHTML = items.map(c => `
        <div class="comment" style="opacity:0.55;border-left:3px solid var(--muted);">
          <div class="meta">
            <span class="pill">skipped</span>
            <span>${c.at}s</span>
            ${c.source_at != null ? `<span>src ${c.source_at}s</span>` : ""}
            <span>${(c.events || []).join(", ")}</span>
            ${c.skip_reason ? `<span class="pill">${escapeHTML(c.skip_reason)}</span>` : ""}
          </div>
          <p style="color:var(--muted);font-style:italic;">⛔ не озвучено — оценка не требуется</p>
        </div>
      `).join("");
    }

    function renderEvents(items) {
      if (!items.length) {
        $("events").innerHTML = '<div class="empty">Событий пока нет.</div>';
        return;
      }
      $("events").innerHTML = items.slice().reverse().map(e => `
        <div class="event">
          <div class="meta">
            <span>${e.at}s</span>
            ${e.source_at != null ? `<span>src ${e.source_at}s</span>` : ""}
            <span class="pill">${e.source}</span>
            ${e.confidence != null ? `<span>${Number(e.confidence).toFixed(2)}</span>` : ""}
          </div>
          <code>${escapeHTML(e.event_type)}</code>
        </div>
      `).join("");
    }

    function escapeHTML(value) {
      return String(value || "").replace(/[&<>"']/g, ch => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;"
      }[ch]));
    }

    function countSummary(counts) {
      counts = counts || {};
      return `T${counts.t_count || 0} C${counts.ct_count || 0} S${counts.smoke_count || 0} M${counts.molly_count || 0}`;
    }

    function shapeSummary(shape) {
      return Array.isArray(shape) && shape.length >= 2 ? `${shape[0]}×${shape[1]}` : "—";
    }

    function cropSummary(crop) {
      return Array.isArray(crop) && crop.length >= 4 ? `${crop[0]},${crop[1]} ${crop[2]}×${crop[3]}` : "—";
    }

    function minimapSummary(mm) {
      if (!mm) return "—";
      const parts = [];
      if (mm.player_marker_source) parts.push(`маркер POV: ${mm.player_marker_source}`);
      if (mm.player_color_ru || mm.player_color) parts.push(`цвет POV: ${mm.player_color_ru || mm.player_color}`);
      if (mm.player_zone && mm.player_zone !== "неизвестно") parts.push(`игрок: ${mm.player_zone}`);
      if (mm.friendly_zones) parts.push(`свои: ${mm.friendly_zones}`);
      if (mm.enemy_zones) parts.push(`враги: ${mm.enemy_zones}`);
      if (!parts.length && (mm.friendly_count || mm.enemy_count)) {
        parts.push(`свои ${mm.friendly_count || 0}, враги ${mm.enemy_count || 0}`);
      }
      return parts.join(" · ") || "—";
    }

    async function refresh(options = {}) {
      const res = await fetch("/api/state");
      const data = await res.json();
      $("statusText").textContent = data.running ? data.status + " · " + data.elapsed_sec + "s" : data.status;
      $("statusDot").classList.toggle("running", data.running);
      $("startBtn").disabled = data.running;
      $("stopBtn").disabled = !data.running;
      const s = data.stats || {};
      $("frames").textContent = s.frames_processed || 0;
      $("fps").textContent = s.effective_fps || 0;
      $("eventsCount").textContent = s.events_logged || 0;
      $("llmAvg").textContent = s.llm_avg_ms || 0;
      $("rawCounts").textContent = countSummary(s.raw_counts);
      $("stableCounts").textContent = countSummary(s.stable_counts);
      $("cropInfo").textContent = cropSummary(s.crop);
      $("frameInfo").textContent = shapeSummary(s.processed_shape);
      $("positionInfo").textContent = minimapSummary(s.minimap);
      if (data.running && (s.frames_processed || 0) > 0) refreshDebugFrame();
      const comments = data.comments || [];
      const events = data.events || [];
      const nextCommentsSignature = commentsSignature(comments);
      const nextEventsSignature = eventsSignature(events);
      const snapshot = listScrollSnapshot();

      if (options.force || (nextCommentsSignature !== lastCommentsSignature && !isMediaActive())) {
        renderComments(comments);
        lastCommentsSignature = nextCommentsSignature;
        restoreListScroll(snapshot);
      }
      const skipped = data.skipped_events || [];
      const nextSkippedSignature = JSON.stringify(skipped.map(c => [c.id, c.skip_reason]));
      if (options.force || nextSkippedSignature !== lastSkippedSignature) {
        renderSkippedEvents(skipped);
        lastSkippedSignature = nextSkippedSignature;
      }
      if (options.force || nextEventsSignature !== lastEventsSignature) {
        renderEvents(events);
        lastEventsSignature = nextEventsSignature;
        restoreListScroll(snapshot);
      }
    }

    $("startBtn").addEventListener("click", start);
    $("stopBtn").addEventListener("click", stop);
    $("previewBtn").addEventListener("click", preview);

    // ── Голоса TTS (динамический список + предпрослушивание) ────────────────
    let voicesCache = {};        // {provider: [{voice_id, name, labels}, ...]}
    let voicesLoading = false;
    let lastSampleUrl = null;

    function ttsVoiceStatus(text, kind) {
      const el = $("ttsVoiceStatus");
      if (!el) return;
      el.textContent = text || "";
      const color = kind === "bad" ? "var(--bad)" : (kind === "warn" ? "var(--warn)" : "var(--muted)");
      el.style.color = color;
    }

    function describeVoice(v) {
      const labels = v && v.labels ? v.labels : {};
      const bits = [];
      if (labels.gender) bits.push(labels.gender);
      if (labels.language) bits.push(labels.language);
      if (labels.accent) bits.push(labels.accent);
      if (labels.use_case) bits.push(labels.use_case);
      if (v.category && v.category !== "premade") bits.push(v.category);
      const suffix = bits.length ? " — " + bits.join(", ") : "";
      return (v.name || v.voice_id || "Voice") + suffix;
    }

    function populateVoices(provider, voices) {
      const select = $("ttsVoice");
      const prev = select.value;
      select.innerHTML = "";
      const placeholder = document.createElement("option");
      placeholder.value = "";
      placeholder.textContent = "по умолчанию";
      select.appendChild(placeholder);
      for (const v of (voices || [])) {
        const opt = document.createElement("option");
        opt.value = v.voice_id || "";
        opt.textContent = describeVoice(v);
        select.appendChild(opt);
      }
      // Восстановим выбор, если такой voice_id есть среди новых опций.
      const stillAvailable = Array.from(select.options).some(o => o.value === prev);
      select.value = stillAvailable ? prev : "";
      if (provider === "elevenlabs" && (!voices || voices.length === 0)) {
        ttsVoiceStatus("ElevenLabs не отдал голосов — проверьте API-ключ в .env", "bad");
      } else {
        ttsVoiceStatus(voices && voices.length ? `Загружено ${voices.length} голосов` : "Голоса по умолчанию", "");
      }
    }

    async function loadVoices(provider, opts) {
      opts = opts || {};
      if (voicesLoading) return;
      if (!opts.force && voicesCache[provider]) {
        populateVoices(provider, voicesCache[provider]);
        return;
      }
      voicesLoading = true;
      ttsVoiceStatus("Загрузка голосов…", "");
      try {
        const r = await fetch(`/api/voices?provider=${encodeURIComponent(provider)}`);
        if (!r.ok) {
          const detail = await r.json().catch(() => ({}));
          throw new Error(detail.detail || `HTTP ${r.status}`);
        }
        const data = await r.json();
        voicesCache[provider] = data.voices || [];
        populateVoices(provider, voicesCache[provider]);
      } catch (e) {
        ttsVoiceStatus("Ошибка: " + e.message, "bad");
        populateVoices(provider, []);
      } finally {
        voicesLoading = false;
      }
    }

    async function playSample() {
      const provider = $("ttsProvider").value;
      const voice = $("ttsVoice").value;
      ttsVoiceStatus("Синтез сэмпла…", "");
      $("ttsSample").disabled = true;
      const payload = { provider, voice_id: voice, text: "" };
      if (provider === "elevenlabs") {
        payload.model = $("ttsModel").value;
        payload.stability = Number($("ttsStability").value);
        payload.style = Number($("ttsStyle").value);
        payload.similarity_boost = Number($("ttsSimilarity").value);
      }
      try {
        const r = await fetch("/api/voice/sample", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!r.ok) {
          const detail = await r.json().catch(() => ({}));
          throw new Error(detail.detail || `HTTP ${r.status}`);
        }
        const data = await r.json();
        // Cache-busting через query, чтобы браузер не подсунул прошлый сэмпл.
        const url = data.url + (data.url.includes("?") ? "&" : "?") + "t=" + Date.now();
        lastSampleUrl = url;
        const audio = $("ttsSampleAudio");
        audio.src = url;
        audio.play().catch(err => ttsVoiceStatus("Не удалось воспроизвести: " + err.message, "bad"));
        ttsVoiceStatus(`Сэмпл: "${data.text}"`, "");
      } catch (e) {
        ttsVoiceStatus("Ошибка сэмпла: " + e.message, "bad");
      } finally {
        $("ttsSample").disabled = false;
      }
    }

    function updateRangeLabel(rangeId, labelId) {
      const range = $(rangeId), label = $(labelId);
      if (!range || !label) return;
      const upd = () => { label.textContent = Number(range.value).toFixed(2); };
      range.addEventListener("input", upd);
      upd();
    }
    updateRangeLabel("ttsStability", "ttsStabilityVal");
    updateRangeLabel("ttsStyle", "ttsStyleVal");
    updateRangeLabel("ttsSimilarity", "ttsSimilarityVal");

    function toggleElevenSettings() {
      const isEleven = $("ttsProvider").value === "elevenlabs";
      $("ttsElevenSettings").style.display = isEleven ? "grid" : "none";
    }

    $("ttsProvider").addEventListener("change", () => {
      loadVoices($("ttsProvider").value);
      toggleElevenSettings();
    });
    $("ttsSample").addEventListener("click", playSample);
    // Первичная загрузка голосов под текущий провайдер.
    loadVoices($("ttsProvider").value);
    toggleElevenSettings();

    setInterval(refresh, 1000);
    refresh();
    preview();
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="CS2 AI Commentator Realtime Lab")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", access_log=False)


if __name__ == "__main__":
    main()
