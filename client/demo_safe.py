"""
Demo-safe слой для Realtime Lab (стабилизация перед защитой диплома).

Главный принцип: «лучше промолчать, чем сказать неправильный комментарий».
Этот модуль НАМЕРЕННО лёгкий — только стандартная библиотека, без numpy/cv2/
torch — чтобы юнит-тесты гонялись без YOLO/OpenCV-стека и без запуска игры.

Здесь живут ЧИСТЫЕ функции принятия решений, которые дальше подключаются в
tools/realtime_lab.py и client/realtime_detector.py:

  • apply_demo_safe_defaults(config)   — выставляет безопасный пресет флагов;
  • is_demo_safe_requested(config)     — определяет, включён ли demo-safe
                                         (env DEMO_SAFE / поле конфига);
  • is_killfeed_only_unreliable(event) — ненадёжный killfeed-only фраг;
  • trade_event_demo_safe_ok(event)    — можно ли озвучивать trade_kill;
  • engagement_demo_safe_ok(event)     — можно ли озвучивать engagement;
  • SpatialDebounce                     — гашение повторов smoke/molly рядом.

Все пороги вынесены в константы рядом — их легко крутить, не трогая логику.
"""

from __future__ import annotations

import math
import os
import random
from typing import Any

# ── Пороги demo-safe ─────────────────────────────────────────────────────────
# killfeed-only фраг озвучиваем, только если сторона подтверждена очень уверенно.
# 0.85 строже общего SIDE_CONFIDENCE_RELIABLE (0.80): на защите цена ошибки выше.
KILLFEED_ONLY_MIN_CONFIDENCE = 0.85

# Итерация 2/3: player_killed озвучиваем только при очень высокой уверенности
# стороны И сильном ВИЗУАЛЬНОМ подтверждении. По сессии 19:27 фраг с
# alive_delta + слабым экраном (econf=0.216, duel=false) дал wrong
# «наш выигрывает дуэль» — поэтому alive_delta больше НЕ является самостоятельным
# основанием для эмоциональной kill-реплики.
KILL_VOICE_MIN_CONFIDENCE = 0.90
# Порог «сторона известна достаточно для болельщицкой реакции» (наш/нас).
SIDE_KNOWN_CONFIDENCE = 0.80
# Сильное подтверждение фрага по экрану (итерация 3).
KILL_HIGHLIGHT_MIN_STRENGTH = 0.25     # pov_highlight засчитываем только при силе >=0.25
KILL_DUEL_MIN_FRAMES = 4               # screen_has_duel + кадры врага
KILL_DUEL_MIN_ENEMY_CONF = 0.65        # + уверенность детекции врага

# Death-in-combat: если смерть рядом с недавним контактом — говорим «в замесе»,
# но НЕ утверждаем размен (итерация 3).
DEATH_IN_COMBAT_WINDOW_SEC = 3.0

# Safe-tension слой (итерация 3) — ОТКЛЮЧЁН в demo-defense (итерация 4):
# давал абстрактные «водяные» реплики (mute/wrong). Константы оставлены для
# совместимости с safe_tension_allowed(), но в demo-safe слой выключен.
SAFE_TENSION_MIN_SILENCE_SEC = 20.0
SAFE_TENSION_COOLDOWN_SEC = 20.0
SAFE_TENSION_ROUND_START_GUARD_SEC = 10.0
SAFE_TENSION_POST_COMBAT_QUIET_SEC = 5.0
SAFE_TENSION_ACTIVITY_WINDOW_SEC = 25.0

# ── Demo-defense (итерация 4) ────────────────────────────────────────────────
# Свежесть запомненной позиции (last_good_position_context).
POSITION_FRESHNESS_SEC = 8.0
# tactical_contact: озвучиваем контакт (НЕ фраг) из сильных, но не подтверждённых
# как kill сигналов. Пороги ослаблены (итерация 5), чтобы не пропускать важные
# контакты, но без утверждения убийства.
TACTICAL_CONTACT_MIN_ENEMY_CONF = 0.65
TACTICAL_CONTACT_MAX_CENTER_DIST = 0.30
TACTICAL_CONTACT_COOLDOWN_SEC = 6.0
TACTICAL_CONTACT_SCREEN_MIN_FRAMES = 3
TACTICAL_CONTACT_SCREEN_MIN_CONF = 0.60
# killfeed-tempo: несколько killfeed-only фрагов в окне → нейтральная реплика.
KILLFEED_TEMPO_WINDOW_SEC = 5.0
KILLFEED_TEMPO_MIN_KILLS = 2
KILLFEED_TEMPO_COOLDOWN_SEC = 10.0
# round_start_candidate: похоже на новый раунд/резкую смену фазы.
ROUND_START_COOLDOWN_SEC = 20.0
# Anti-repeat: один и тот же ТОЧНЫЙ текст не повторяем в этом окне (итерация 6: 60 c).
EXACT_REPEAT_WINDOW_SEC = 60.0
# Кулдауны по категориям реплик. killfeed_tempo — отключён полностью (огромный
# кулдаун = практически никогда). death/kill — без кулдауна (важные моменты).
CATEGORY_COOLDOWN_SEC = {
    "movement": 15.0,
    "contact": 8.0,
    "death_generic": 8.0,
    "trade": 6.0,
    "pov_kill": 5.0,
    "utility": 8.0,
    "killfeed_tempo": 1e9,   # disabled entirely
    "round_start": 20.0,
    "death": 0.0,
    "kill": 0.0,
}
# movement: осторожный комментарий по смене зоны (whitelist Dust2).
MOVEMENT_MAX_TRANSITION_SEC = 8.0
MOVEMENT_COOLDOWN_SEC = 12.0
MOVEMENT_POST_COMBAT_QUIET_SEC = 5.0

# Зоны, которые НЕ считаем известными.
_UNKNOWN_ZONES = {"", "неизвестно", "unknown", "none"}


def _norm_zone(zone: Any) -> str:
    z = str(zone or "").strip().lower()
    return "" if z in _UNKNOWN_ZONES else z


def zone_locative(zone: Any) -> str:
    """Зона в локативе для речи: «на миду», «в тоннеле», «на кэтволке».
    Неизвестная зона → '' (фраза строится без зоны)."""
    z = _norm_zone(zone)
    if not z:
        return ""
    table = {
        "мид": "на миду", "топ мид": "на миду", "кт мид": "на КТ-миду",
        "кэтволк": "на кэтволке",
        "шорт": "на шорте",
        "лонг": "на лонге",
        "тоннель": "в тоннеле", "танел": "в тоннеле", "тоннели б": "в тоннеле", "туннель": "в тоннеле",
        "ловер": "в ловере",
        "а сайт": "на А", "плент а": "на А",
        "б сайт": "на Б", "плент б": "на Б",
        "сити": "в сити",
        "пальма": "у пальмы",
        "машина": "у машины",
        "суицид": "на суициде",
        "т спаун": "на Т-спауне", "ct спаун": "на КТ-спауне",
    }
    return table.get(z, "")


def zone_direction(zone: Any) -> str:
    """Зона как направление движения: «через мид», «к кэтволку», «в тоннель»."""
    z = _norm_zone(zone)
    if not z:
        return ""
    table = {
        "мид": "через мид", "топ мид": "через мид", "кт мид": "через КТ-мид",
        "кэтволк": "к кэтволку",
        "шорт": "к шорту",
        "лонг": "на лонг",
        "тоннель": "в тоннель", "танел": "в тоннель", "тоннели б": "в тоннель",
        "ловер": "в ловер",
        "а сайт": "ближе к А", "плент а": "ближе к А",
        "б сайт": "ближе к Б", "плент б": "ближе к Б",
        "сити": "в сити",
    }
    return table.get(z, "")


# Whitelist переходов зон для movement-комментариев (Dust2). Ключи нормализованы.
MOVEMENT_WHITELIST: set[tuple[str, str]] = {
    ("мид", "кэтволк"),
    ("кэтволк", "шорт"),
    ("тоннель", "б сайт"), ("танел", "б сайт"), ("тоннели б", "б сайт"),
    ("т спаун", "тоннель"), ("т спаун", "танел"),
    ("сити", "мид"), ("кт мид", "мид"),
    ("шорт", "а сайт"),
}


def movement_transition_allowed(prev_zone: Any, zone: Any) -> bool:
    """Разрешён ли movement-комментарий для перехода prev→zone (whitelist)."""
    p, z = _norm_zone(prev_zone), _norm_zone(zone)
    if not p or not z or p == z:
        return False
    return (p, z) in MOVEMENT_WHITELIST


def qualifies_tactical_contact(event: dict, has_zone: bool = False) -> bool:
    """
    Можно ли превратить заглушённое событие в tactical_contact (контакт/опасность,
    НЕ фраг). Источники: сильный engagement (не прошедший по stable_enemy_count)
    или screen_contact-фраг без подтверждения kill.
    """
    et = str(event.get("event_type") or "")
    d = event.get("details") if isinstance(event.get("details"), dict) else {}
    if et in {"engagement", "ongoing_fight", "saw_enemy"}:
        # Ослабленные пороги (итерация 5): достаточно ОДНОГО сильного признака,
        # чтобы не пропускать важные контакты. Но это только «опасность», не kill.
        strong = (
            _safe_float(d.get("enemy_best_conf")) >= TACTICAL_CONTACT_MIN_ENEMY_CONF
            or int(_safe_float(d.get("stable_enemy_count"))) >= 1
            or int(_safe_float(d.get("screen_enemy_frames"))) >= TACTICAL_CONTACT_SCREEN_MIN_FRAMES
        )
        if not strong:
            return False
        # Слишком далеко от центра экрана — мимолётный край кадра, пропускаем.
        if _safe_float(d.get("center_dist_norm"), 0.0) > TACTICAL_CONTACT_MAX_CENTER_DIST and not d.get("near_crosshair"):
            return False
        return True
    if et == "player_killed":
        # screen_contact с видимым врагом, но kill НЕ подтверждён.
        if str(d.get("viewpoint") or "") != "screen_contact":
            return False
        if not d.get("screen_enemy_visible"):
            return False
        if int(_safe_float(d.get("screen_enemy_frames"))) < TACTICAL_CONTACT_SCREEN_MIN_FRAMES:
            return False
        if _safe_float(d.get("screen_enemy_conf")) < TACTICAL_CONTACT_SCREEN_MIN_CONF:
            return False
        return True
    return False


def build_round_state(
    score_t: Any = None, score_ct: Any = None,
    alive_t: Any = None, alive_ct: Any = None,
) -> dict:
    """
    Честное описание доступности данных для исхода раунда (итерация 4, задача 7).
    Если round_outcomes пуст — этот словарь объясняет ПОЧЕМУ.
    """
    score_available = score_t is not None and score_ct is not None
    alive_available = alive_t is not None and alive_ct is not None
    outcome_available = score_available or alive_available
    if score_available:
        reason = "score_tracked"
    elif alive_available:
        reason = "alive_only_no_score"
    else:
        reason = "score_and_alive_unavailable"
    return {
        "score_available": bool(score_available),
        "alive_available": bool(alive_available),
        "outcome_available": bool(outcome_available),
        "reason": reason,
    }

# Engagement (контакт без убийства) — пороги ужесточены (итерация 2).
ENGAGEMENT_MIN_ENEMY_CONF = 0.70
ENGAGEMENT_MAX_CENTER_DIST = 0.25
ENGAGEMENT_MIN_STABLE_ENEMIES = 1
# Кулдауны (используются в Realtime Lab, держим рядом с порогами).
ENGAGEMENT_VOICE_COOLDOWN_SEC = 6.0
ENGAGEMENT_AFTER_COMBAT_QUIET_SEC = 2.0
# Дедупликация смерти: одна смерть не комментируется дважды (we_died vs
# player_killed pov_visible_death) в этом окне.
DEATH_DEDUP_WINDOW_SEC = 3.0
# Максимальный разрыв для размена в demo-safe.
TRADE_MAX_GAP_SEC = 3.0

# Spatial debounce для smoke/molly: повтор того же типа гранаты рядом и недавно
# считается дублем (track_id «прыгает» из-за churn трекера).
SMOKE_MOLLY_DEBOUNCE_RADIUS_PX = 140.0   # ~120–160 px по ТЗ
SMOKE_MOLLY_DEBOUNCE_WINDOW_SEC = 3.0    # ~2–4 с по ТЗ

# Методы атрибуции стороны, которые считаем «подтверждением по OCR».
_OCR_SIDE_METHODS = {"ocr", "ocr_nick"}

# Обязательные поля end-to-end латентности в карточке комментария (задача 7).
# Единый источник правды: и Realtime Lab, и тесты ссылаются на этот набор.
LATENCY_FIELDS = (
    "detected_at",
    "comment_created_at",
    "queue_wait_ms",
    "llm_start_at",
    "llm_end_at",
    "tts_start_at",
    "tts_end_at",
    "tts_ms",
    "end_to_end_latency_ms",
    "total_done_latency_ms",
    "was_interrupted",
    "was_dropped",
    "drop_reason",
)


def new_latency_record(
    *,
    detected_at: float | None = None,
    comment_created_at: float | None = None,
    queue_wait_ms: float | None = None,
    llm_start_at: float | None = None,
    llm_end_at: float | None = None,
    was_interrupted: bool = False,
    was_dropped: bool = False,
    drop_reason: str | None = None,
) -> dict:
    """
    Заготовка latency-полей комментария. tts_* и производные (end_to_end,
    total_done) заполняются позже, когда реально стартует/завершится синтез.
    source_at и llm_ms живут в самой карточке отдельно (на других клоках/в др.
    единицах), поэтому здесь их нет — чтобы не дублировать.
    """
    return {
        "detected_at": detected_at,
        "comment_created_at": comment_created_at,
        "queue_wait_ms": queue_wait_ms,
        "llm_start_at": llm_start_at,
        "llm_end_at": llm_end_at,
        "tts_start_at": None,
        "tts_end_at": None,
        "tts_ms": None,
        "end_to_end_latency_ms": None,   # tts_start_at - detected_at
        "total_done_latency_ms": None,   # tts_end_at - detected_at
        "was_interrupted": bool(was_interrupted),
        "was_dropped": bool(was_dropped),
        "drop_reason": drop_reason,
    }


def is_demo_safe_requested(config: Any = None) -> bool:
    """
    Включён ли demo-safe режим. Источники (любой срабатывает):
      • переменная окружения DEMO_SAFE=1/true/yes/on;
      • поле config.demo_safe == True (UI checkbox / API / CLI).
    """
    env = str(os.getenv("DEMO_SAFE", "") or "").strip().lower()
    if env in {"1", "true", "yes", "on", "y"}:
        return True
    if config is not None:
        value = getattr(config, "demo_safe", None)
        if value is None and isinstance(config, dict):
            value = config.get("demo_safe")
        if bool(value):
            return True
    return False


def _allow_deepseek_in_demo_safe() -> bool:
    """
    demo-safe по умолчанию переключает LLM на template (нет сети — нет
    галлюцинаций и задержек). Вернуть DeepSeek можно явно:
      DEMO_SAFE_LLM=deepseek
    """
    return str(os.getenv("DEMO_SAFE_LLM", "") or "").strip().lower() == "deepseek"


def apply_demo_safe_defaults(config: Any) -> Any:
    """
    Выставляет безопасный пресет флагов на объекте конфигурации (мутирует и
    возвращает его же). Работает и с pydantic-моделью StartConfig, и с любым
    объектом-с-атрибутами, и со словарём.

    Поведение demo-safe (см. ТЗ задачи 1):
      • llm_mode=template (если явно не запрошен DeepSeek);
      • fast_event_templates=True;
      • tts_verbosity ∈ {minimal, balanced} (по умолчанию balanced);
      • comment_saw_enemy=False;
      • filler/scene_calm выключены.
    """
    def _set(name: str, value: Any) -> None:
        if isinstance(config, dict):
            config[name] = value
        else:
            setattr(config, name, value)

    def _get(name: str, default: Any = None) -> Any:
        if isinstance(config, dict):
            return config.get(name, default)
        return getattr(config, name, default)

    _set("demo_safe", True)

    # LLM: template по умолчанию; DeepSeek — только по явному запросу.
    if _get("llm_mode", "deepseek") == "deepseek" and not _allow_deepseek_in_demo_safe():
        _set("llm_mode", "template")
    _set("fast_event_templates", True)

    # Озвучка: минимум лишней болтовни.
    if _get("tts_verbosity", "balanced") not in {"minimal", "balanced"}:
        _set("tts_verbosity", "balanced")

    # Выключаем рискованные источники комментариев.
    _set("comment_saw_enemy", False)
    _set("use_fillers", False)
    return config


def is_killfeed_only_unreliable(event: dict) -> bool:
    """
    True, если событие — это «фраг только из killfeed» без надёжных подтверждений.

    Ненадёжно, когда ОДНОВРЕМЕННО:
      • viewpoint == "killfeed_only" (нет POV-картинки боя);
      • нет подтверждения по OCR (side_method не ocr/ocr_nick);
      • нет POV-подтверждения (красная рамка / pov_confirmed);
      • нет alive-delta подтверждения;
      • side_confidence < KILLFEED_ONLY_MIN_CONFIDENCE (0.85).

    Любое из подтверждений делает событие надёжным (False).
    """
    details = event.get("details") if isinstance(event.get("details"), dict) else {}
    if str(details.get("viewpoint") or "") != "killfeed_only":
        return False
    if str(details.get("side_method") or "") in _OCR_SIDE_METHODS:
        return False
    if details.get("pov_highlight") or details.get("pov_confirmed"):
        return False
    if details.get("alive_delta_confirmed") or details.get("alive_victim_side") in {"CT", "T"}:
        return False
    conf = details.get("side_confidence")
    if conf is not None:
        try:
            if float(conf) >= KILLFEED_ONLY_MIN_CONFIDENCE:
                return False
        except (TypeError, ValueError):
            pass
    return True


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def player_killed_demo_safe_ok(event: dict) -> bool:
    """
    Разрешать ли озвучивать player_killed/round_winning_kill в demo-safe
    (итерация 2 — ужесточение по свежей сессии).

    Требуется ОДНОВРЕМЕННО:
      • viewpoint != killfeed_only;
      • side_confidence >= 0.90;
      • хотя бы одно сильное подтверждение:
          - pov_highlight == true;
          - или side_sources содержит pov_kill_highlight/pov_death/pov_death_highlight;
          - или alive_delta + экранный контекст (screen_enemy_frames>=1 или duel);
          - или screen_has_duel и screen_enemy_frames >= 3;
      • для screen_contact дополнительно: либо duel, либо frames>=3.
    """
    if event.get("event_type") not in {"player_killed", "round_winning_kill"}:
        return True
    d = event.get("details") if isinstance(event.get("details"), dict) else {}
    viewpoint = str(d.get("viewpoint") or "")
    if viewpoint == "killfeed_only":
        return False
    if _safe_float(d.get("side_confidence")) < KILL_VOICE_MIN_CONFIDENCE:
        return False

    sources = set(d.get("side_sources") or [])
    frames = int(_safe_float(d.get("screen_enemy_frames")))
    enemy_conf = _safe_float(d.get("screen_enemy_conf"))
    has_duel = bool(d.get("screen_has_duel"))
    highlight_ok = bool(d.get("pov_highlight")) and (
        _safe_float(d.get("pov_highlight_strength")) >= KILL_HIGHLIGHT_MIN_STRENGTH
    )
    # Итерация 3: alive_delta + слабый экран БОЛЬШЕ НЕ считается подтверждением.
    # Нужна либо реальная рамка POV (strength>=0.25), либо явный POV-источник,
    # либо настоящая дуэль на экране (duel + >=4 кадров врага + econf>=0.65).
    strong = (
        highlight_ok
        or bool(sources & {"pov_kill_highlight", "pov_death", "pov_death_highlight"})
        or (has_duel and frames >= KILL_DUEL_MIN_FRAMES and enemy_conf >= KILL_DUEL_MIN_ENEMY_CONF)
    )
    return bool(strong)


def _trade_component_strong(confidence: Any, sources: Any, viewpoint: str) -> bool:
    """Один компонент размена надёжен (итерация 3): conf>=0.90 + сильный
    POV-источник, и компонент не killfeed_only."""
    if str(viewpoint or "") == "killfeed_only":
        return False
    if _safe_float(confidence) < KILL_VOICE_MIN_CONFIDENCE:
        return False
    src = set(sources or [])
    return bool(src & {"pov_kill_highlight", "pov_death", "pov_death_highlight"})


def trade_event_demo_safe_ok(event: dict) -> bool:
    """
    Разрешать ли trade_kill в demo-safe (итерация 3 — максимально строго).

    Размен — частый источник wrong («размен честный», хотя размена не было).
    Поэтому в demo-safe он допустим ТОЛЬКО если в trade.details прокинуты
    подтверждения ОБОИХ компонентов:
      • first_side_confidence / second_side_confidence >= 0.90;
      • сильный POV-источник у каждого (pov_kill_highlight/pov_death/...);
      • ни один компонент не killfeed_only;
      • направление известно (стороны заданы и различны);
      • trade_gap_sec <= 2.5 c.
    Если компонентные confidence НЕ прокинуты (как сейчас) — возвращаем False,
    т.е. trade_kill как отдельная voiced-реплика в demo-safe отключён, а вместо
    него озвучивается подтверждённый we_died (death-in-combat).
    """
    if event.get("event_type") != "trade_kill":
        return True
    d = event.get("details") if isinstance(event.get("details"), dict) else {}

    first_side = d.get("first_killer_side")
    second_side = d.get("second_killer_side")
    if first_side not in {"CT", "T"} or second_side not in {"CT", "T"} or first_side == second_side:
        return False
    if _safe_float(d.get("trade_gap_sec"), 0.0) > 2.5:
        return False

    # Двойной OCR — историческое исключение (стороны прочитаны текстом).
    methods = {str(d.get("first_side_method") or ""), str(d.get("second_side_method") or "")}
    if methods and methods <= _OCR_SIDE_METHODS:
        return True

    first_ok = _trade_component_strong(
        d.get("first_side_confidence"), d.get("first_side_sources"), d.get("first_viewpoint"))
    second_ok = _trade_component_strong(
        d.get("second_side_confidence"), d.get("second_side_sources"), d.get("second_viewpoint"))
    return first_ok and second_ok


def engagement_demo_safe_ok(event: dict) -> bool:
    """
    Разрешать ли engagement/ongoing_fight в demo-safe (итерация 2 — строго).

    Требуется ОДНОВРЕМЕННО:
      • source == "pov_contact_start";
      • near_crosshair == true;
      • stable_enemy_count >= 1;
      • enemy_best_conf >= 0.70;
      • center_dist_norm <= 0.25.
    Кулдауны (6 с между engagement, 2 с после kill/death) проверяются на
    стороне Realtime Lab — там есть таймстемпы. Здесь — только свойства события.
    """
    if event.get("event_type") not in {"engagement", "ongoing_fight"}:
        return True
    d = event.get("details") if isinstance(event.get("details"), dict) else {}
    if str(d.get("source") or "") != "pov_contact_start":
        return False
    if not d.get("near_crosshair"):
        return False
    if int(_safe_float(d.get("stable_enemy_count"))) < ENGAGEMENT_MIN_STABLE_ENEMIES:
        return False
    if _safe_float(d.get("enemy_best_conf")) < ENGAGEMENT_MIN_ENEMY_CONF:
        return False
    if _safe_float(d.get("center_dist_norm"), 1.0) > ENGAGEMENT_MAX_CENTER_DIST:
        return False
    return True


def should_skip_duplicate_death(
    is_death_like: bool,
    now: float,
    last_death_voiced: float,
    window: float = DEATH_DEDUP_WINDOW_SEC,
) -> bool:
    """
    True, если смерть уже озвучивали недавно (we_died vs player_killed
    pov_visible_death) и повтор в окне `window` нужно заглушить.
    """
    if not is_death_like or not last_death_voiced:
        return False
    return 0.0 <= (now - last_death_voiced) <= window


def safe_tension_allowed(
    *,
    now: float,
    session_start: float,
    last_comment: float,
    last_safe_tension: float,
    last_combat: float,
    has_activity: bool,
) -> bool:
    """
    Чистая проверка тайминга для safe-tension реплики (итерация 3, задача 5):
      • игра реально идёт (has_activity);
      • не в первые ~10 c сессии/раунда;
      • давно (>=20 c) не было реплики;
      • кулдаун между safe_tension (>=20 c);
      • не сразу (>=5 c) после kill/death/trade.
    """
    if not has_activity:
        return False
    if now - session_start < SAFE_TENSION_ROUND_START_GUARD_SEC:
        return False
    if last_comment and now - last_comment < SAFE_TENSION_MIN_SILENCE_SEC:
        return False
    if last_safe_tension and now - last_safe_tension < SAFE_TENSION_COOLDOWN_SEC:
        return False
    if last_combat and now - last_combat < SAFE_TENSION_POST_COMBAT_QUIET_SEC:
        return False
    return True


def event_polarity(event: dict, player_side: str | None) -> str:
    """
    Кому выгодно событие с точки зрения команды основного игрока.

    Возвращает: "our_positive" | "our_negative" | "trade" | "neutral" | "unknown".
    «наш/нас» произносим только при our_positive/our_negative; при unknown в
    demo-safe лучше молчать, а не выдавать нейтральное «где-то прошёл фраг».
    """
    et = str(event.get("event_type") or "")
    d = event.get("details") if isinstance(event.get("details"), dict) else {}
    if et == "we_died":
        return "our_negative"
    if et == "trade_kill":
        return "trade"
    if et in {"engagement", "ongoing_fight"}:
        return "neutral"
    if et in {"player_killed", "round_winning_kill"}:
        if player_side not in {"CT", "T"}:
            return "unknown"
        if _safe_float(d.get("side_confidence")) < SIDE_KNOWN_CONFIDENCE:
            return "unknown"
        killer = d.get("killer_side")
        victim = d.get("victim_side")
        if killer not in {"CT", "T"} or victim not in {"CT", "T"}:
            return "unknown"
        if killer == player_side:
            return "our_positive"
        if victim == player_side:
            return "our_negative"
        return "unknown"
    return "neutral"


# ── Demo-safe ЖИВЫЕ шаблоны (итерация 3) ─────────────────────────────────────
# Кастер болеет за нашу команду, говорит по-человечески. Короткие фразы (5–10
# слов). БЕЗ техничных слов и БЕЗ «основной игрок»/«дуэль»/«размен», если факт
# не подтверждён жёстко.
DEMO_SAFE_TEMPLATES: dict[str, list[str]] = {
    # Наш фраг — радость (без слова «дуэль»: не всегда это дуэль)
    "our_positive": [
        "Есть! Забрали, отличный момент!",
        "Красава, минус у них!",
        "Вот это нужно, забираем!",
        "Хорошо! Соперник падает.",
        "Да! Отличный фраг от наших.",
        "Чисто сработали, минус у них!",
        "Отлично, снимаем соперника!",
    ],
    # Погиб игрок нашей команды — досада (без «основной игрок»)
    "our_negative": [
        "Ох, нас сняли. Обидно.",
        "Жаль, нашего забирают.",
        "Плохо, минус у нас.",
        "Нас наказали, неприятный момент.",
        "Эх, не выжили в этом моменте.",
        "Досадно, теряем игрока.",
    ],
    # we_died / pov_confirmed_death без зоны/контекста — эмоциональная потеря
    "death_plain": [
        "Ай-ай-ай... нас снимают, обидный момент.",
        "Эх, нашего забрали, неприятная потеря.",
        "Нас наказывают, тяжёлый момент.",
        "Ох, нас сняли. Очень обидно.",
        "Жаль, нашего забирают.",
    ],
    # we_died: зона известна + был контакт (использует {loc}/{loc_cap})
    "death_zone_contact": [
        "Ох, нас забрали {loc}.",
        "Жаль, {loc} нас наказали.",
        "{loc_cap} не выживаем, обидно.",
        "Нас снимают после контакта {loc}.",
    ],
    # we_died: зона известна, контакта не было
    "death_zone": [
        "Ох, нас сняли {loc}.",
        "Жаль, теряем игрока {loc}.",
        "Минус у нас {loc}.",
    ],
    # we_died: возможен размен (но НЕ утверждаем жёстко) — low confidence
    "death_trade": [
        "Похоже на размен, но момент спорный.",
        "Ответ, кажется, был рядом, но мы падаем.",
    ],
    # Подтверждённый размен (high/medium) — говорим прямо и живо.
    "trade_high": [
        "Размен! Наш ответил, но сам падает.",
        "Есть размен! Забрали соперника, но потеряли своего.",
        "Вышел размен один в один.",
        "Ответ есть, но нас тоже забрали.",
    ],
    "trade_low": [
        "Похоже на размен, но момент спорный.",
    ],
    # POV-фраг основного игрока — high confidence (эмоционально!).
    "pov_kill_high": [
        "Есть! Наш забирает соперника!",
        "Красава! Отличный фраг!",
        "Вот это выстрел! Минус у них!",
        "Отлично! Забираем контакт!",
        "Да! Снял врага, красиво сработали!",
    ],
    # POV-фраг — medium (осторожно, но живо).
    "pov_kill_medium": [
        "Похоже, наш забирает контакт!",
        "Кажется, фраг за нами!",
        "Есть контакт — похоже, соперник падает!",
    ],
    # Смерть после контакта (с зоной {loc}/{loc_cap}) — эмоционально.
    "death_after_contact": [
        "Контакт был близко, и нас забрали.",
        "Не выживаем после контакта, очень обидно.",
        "Соперник оказался быстрее, нас снимают.",
    ],
    "death_after_contact_zone": [
        "{loc_cap} контакт, и нас забрали.",
        "Контакт {loc}, и нас не спасают.",
    ],
    # Смерть после смещения ({dir}).
    "death_after_movement": [
        "После смещения {dir} нас встречают.",
        "На выходе {dir} нас забирают.",
    ],
    # Контакт без убийства — напряжение, без «дуэль» и без утверждения фрага
    "engagement": [
        "Контакт близко, аккуратнее!",
        "Сейчас опасно, соперник рядом.",
        "Враг рядом, ошибаться нельзя.",
    ],
    # tactical_contact: опасность/контакт по сильному сигналу (НЕ фраг!)
    "tactical_contact": [
        "Контакт рядом, аккуратно!",
        "Соперник близко, нужен фокус.",
        "Контакт рядом, не спешим.",
    ],
    "tactical_contact_zone": [
        "Контакт {loc}, аккуратно!",
        "{loc_cap} опасно, соперник рядом.",
        "{loc_cap} контакт, сейчас решается момент.",
        "{loc_cap} видим угрозу, нужен фокус.",
    ],
    # movement: осторожное смещение по карте (whitelist transition, {dir})
    "movement": [
        "Наш смещается {dir}.",
        "Идём {dir}, аккуратно.",
        "Подходим {dir}, важный контакт рядом.",
        "Выходим {dir}, нужна точность.",
    ],
    "smoke": [
        "Смок закрывает обзор, проходить сложнее.",
        "Дым мешает видеть проход.",
        "Дым встал — обзор перекрыт.",
    ],
    "molly": [
        "Молотов отрезает путь, ждём.",
        "Огонь не даёт пройти дальше.",
        "Пламя закрывает проход, придётся ждать.",
    ],
    # Исход раунда — только при надёжном сигнале (см. RoundOutcomeMonitor).
    "round_won": [
        "Урааа! Раунд за нами, отлично дожали!",
        "Есть! Победа в раунде, красавцы!",
        "Вот это концовка! Раунд наш!",
        "Отлично! Забираем раунд, мощно сыграли!",
    ],
    "round_lost": [
        "Эх... раунд отдаём, очень обидно.",
        "Увы, этот раунд за соперником.",
        "Ай-ай-ай... проигрываем раунд, неприятная концовка.",
        "Жаль, не дожали — раунд уходит сопернику.",
    ],
    "round_unknown": [
        "Похоже, раунд завершён.",
    ],
    # killfeed-tempo: несколько фрагов в ленте за короткое окно — нейтрально про
    # темп, БЕЗ утверждения «наш убил» (стороны ненадёжны).
    "killfeed_tempo": [
        "По фрагам пошёл быстрый обмен, раунд ускоряется.",
        "На карте проходят фраги, ситуация меняется.",
        "Темп растёт — соперники активно обмениваются.",
        "Идёт серия фрагов, раунд раскачивается.",
    ],
    # round_start_candidate: похоже на новый эпизод (без утверждения счёта).
    "round_start_candidate": [
        "Пошёл новый эпизод, смотрим за нашим игроком.",
        "Команды снова входят в раунд.",
        "Похоже, начинается новый эпизод.",
        "Новый отрезок, наш игрок берёт темп.",
    ],
    # Нейтральный безопасный фолбэк (минимальный, не водянистый).
    "neutral": [
        "Идёт борьба за раунд.",
        "Команды обмениваются ударами.",
    ],
}

# Запрещённые в demo-safe репликах подстроки (нижний регистр). Если фраза их
# содержит — это технический/негуманный язык или недоказанное утверждение,
# заменяем нейтральным шаблоном.
DEMO_SAFE_BANNED_PHRASES = (
    "pov",
    "основн",            # «основной игрок» — звучит не по-человечески
    "killfeed",
    "киллфид",
    "килфид",
    "видимый бой",
    "в кадре",
    "на сервере",
    "где-то",
    "на другом конце карты",
    "кто-то",
    "первый фраг",
    "ещё один минус",
    "еще один минус",
    "фраг прошёл",
    "фраг прошел",
    "смотрим за тиммейтами",
    "прямо на экране",
    "в прицеле",
    "в голову",
    "дуэл",              # «дуэль/дуэли» — не утверждаем, если её не было
    "обоюдная потеря",
    "размен честн",
    # ПРИМ.: «размен один в один» РАЗРЕШЁН с итер.6 — possible_trade подтверждается.
    # route/filler bad words
    "позици",
    "информаци",
    "пуш",
    "выходят",
    "выходит",
    "занимают",
    "занимает",
    "читают",
    "читает",
    "перестроени",
    # ── Итерация 4: «водяные» фразы старого safe_tension (запрещены) ──
    "важный отрезок",
    "пауза напряжённая",
    "пауза напряженная",
    "не отдать лишнего",
    "становится напряжённее",
    "становится напряженнее",
    "может решиться одним",
    "точный выход",
    "темп держится",
    "темп не спадает",
    "ситуация нервная",
    "ошибка дорого",
    "ждём развязки",
    "ждем развязки",
    # ── Итерация 6: killfeed-tempo «общие» фразы (запрещены) ──
    "на карте проходят фраги",
    "на карте фраг",
    "темп растёт",
    "темп растет",
    "соперники активно обмениваются",
    "идёт серия фрагов",
    "идет серия фрагов",
    "раунд раскачивается",
    "по фрагам пошёл",
    "по фрагам пошел",
    "раунд ускоряется",
    "ситуация меняется",
    "новый отрезок",
    "ситуация спорная",
    # ── Итерация 8: LLM-мусор (DeepSeek выдавал в свободном режиме) ──
    "кто кого",
    "фраг прошёл",
    "фраг прошел",
    "замес",
    "темп нарастает",
    "бой набирает обороты",
    "покажет повтор",
    "на карте проходит",
    "держим темп",
    "держим давление",
    "заруба",
    "набирает обороты",
)


def contains_banned_phrase(text: str | None) -> bool:
    """True, если в реплике есть запрещённая для demo-safe техничная фраза."""
    if not text:
        return False
    low = " ".join(str(text).split()).lower()
    return any(bad in low for bad in DEMO_SAFE_BANNED_PHRASES)


# Слова-зоны (для контроля «не называть зону при radar_fixed=false»).
ZONE_WORDS = (
    "кэтволк", "катволк", "мид", "шорт", "лонг", "тоннел", "танел", "ловер",
    "сити", "а сайт", "б сайт", "плент", "пальма", "суицид", "кт-мид", "кт мид",
)
# Слова про итог раунда (win/loss) — нельзя без round_outcome.
WINLOSS_WORDS = (
    "раунд за нами", "раунд наш", "раунд в нашу", "раунд отдал", "раунд уход",
    "победа в раунде", "проигрываем раунд", "выигрываем раунд", "забираем раунд",
)


def text_mentions_zone(text: str | None) -> bool:
    low = " ".join(str(text or "").split()).lower()
    return any(z in low for z in ZONE_WORDS)


def text_mentions_winloss(text: str | None) -> bool:
    low = " ".join(str(text or "").split()).lower()
    return any(w in low for w in WINLOSS_WORDS)


def sanitize_comment_text(
    text: str | None,
    *,
    zone_voice_allowed: bool = True,
    round_outcome_present: bool = False,
) -> str | None:
    """
    Санитайзер реплики (особенно из свободного LLM/DeepSeek). Возвращает None,
    если реплику НАДО заменить безопасным шаблоном (fallback), иначе сам text.

    Блокирует:
      • запрещённые фразы (кто кого / фраг прошёл / замес / ...);
      • названия зон, если зона озвучивать нельзя (radar_fixed=false);
      • win/loss раунда, если нет подтверждённого round_outcome.
    """
    if not text or not str(text).strip():
        return None
    if contains_banned_phrase(text):
        return None
    if (not zone_voice_allowed) and text_mentions_zone(text):
        return None
    if (not round_outcome_present) and text_mentions_winloss(text):
        return None
    return text


def _pick_variant(pool: list[str], recent_texts: list[str] | None) -> str:
    """Случайный вариант из пула с анти-повтором: не берём прошлую реплику."""
    if not pool:
        return ""
    recent = [t for t in (recent_texts or []) if t]
    last = recent[-1] if recent else None
    options = [p for p in pool if p != last] or pool
    return random.choice(options)


def _format_zone(phrase: str, zone: Any) -> str:
    """Подставляет {loc}/{loc_cap}/{dir} по зоне. Если плейсхолдер не
    раскрывается (зона неизвестна) — вернёт пустую строку (нельзя использовать)."""
    loc = zone_locative(zone)
    direction = zone_direction(zone)
    needs_loc = "{loc}" in phrase or "{loc_cap}" in phrase
    needs_dir = "{dir}" in phrase
    if needs_loc and not loc:
        return ""
    if needs_dir and not direction:
        return ""
    out = phrase.replace("{loc_cap}", (loc[:1].upper() + loc[1:]) if loc else "")
    out = out.replace("{loc}", loc)
    out = out.replace("{dir}", direction)
    return " ".join(out.split()).strip()


def demo_safe_template(
    event: dict,
    player_side: str | None,
    recent_texts: list[str] | None = None,
    *,
    in_combat: bool = False,
    context: dict | None = None,
) -> str:
    """
    Живой demo-safe шаблон для ОЗВУЧИВАЕМОГО события (болеем за команду).

    context (опц.): {"zone": str, "after_contact": bool, "possible_trade": bool}
    — даёт конкретику по зоне/контакту (death_context, tactical_context).
    """
    et = str(event.get("event_type") or "")
    d = event.get("details") if isinstance(event.get("details"), dict) else {}
    ctx = context or {}
    zone = ctx.get("zone") or d.get("zone") or d.get("player_zone")
    after_contact = bool(ctx.get("after_contact") or in_combat)
    possible_trade = bool(ctx.get("possible_trade"))
    confidence = str(ctx.get("confidence") or d.get("confidence") or "")
    after_movement = bool(ctx.get("after_movement"))
    incident_type = str(ctx.get("incident_type") or "")
    text = ""

    # ── Итерация 7: РАЗМЕН имеет абсолютный приоритет ────────────────────────
    # Если possible_trade в любом виде (event_type / context) — ВСЕГДА говорим
    # про размен, никогда про «Контакт близко / аккуратнее».
    if et == "possible_trade" or incident_type == "possible_trade" or possible_trade:
        pool = "trade_high" if confidence in {"high", "medium"} else "trade_low"
        text = _pick_variant(DEMO_SAFE_TEMPLATES[pool], recent_texts)
        if not contains_banned_phrase(text):
            return text

    # ── Итерация 6: incident-события (IncidentAggregator) ────────────────────
    if et == "pov_confirmed_kill" or incident_type == "pov_confirmed_kill":
        pool = "pov_kill_high" if confidence == "high" else "pov_kill_medium"
        text = _pick_variant(DEMO_SAFE_TEMPLATES[pool], recent_texts)
    elif et == "possible_trade":
        pool = "trade_high" if confidence in {"high", "medium"} else "trade_low"
        text = _pick_variant(DEMO_SAFE_TEMPLATES[pool], recent_texts)
    elif et == "contact_then_death":
        if after_movement and zone_direction(zone):
            text = _format_zone(_pick_variant(DEMO_SAFE_TEMPLATES["death_after_movement"], recent_texts), zone)
        if not text and zone_locative(zone):
            text = _format_zone(_pick_variant(DEMO_SAFE_TEMPLATES["death_after_contact_zone"], recent_texts), zone)
        if not text:
            text = _pick_variant(DEMO_SAFE_TEMPLATES["death_after_contact"], recent_texts)
    elif et in {"we_died", "pov_confirmed_death"}:
        # Приоритет: возможный размен → зона+контакт → зона → простая смерть.
        if possible_trade:
            text = _pick_variant(DEMO_SAFE_TEMPLATES["death_trade"], recent_texts)
        elif zone_locative(zone) and after_contact:
            text = _format_zone(_pick_variant(DEMO_SAFE_TEMPLATES["death_zone_contact"], recent_texts), zone)
        elif zone_locative(zone):
            text = _format_zone(_pick_variant(DEMO_SAFE_TEMPLATES["death_zone"], recent_texts), zone)
        if not text:
            text = _pick_variant(DEMO_SAFE_TEMPLATES["death_plain"], recent_texts)
    elif et == "tactical_contact":
        if zone_locative(zone):
            text = _format_zone(_pick_variant(DEMO_SAFE_TEMPLATES["tactical_contact_zone"], recent_texts), zone)
        if not text:
            text = _pick_variant(DEMO_SAFE_TEMPLATES["tactical_contact"], recent_texts)
    elif et == "movement":
        text = _format_zone(_pick_variant(DEMO_SAFE_TEMPLATES["movement"], recent_texts), zone)
        if not text:
            text = _pick_variant(DEMO_SAFE_TEMPLATES["tactical_contact"], recent_texts)
    elif et == "killfeed_tempo":
        text = _pick_variant(DEMO_SAFE_TEMPLATES["killfeed_tempo"], recent_texts)
    elif et == "round_start_candidate":
        text = _pick_variant(DEMO_SAFE_TEMPLATES["round_start_candidate"], recent_texts)
    elif et in {"round_outcome", "round_end_unknown"}:
        # Поддерживаем оба поля результата раунда: result и outcome.
        result = str(d.get("result") or "")
        outcome = str(d.get("outcome") or "")
        if result == "win" or outcome == "round_won":
            pool = "round_won"
        elif result == "loss" or outcome == "round_lost":
            pool = "round_lost"
        else:
            pool = "round_unknown"
        text = _pick_variant(DEMO_SAFE_TEMPLATES[pool], recent_texts)
    elif et == "trade_kill":
        text = _pick_variant(DEMO_SAFE_TEMPLATES["neutral"], recent_texts)
    elif et in {"engagement", "ongoing_fight"}:
        text = _pick_variant(DEMO_SAFE_TEMPLATES["engagement"], recent_texts)
    elif et == "smoke_deployed":
        text = _pick_variant(DEMO_SAFE_TEMPLATES["smoke"], recent_texts)
    elif et == "molly_deployed":
        text = _pick_variant(DEMO_SAFE_TEMPLATES["molly"], recent_texts)
    elif et in {"player_killed", "round_winning_kill"}:
        polarity = event_polarity(event, player_side)
        if polarity == "our_positive":
            text = _pick_variant(DEMO_SAFE_TEMPLATES["our_positive"], recent_texts)
        elif polarity == "our_negative":
            text = _pick_variant(DEMO_SAFE_TEMPLATES["our_negative"], recent_texts)
        else:
            text = _pick_variant(DEMO_SAFE_TEMPLATES["neutral"], recent_texts)
    else:
        text = _pick_variant(DEMO_SAFE_TEMPLATES["neutral"], recent_texts)

    # Финальная страховка: техничная/водяная фраза → нейтрализуем.
    if not text or contains_banned_phrase(text):
        text = _pick_variant(DEMO_SAFE_TEMPLATES["neutral"], recent_texts)
    return text


class SpatialDebounce:
    """
    Пространственный дебаунс повторяющихся событий одного типа.

    Поверх существующей track_id-логики: даже если трекер выдал НОВЫЙ track_id
    для того же визуального дыма/молотова, событие подавляется, если рядом
    (в радиусе radius_px) уже было такое же событие за последние window_sec.

    Состояние — список последних (x, y, ts) на каждый тип события. Память
    самоочищается по окну времени, так что список не растёт.
    """

    def __init__(
        self,
        radius_px: float = SMOKE_MOLLY_DEBOUNCE_RADIUS_PX,
        window_sec: float = SMOKE_MOLLY_DEBOUNCE_WINDOW_SEC,
    ) -> None:
        self.radius_px = float(radius_px)
        self.window_sec = float(window_sec)
        self._history: dict[str, list[tuple[float, float, float]]] = {}

    def should_emit(self, event_type: str, x: float, y: float, ts: float) -> bool:
        """
        Вернуть True, если событие НЕ дубль (можно эмитить), False — если рядом
        недавно уже было такое же (нужно подавить). При True координата
        запоминается.
        """
        try:
            x = float(x)
            y = float(y)
            ts = float(ts)
        except (TypeError, ValueError):
            return True  # без координат не дедупим

        bucket = self._history.setdefault(event_type, [])
        # Чистим протухшие записи.
        bucket[:] = [item for item in bucket if ts - item[2] <= self.window_sec]

        for px, py, pts in bucket:
            if math.hypot(x - px, y - py) <= self.radius_px and 0 <= ts - pts <= self.window_sec:
                return False  # дубль рядом и недавно

        bucket.append((x, y, ts))
        return True

    def reset(self) -> None:
        self._history.clear()


class RoundOutcomeMonitor:
    """
    Надёжная детекция исхода раунда (итерация 3, задача 6).

    Сигналы по убыванию надёжности:
      1) Изменение СЧЁТА в HUD (надёжно): рост score_ct → раунд за CT,
         рост score_t → раунд за T. confidence="high".
      2) Полный вайп по alive-счётчикам (средне): одна сторона перешла с >0
         в 0, другая >0 → раунд завершён, победитель = выжившая сторона.
         confidence="medium".

    Возвращает dict исхода ТОЛЬКО в момент перехода, иначе None. Если сторона
    игрока неизвестна или победитель не определён — outcome="round_unknown"
    (в demo-safe это НЕ озвучивается как победа/поражение).
    """

    def __init__(self) -> None:
        self._score_t: int | None = None
        self._score_ct: int | None = None
        self._alive_t: int | None = None
        self._alive_ct: int | None = None
        self._round_open = True  # есть ли «живой» раунд для alive-детекта

    @staticmethod
    def _as_int(value: Any) -> int | None:
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _make(self, winner, player_side, confidence, source,
              score_before, score_after, ts) -> dict:
        if winner in {"CT", "T"} and player_side in {"CT", "T"}:
            outcome = "round_won" if winner == player_side else "round_lost"
            winner_side = winner
        else:
            # Победитель или сторона игрока неизвестны → не утверждаем W/L.
            outcome = "round_unknown"
            winner_side = winner if winner in {"CT", "T"} else None
        return {
            "event_type": "round_outcome",
            "outcome": outcome,
            "winner_side": winner_side,
            "player_side": player_side if player_side in {"CT", "T"} else None,
            "confidence": confidence,
            "source": source,
            "score_before": score_before,
            "score_after": score_after,
            "at": ts,
        }

    def update(
        self,
        *,
        score_t: Any = None,
        score_ct: Any = None,
        alive_t: Any = None,
        alive_ct: Any = None,
        player_side: str | None = None,
        ts: float = 0.0,
    ) -> dict | None:
        score_t = self._as_int(score_t)
        score_ct = self._as_int(score_ct)
        alive_t = self._as_int(alive_t)
        alive_ct = self._as_int(alive_ct)
        outcome: dict | None = None

        # 1. Изменение счёта — самый надёжный сигнал.
        if score_t is not None and score_ct is not None:
            if self._score_t is not None and self._score_ct is not None:
                d_t = score_t - self._score_t
                d_ct = score_ct - self._score_ct
                winner = None
                if d_ct == 1 and d_t == 0:
                    winner = "CT"
                elif d_t == 1 and d_ct == 0:
                    winner = "T"
                if winner:
                    outcome = self._make(
                        winner, player_side, "high", "score_delta",
                        (self._score_t, self._score_ct), (score_t, score_ct), ts,
                    )
                    self._round_open = True  # после засчитанного раунда — новый
            self._score_t = score_t
            self._score_ct = score_ct

        # 2. Полный вайп по alive (если счёт не сработал).
        if outcome is None and alive_t is not None and alive_ct is not None:
            prev_t, prev_ct = self._alive_t, self._alive_ct
            wipe = (alive_t == 0 and alive_ct > 0) or (alive_ct == 0 and alive_t > 0)
            genuine = prev_t is not None and prev_ct is not None and prev_t > 0 and prev_ct > 0
            if self._round_open and wipe and genuine:
                winner = "CT" if alive_t == 0 else "T"
                outcome = self._make(
                    winner, player_side, "medium", "alive_wipe", None, None, ts,
                )
                self._round_open = False
            # Новый раунд: обе стороны снова укомплектованы.
            if alive_t >= 2 and alive_ct >= 2:
                self._round_open = True
            self._alive_t = alive_t
            self._alive_ct = alive_ct

        return outcome

    def reset(self) -> None:
        self._score_t = self._score_ct = None
        self._alive_t = self._alive_ct = None
        self._round_open = True
