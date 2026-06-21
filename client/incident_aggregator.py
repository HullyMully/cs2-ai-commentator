"""
IncidentAggregator (итерация 6).

Вместо «темпа по killfeed» (который давал бред) собираем несколько realtime-
событий в один ОСМЫСЛЕННЫЙ эпизод (incident) и комментируем его по делу:

  • pov_confirmed_kill   — основной игрок реально убил врага (по экрану);
  • pov_confirmed_death  — реальная смерть POV;
  • possible_trade       — смерть + наш фраг рядом (размен);
  • contact_then_death   — смерть после контакта;
  • contact_then_kill    — контакт перешёл в наш фраг;
  • utility_contact      — смок/молли + контакт;
  • round_end_confirmed  — известен победитель раунда;
  • round_end_unknown    — раунд закончился, победитель неизвестен.

Модуль лёгкий (только стандартная библиотека) — тестируется без cv2/torch.
Главный принцип: НЕ выдумывать. Если экранных подтверждений нет — incident не
создаётся (тишина лучше «темпа»).
"""

from __future__ import annotations

from typing import Any

from client.demo_safe import _safe_float

# Окно агрегации эпизода.
INCIDENT_WINDOW_MIN_SEC = 0.8
INCIDENT_WINDOW_MAX_SEC = 3.0
# Окно поиска размена вокруг смерти (захватываем чуть шире 2.5, чтобы не терять
# реальные размены типа «наш фраг за 2.97 c до смерти»).
TRADE_WINDOW_SEC = 3.0

# POV-фраг: пороги экранного подтверждения (по сессии 11:46).
POV_KILL_HIGH_FRAMES = 5
POV_KILL_HIGH_CONF = 0.60
POV_KILL_MED_FRAMES = 3
POV_KILL_MED_CONF = 0.50
HIGHLIGHT_MIN_STRENGTH = 0.25


def _d(event: dict) -> dict:
    return event.get("details") if isinstance(event.get("details"), dict) else {}


def pov_kill_level(event: dict, locked_side: str | None) -> str | None:
    """
    Уровень уверенности POV-фрага основного игрока: "high" | "medium" | None.

    Опирается на ЭКРАННОЕ подтверждение (frames/conf/highlight), а не только на
    side_confidence killfeed (он на сжатом видео часто 0.55). Это и есть фикс
    «пропускаем явные POV-фраги».
    """
    if str(event.get("event_type") or "") not in {"player_killed", "round_winning_kill"}:
        return None
    d = _d(event)
    if d.get("killer_side") != locked_side or locked_side not in {"CT", "T"}:
        return None
    viewpoint = str(d.get("viewpoint") or "")
    frames = int(_safe_float(d.get("screen_enemy_frames")))
    econf = _safe_float(d.get("screen_enemy_conf"))
    visible = bool(d.get("screen_enemy_visible"))
    sources = set(d.get("side_sources") or [])
    highlight_flag = bool(d.get("pov_highlight"))
    strength = _safe_float(d.get("pov_highlight_strength"))
    explicit_highlight = (highlight_flag and strength >= HIGHLIGHT_MIN_STRENGTH) or ("pov_kill_highlight" in sources)
    side_conf = _safe_float(d.get("side_confidence"))

    # Базовый POV-сигнал: это вообще наш фраг по экрану/рамке (не killfeed-only).
    pov_signal = (viewpoint == "pov_visible_kill") or highlight_flag or visible or explicit_highlight
    # Итерация 8: не пропускать medium POV-фраги — достаточно одного кадра врага
    # на экране при conf>=0.45 ЛИБО слабой рамки. killfeed-only без экрана/рамки
    # по-прежнему отсекается выше (pov_signal=False).
    medium_screen = (viewpoint == "pov_visible_kill" and visible and frames >= 1 and econf >= 0.45)
    enough = (
        medium_screen
        or frames >= POV_KILL_MED_FRAMES
        or strength >= 0.15
        or (explicit_highlight and side_conf >= 0.90)
    )
    if not (pov_signal and enough):
        return None

    # HIGH: долго/уверенно видим врага, ЛИБО сильная рамка, ЛИБО рамка + conf.
    if (frames >= POV_KILL_HIGH_FRAMES and econf >= POV_KILL_HIGH_CONF) \
       or strength >= 0.25 \
       or (explicit_highlight and side_conf >= 0.90):
        return "high"
    # MEDIUM: скромнее, но POV-подтверждение есть (в т.ч. 1 кадр при conf>=0.45).
    if medium_screen or frames >= POV_KILL_MED_FRAMES or strength >= 0.15:
        return "medium"
    return None


def kill_is_screen_confirmed(event: dict, locked_side: str | None) -> bool:
    """Наш фраг подтверждён экраном/рамкой/alive-delta (НЕ чистый killfeed_only
    с side_confidence=0.55). Нужен для защиты от ложных разменов (задача 7)."""
    if pov_kill_level(event, locked_side):
        return True
    d = _d(event)
    if d.get("killer_side") != locked_side:
        return False
    if _safe_float(d.get("pov_highlight_strength")) >= 0.15:
        return True
    sources = set(d.get("side_sources") or [])
    if "alive_delta" in sources and _safe_float(d.get("side_confidence")) >= 0.85:
        return True
    if bool(d.get("screen_enemy_visible")):
        return True
    return False


def is_killfeed_only_kill(event: dict) -> bool:
    """Фраг только из ленты, без POV-подтверждения (не делаем из него наш фраг)."""
    d = _d(event)
    return str(d.get("viewpoint") or "") == "killfeed_only"


def classify_death(
    death_ts: float,
    recent_kills: list[dict],
    locked_side: str | None,
    *,
    had_contact: bool = False,
    had_movement: bool = False,
    zone: str = "",
) -> dict:
    """
    Классифицирует смерть POV в осмысленный incident.

    recent_kills — список kill-событий рядом по времени (player_killed) с полями
    details.killer_side/victim_side и source_at. На их основе:
      • если рядом есть НАШ фраг → possible_trade (размен);
      • иначе если был контакт/смещение → contact_then_death;
      • иначе → pov_confirmed_death (простая смерть).
    """
    # Итерация 8: окно размена сужено до ±2.5 c (по ТЗ), и наш фраг должен быть
    # ПОДТВЕРЖДЁН экраном — иначе «размена не было» (ложные размены из killfeed_only).
    trade_window = 2.5
    confirmed_our_kill = None
    for k in recent_kills:
        if str(k.get("event_type") or "") != "player_killed":
            continue
        kd = _d(k)
        kts = _safe_float(k.get("source_at"), _safe_float(k.get("timestamp")))
        if abs(kts - death_ts) > trade_window:
            continue
        if kd.get("killer_side") == locked_side and locked_side in {"CT", "T"}:
            if kill_is_screen_confirmed(k, locked_side):
                confirmed_our_kill = k
                break

    if confirmed_our_kill is not None:
        # Размен: наш ПОДТВЕРЖДЁННЫЙ фраг рядом со смертью.
        confidence = "high" if pov_kill_level(confirmed_our_kill, locked_side) == "high" else "medium"
        return {
            "incident_type": "possible_trade",
            "confidence": confidence,
            "possible_trade": True,
            "zone": zone,
            "comment_hint": "trade",
        }
    # Если наш фраг рядом был, но НЕ подтверждён экраном — это НЕ размен.
    if had_contact or had_movement:
        return {
            "incident_type": "contact_then_death",
            "confidence": "medium",
            "possible_trade": False,
            "after_movement": bool(had_movement and not had_contact),
            "zone": zone,
            "comment_hint": "contact_death",
        }
    return {
        "incident_type": "pov_confirmed_death",
        "confidence": "medium",
        "possible_trade": False,
        "zone": zone,
        "comment_hint": "death",
    }


def _opposite(side: str | None) -> str | None:
    if side == "CT":
        return "T"
    if side == "T":
        return "CT"
    return None


class RoundEndBannerDetector:
    """
    Детектор центрального баннера конца раунда (например «ВЫ ПОБЕДИЛИ»).

    Чистая часть — классификация ТЕКСТА (OCR). Визуальная часть (crop+OCR)
    подключается в Realtime Lab: берёт top-center crop, прогоняет OCR, сохраняет
    evidence-crop. При отсутствии OCR / непонятном тексте → round_end_unknown
    (без win/loss — не выдумываем).
    """

    # Нормализованный top-center crop баннера (по скрину 2048x1152, ВЫ ПОБЕДИЛИ).
    BANNER_CROP = (0.28, 0.72, 0.10, 0.34)  # (x1, x2, y1, y2)

    # Прямые «вы победили/проиграли» — победитель = наша/чужая сторона.
    WIN_MARKERS = ("вы победили", "you won", "you win", "победа", "victory")
    LOSS_MARKERS = ("вы проиграли", "you lost", "you lose", "поражение", "defeat")
    # Сторона-победитель по названию команды.
    CT_MARKERS = ("контр-террористы побед", "counter-terrorists win", "ct win", "защита побед")
    T_MARKERS = ("террористы побед", "terrorists win", "t win", "атака побед")

    @classmethod
    def classify_text(cls, text: str | None) -> str | None:
        """Возвращает 'CT' | 'T' | None по тексту баннера команды (без выдумки)."""
        low = " ".join(str(text or "").split()).lower()
        if not low:
            return None
        if any(m in low for m in cls.CT_MARKERS):
            return "CT"
        if any(m in low for m in cls.T_MARKERS):
            return "T"
        return None

    @classmethod
    def classify_banner(cls, text: str | None, player_side: str | None) -> dict | None:
        """
        Полная классификация баннера для round_outcome. Учитывает «вы победили/
        проиграли» (относительно нашей стороны) и названия команд.

        Возвращает {winner_side, result, confidence, ocr_text} или None, если
        текст пустой/непонятный (тогда вызывающий ставит round_end_unknown).
        """
        low = " ".join(str(text or "").split()).lower()
        if not low:
            return None
        side = player_side if player_side in {"CT", "T"} else None

        # 1) «ВЫ ПОБЕДИЛИ / ВЫ ПРОИГРАЛИ» — относительно нашей стороны.
        if any(m in low for m in cls.WIN_MARKERS):
            if side:
                return {"winner_side": side, "result": "win", "confidence": "high", "ocr_text": text}
        if any(m in low for m in cls.LOSS_MARKERS):
            if side:
                return {"winner_side": _opposite(side), "result": "loss", "confidence": "high", "ocr_text": text}

        # 2) Название команды-победителя.
        team = cls.classify_text(low)
        if team in {"CT", "T"}:
            if side:
                result = "win" if team == side else "loss"
            else:
                result = "unknown"
            return {"winner_side": team, "result": result, "confidence": "high", "ocr_text": text}
        return None


def make_round_outcome(winner_side: str | None, locked_side: str | None,
                       source: str, source_at: float, confidence: str = "high") -> dict | None:
    """Строит round_outcome, ТОЛЬКО если победитель и сторона известны."""
    if winner_side not in {"CT", "T"} or locked_side not in {"CT", "T"}:
        return None
    return {
        "event_type": "round_outcome",
        "winner_side": winner_side,
        "player_side": locked_side,
        "result": "win" if winner_side == locked_side else "loss",
        "confidence": confidence,
        "source": source,
        "source_at": round(float(source_at), 2),
    }


class IncidentAggregator:
    """
    Тонкая обёртка вокруг чистых функций + короткая память kill-событий, чтобы
    классифицировать смерть как размен/контакт. НЕ хранит тяжёлого состояния.
    """

    def __init__(self) -> None:
        self.locked_player_side: str | None = None
        self.recent_kills: list[dict] = []     # player_killed события (с source_at)

    def observe_kill(self, event: dict) -> None:
        if str(event.get("event_type") or "") == "player_killed":
            self.recent_kills.append(event)
            # держим небольшое окно
            cut = _safe_float(event.get("source_at"), _safe_float(event.get("timestamp"))) - 8.0
            self.recent_kills = [
                k for k in self.recent_kills
                if _safe_float(k.get("source_at"), _safe_float(k.get("timestamp"))) >= cut
            ][-20:]

    def kill_incident(self, event: dict) -> dict | None:
        """Если это POV-фраг основного игрока — вернуть incident, иначе None."""
        level = pov_kill_level(event, self.locked_player_side)
        if not level:
            return None
        d = _d(event)
        return {
            "incident_type": "pov_confirmed_kill",
            "confidence": level,
            "player_side": self.locked_player_side,
            "zone": str(d.get("player_zone") or ""),
            "source_at": _safe_float(event.get("source_at"), _safe_float(event.get("timestamp"))),
            "comment_hint": "pov_kill",
        }

    def death_incident(self, death_event: dict, *, had_contact: bool,
                       had_movement: bool, zone: str) -> dict:
        death_ts = _safe_float(death_event.get("source_at"), _safe_float(death_event.get("timestamp")))
        return classify_death(
            death_ts, self.recent_kills, self.locked_player_side,
            had_contact=had_contact, had_movement=had_movement, zone=zone,
        )

    def reset(self) -> None:
        self.recent_kills = []
