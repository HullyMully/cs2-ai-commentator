"""
Autonomous Broadcast Director (итерация 5).

Честный автономный слой плотности речи: комментатор говорит ЧАЩЕ, но ТОЛЬКО на
основе живых realtime-фактов (detector events, killfeed/HUD/minimap, scene
engagement, smoke/molly, we_died). Никаких заранее размеченных сценариев.

Этот модуль НЕ создаёт фактов из пустоты:
  • держит короткую память (recent kills/deaths/contacts/utility, killfeed-таймстемпы);
  • из неё выводит безопасные «темповые» события: killfeed_tempo, round_start_candidate;
  • помечает possible_trade у смерти, если рядом был фраг;
  • анти-повтор: один и тот же текст не повторяется 45 c; категории — по кулдаунам.

Модуль лёгкий (только стандартная библиотека) — тестируется без cv2/torch/fastapi.
Решение «озвучивать или молчать» остаётся за Realtime Lab; здесь — чистая логика.
"""

from __future__ import annotations

from typing import Any

from client.demo_safe import (
    CATEGORY_COOLDOWN_SEC,
    EXACT_REPEAT_WINDOW_SEC,
    KILLFEED_TEMPO_COOLDOWN_SEC,
    KILLFEED_TEMPO_MIN_KILLS,
    KILLFEED_TEMPO_WINDOW_SEC,
    ROUND_START_COOLDOWN_SEC,
    _safe_float,
)

# Сколько секунд истории держим в памяти.
MEMORY_WINDOW_SEC = 15.0
# Окно «возможного размена» вокруг смерти.
POSSIBLE_TRADE_WINDOW_SEC = 3.0


def event_category(event_type: str) -> str:
    """Категория реплики (для кулдаунов анти-повтора)."""
    et = str(event_type or "")
    # Итерация 6: incident-типы.
    if et == "pov_confirmed_kill":
        return "pov_kill"
    if et == "possible_trade":
        return "trade"
    if et in {"contact_then_death", "pov_confirmed_death"}:
        return "death_generic"
    if et == "we_died":
        return "death"
    if et in {"player_killed", "round_winning_kill", "trade_kill"}:
        return "kill"
    if et in {"engagement", "ongoing_fight", "tactical_contact", "saw_enemy"}:
        return "contact"
    if et in {"smoke_deployed", "molly_deployed"}:
        return "utility"
    if et == "movement":
        return "movement"
    if et == "killfeed_tempo":
        return "killfeed_tempo"
    if et in {"round_start_candidate", "round_outcome"}:
        return "round_start"
    return "other"


def detect_possible_trade(
    death_ts: float,
    recent_kill_ts: list[float],
    window: float = POSSIBLE_TRADE_WINDOW_SEC,
) -> bool:
    """Был ли фраг рядом со смертью (±window) — кандидат на размен (не утверждаем)."""
    if death_ts <= 0:
        return False
    return any(abs(death_ts - kt) <= window for kt in recent_kill_ts if kt > 0)


class BroadcastDirector:
    """
    Память + автономные «темповые» решения. Не озвучивает сам — возвращает
    интенты, которые Realtime Lab превращает в реплики.
    """

    def __init__(self) -> None:
        self.locked_player_side: str | None = None
        self.last_zone: str = ""
        self.prev_zone: str = ""
        self.zone_changed_at: float = 0.0
        self.recent_contacts: list[float] = []
        self.recent_kills: list[float] = []        # killfeed/kill события (ts)
        self.recent_deaths: list[float] = []
        self.recent_utility: list[float] = []
        self.last_comment_at: float = 0.0
        self.round_state: dict = {}
        # Анти-повтор.
        self._last_texts: list[tuple[str, float]] = []         # (text, ts)
        self._last_category_at: dict[str, float] = {}
        self._last_round_start_at: float = 0.0
        self._last_killfeed_tempo_at: float = 0.0

    # ── Память ───────────────────────────────────────────────────────────────
    def observe_event(self, event: dict, now: float) -> None:
        et = str(event.get("event_type") or "")
        if et == "player_killed":
            self.recent_kills.append(now)
        elif et == "we_died":
            self.recent_deaths.append(now)
        elif et in {"engagement", "ongoing_fight", "saw_enemy", "tactical_contact"}:
            self.recent_contacts.append(now)
        elif et in {"smoke_deployed", "molly_deployed"}:
            self.recent_utility.append(now)
        self._prune(now)

    def observe_zone(self, zone: str, now: float) -> None:
        zone = str(zone or "")
        if zone and zone != self.last_zone:
            self.prev_zone = self.last_zone
            self.last_zone = zone
            self.zone_changed_at = now

    def _prune(self, now: float) -> None:
        cut = now - MEMORY_WINDOW_SEC
        self.recent_contacts = [t for t in self.recent_contacts if t >= cut]
        self.recent_kills = [t for t in self.recent_kills if t >= cut]
        self.recent_deaths = [t for t in self.recent_deaths if t >= cut]
        self.recent_utility = [t for t in self.recent_utility if t >= cut]

    def match_context(self) -> dict:
        return {
            "locked_player_side": self.locked_player_side,
            "last_zone": self.last_zone,
            "prev_zone": self.prev_zone,
            "zone_changed_at": self.zone_changed_at,
            "recent_contacts": list(self.recent_contacts),
            "recent_kills": list(self.recent_kills),
            "recent_deaths": list(self.recent_deaths),
            "recent_utility": list(self.recent_utility),
            "last_comment_at": self.last_comment_at,
            "round_state": dict(self.round_state),
        }

    # ── Темповые решения (только из живых фактов) ───────────────────────────
    def killfeed_tempo_due(self, now: float) -> bool:
        """Несколько killfeed-фрагов за короткое окно → нейтральная темп-реплика."""
        recent = [t for t in self.recent_kills if now - t <= KILLFEED_TEMPO_WINDOW_SEC]
        if len(recent) < KILLFEED_TEMPO_MIN_KILLS:
            return False
        if self._last_killfeed_tempo_at and now - self._last_killfeed_tempo_at < KILLFEED_TEMPO_COOLDOWN_SEC:
            return False
        return True

    def round_start_due(self, now: float, is_new_round_candidate: bool) -> bool:
        """Похоже на новый эпизод (кулдаун 20 c)."""
        if not is_new_round_candidate:
            return False
        if self._last_round_start_at and now - self._last_round_start_at < ROUND_START_COOLDOWN_SEC:
            return False
        return True

    def note_killfeed_tempo(self, now: float) -> None:
        self._last_killfeed_tempo_at = now

    def note_round_start(self, now: float) -> None:
        self._last_round_start_at = now

    def possible_trade_for_death(self, death_ts_monotonic: float) -> bool:
        return detect_possible_trade(death_ts_monotonic, self.recent_kills)

    # ── Анти-повтор ──────────────────────────────────────────────────────────
    def anti_repeat_ok(self, text: str, category: str, now: float) -> bool:
        """True, если реплику можно произнести: точный текст не звучал 45 c и
        категорийный кулдаун соблюдён (death — без кулдауна)."""
        norm = " ".join(str(text or "").split()).strip().lower()
        for prev_text, ts in self._last_texts:
            if prev_text == norm and now - ts <= EXACT_REPEAT_WINDOW_SEC:
                return False
        cooldown = CATEGORY_COOLDOWN_SEC.get(category, 0.0)
        last_cat = self._last_category_at.get(category, 0.0)
        if cooldown > 0 and last_cat and now - last_cat < cooldown:
            return False
        return True

    def note_comment(self, text: str, category: str, now: float) -> None:
        norm = " ".join(str(text or "").split()).strip().lower()
        self._last_texts.append((norm, now))
        self._last_texts = [(t, ts) for t, ts in self._last_texts if now - ts <= EXACT_REPEAT_WINDOW_SEC][-30:]
        self._last_category_at[category] = now
        self.last_comment_at = now

    def reset(self) -> None:
        self.__init__()
