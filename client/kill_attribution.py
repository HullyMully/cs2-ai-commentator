"""
Мультисигнальная атрибуция сторон фрага (этап P1 плана качества).

Проблема: цветовая эвристика killfeed (BGR/HSV) на живом экране ошибается,
из-за чего комментарии путали «наш фраг» и «нас сняли», а промпт-политика
полного недоверия рождала мусорные реплики «ждём подтверждения».

Решение: каждое убийство получает side_confidence (0..1), собранную из
НЕЗАВИСИМЫХ сигналов:

1. Цвет-позиция в killfeed (существующий гибрид BGR→HSV)  — вес 0.55
2. Падение счётчика живых alive_t/alive_ct в HUD           — вес 0.60
3. Красная рамка записи killfeed (CS2 подсвечивает запись
   с участием наблюдаемого игрока) + контекст POV          — вес 0.35–0.55
4. Контекст экрана: смерть POV (we_died) / враг в кадре    — модификаторы

Направленная реплика («наш фраг!», «нас сняли!») разрешена только при
side_confidence >= SIDE_CONFIDENCE_RELIABLE. Один сигнал не даёт порога —
нужно согласие минимум двух (precision-first: достоверность сказанного
важнее полноты).

Модуль лёгкий: только numpy + re, без cv2 — чтобы юнит-тесты работали
без YOLO/OpenCV-стека.
"""

from __future__ import annotations

import re

import numpy as np

# Порог, при котором стороны фрага считаются надёжными для направленной
# реплики. То же значение продублировано в server/prompt_builder.py
# (сервер не должен зависеть от client-пакета).
SIDE_CONFIDENCE_RELIABLE = 0.80

# Веса сигналов (см. докстринг модуля).
W_COLOR = 0.55          # цвет-позиция killfeed
W_ALIVE = 0.60          # дельта счётчиков живых (прямое свидетельство жертвы)
W_HIGHLIGHT_DEATH = 0.55  # красная рамка + экран смерти POV
W_WE_DIED = 0.35        # экран смерти POV без рамки
W_HIGHLIGHT_KILL = 0.40   # красная рамка + POV жив (наш фраг)
BONUS_AGREEMENT = 0.15  # бонус за согласие >= 2 источников
CONFIDENCE_CAP = 0.97

# Реплики-«утечки» о работе системы распознавания. Кастер-человек так не
# говорит; по оценкам 12.06 это ~25% всех wrong. Если LLM всё же выдала
# такое — реплика заменяется нейтральным шаблоном.
META_LEAK_RE = re.compile(
    r"килл?фид|killfeed"
    r"|жд[её]м\s+(?:подтвержден\w*|ясност\w*|разбор\w*|прояснен\w*)"
    r"|не\s+разобрать"
    r"|неясно\b"
    r"|непонятно,?\s+кто"
    r"|сторона\s+(?:не\s+)?подтвержд\w*"
    r"|направление\s+по\s+цвету"
    r"|держим\s+кулаки"
    r"|замерли\s+в\s+ожидании",
    re.IGNORECASE,
)


def _opposite(side: str | None) -> str | None:
    if side == "CT":
        return "T"
    if side == "T":
        return "CT"
    return None


def detect_pov_highlight(line_bgr: np.ndarray) -> dict:
    """
    Детектор красной рамки записи killfeed.

    CS2 обводит запись красной рамкой, когда в ней участвует наблюдаемый
    игрок (его фраг или его смерть). Считаем долю «красных» пикселей по
    периметру строки: рамка тонкая (2–4 px), поэтому анализируем только
    кромки кропа.

    Возвращает {"highlight": bool, "strength": float 0..1}.
    """
    try:
        if line_bgr is None or line_bgr.size == 0 or line_bgr.ndim != 3:
            return {"highlight": False, "strength": 0.0}
        h, w = line_bgr.shape[:2]
        if h < 8 or w < 40:
            return {"highlight": False, "strength": 0.0}

        t = max(2, h // 12)  # толщина анализируемой кромки
        edges = [
            line_bgr[:t, :, :],      # верх
            line_bgr[-t:, :, :],     # низ
            line_bgr[:, :t, :],      # лево
            line_bgr[:, -t:, :],     # право
        ]
        red_px = 0
        total_px = 0
        for edge in edges:
            b = edge[:, :, 0].astype(np.int16)
            g = edge[:, :, 1].astype(np.int16)
            r = edge[:, :, 2].astype(np.int16)
            mask = (r >= 90) & ((r - g) >= 40) & ((r - b) >= 40)
            red_px += int(np.count_nonzero(mask))
            total_px += int(mask.size)
        strength = red_px / total_px if total_px else 0.0
        return {"highlight": strength >= 0.18, "strength": round(float(strength), 3)}
    except Exception:
        return {"highlight": False, "strength": 0.0}


def infer_alive_victim_side(
    history: list[tuple[float, int | None, int | None]],
    kill_ts: float,
    *,
    before_window: tuple[float, float] = (3.0, 0.3),
    after_window: tuple[float, float] = (0.2, 1.5),
) -> str | None:
    """
    Сторона жертвы по падению счётчика живых иконок HUD.

    history — [(ts, alive_t, alive_ct), ...] (None = не распознано).
    Сравниваем моду значений ДО фрага (kill_ts-3.0 .. kill_ts-0.3) с модой
    ПОСЛЕ (kill_ts-0.2 .. kill_ts+1.5). Однозначный ответ только когда ровно
    одна команда потеряла ровно одного игрока — иначе None (размен/шум).
    """
    if not history:
        return None
    before = [x for x in history if kill_ts - before_window[0] <= x[0] <= kill_ts - before_window[1]]
    after = [x for x in history if kill_ts - after_window[0] <= x[0] <= kill_ts + after_window[1]]
    if not before or not after:
        return None

    def _mode(values: list[int | None]) -> int | None:
        vals = [v for v in values if v is not None]
        if not vals:
            return None
        return max(set(vals), key=vals.count)

    bt, bct = _mode([x[1] for x in before]), _mode([x[2] for x in before])
    at, act = _mode([x[1] for x in after]), _mode([x[2] for x in after])
    if None in (bt, bct, at, act):
        return None
    dt, dct = bt - at, bct - act
    if dt == 1 and dct == 0:
        return "T"
    if dct == 1 and dt == 0:
        return "CT"
    return None


def fuse_kill_sides(
    *,
    color_killer: str | None,
    color_victim: str | None,
    player_side: str | None = None,
    pov_highlight: bool = False,
    highlight_strength: float = 0.0,
    we_died: bool = False,
    enemy_visible: bool = False,
    alive_victim_side: str | None = None,
) -> dict:
    """
    Слияние сигналов в (killer_side, victim_side, confidence, sources).

    Каждый сигнал — гипотеза «жертва = X» с весом. Уверенность =
    sum(весов победителя) − sum(весов противоречащих) + бонус за согласие.
    Принцип: один источник никогда не достигает порога 0.8 — направленную
    реплику разрешает только согласие двух и более независимых сигналов.
    """
    hypotheses: list[tuple[str, float, str]] = []  # (victim_side, weight, source)

    if color_killer in {"CT", "T"} and color_victim in {"CT", "T"} and color_killer != color_victim:
        hypotheses.append((color_victim, W_COLOR, "killfeed_color"))

    if alive_victim_side in {"CT", "T"}:
        hypotheses.append((alive_victim_side, W_ALIVE, "alive_delta"))

    if player_side in {"CT", "T"}:
        if we_died:
            weight = W_HIGHLIGHT_DEATH if pov_highlight else W_WE_DIED
            source = "pov_death_highlight" if pov_highlight else "pov_death"
            hypotheses.append((player_side, weight, source))
        elif pov_highlight:
            # Рамка есть, POV жив → запись о НАШЕМ фраге → жертва = противник.
            weight = W_HIGHLIGHT_KILL + (0.10 if enemy_visible else 0.0)
            hypotheses.append((_opposite(player_side), weight, "pov_kill_highlight"))

    if not hypotheses:
        return {
            "killer_side": color_killer,
            "victim_side": color_victim,
            "confidence": 0.0,
            "sources": [],
            "corrected": False,
        }

    support: dict[str, float] = {"CT": 0.0, "T": 0.0}
    sources_by_side: dict[str, list[str]] = {"CT": [], "T": []}
    for victim, weight, source in hypotheses:
        if victim in support:
            support[victim] += weight
            sources_by_side[victim].append(source)

    winner = "CT" if support["CT"] >= support["T"] else "T"
    loser = _opposite(winner)
    confidence = support[winner] - support[loser]
    if len(sources_by_side[winner]) >= 2:
        confidence += BONUS_AGREEMENT
    confidence = max(0.0, min(CONFIDENCE_CAP, confidence))

    victim_side = winner
    killer_side = _opposite(winner)
    corrected = bool(
        color_victim in {"CT", "T"} and victim_side != color_victim
    )
    return {
        "killer_side": killer_side,
        "victim_side": victim_side,
        "confidence": round(confidence, 3),
        "sources": sources_by_side[winner] + [f"-{s}" for s in sources_by_side.get(loser, [])],
        "corrected": corrected,
    }
