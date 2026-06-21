"""
Парсер HUD (интерфейса) CS2 через ROI (Region of Interest).

Извлекает игровую информацию из фиксированных областей экрана:
- HP (здоровье) игрока
- Броня
- Количество живых игроков T и CT
- Таймер раунда
- Статус бомбы (поставлена / не поставлена)
- Счёт раунда
- Килфид (лента убийств)

Для новичка:
- ROI (Region of Interest) — прямоугольная область на экране, где находится
  определённый элемент интерфейса. В CS2 HUD зафиксирован — элементы всегда
  на одних и тех же местах (при стандартном разрешении 1920×1080).
- OCR (Optical Character Recognition) — распознавание текста на изображении.
  Мы используем EasyOCR или Tesseract для чтения цифр (HP, таймер, счёт).
- Цветовой анализ — некоторые элементы проще определять по цвету пикселей:
  например, бомба показывает красный индикатор, живые игроки — цветные иконки.

Разрешение по умолчанию: 1920×1080 (Full HD).
Если у вас другое — укажите масштаб через параметр scale.

Использование:
    parser = HUDParser()
    state = parser.parse(frame_bgr)
    print(state)
    # {'hp': 87, 'armor': 100, 'alive_t': 4, 'alive_ct': 3,
    #  'round_time': '1:23', 'bomb_planted': False, 'score_t': 8, 'score_ct': 7}
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, asdict
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger("hud-parser")


# ── Координаты ROI для 1920×1080 ─────────────────────────────────────────────
# Каждый ROI задан как (x, y, width, height) в пикселях.
# Эти координаты соответствуют стандартному HUD CS2 (обновлено для CS2 2024+).
# Если HUD изменится в обновлении — нужно подстроить координаты.

# Формат: (x_start, y_start, width, height)
ROI_PRESETS_1080P = {
    "money":           (15, 1015, 162, 41),
    "armor":           (606, 1005, 55, 56),
    "hp":              (659, 1011, 69, 46),
    "ammo":            (1197, 1001, 131, 61),
    "grenades":        (1703, 987, 212, 82),
    "alive_t":         (1005, 1, 293, 96),
    "alive_ct":        (623, 5, 300, 92),
    "round_time":      (927, 7, 72, 27),
    "score_t":         (961, 42, 46, 30),
    "score_ct":        (917, 41, 41, 31),
    "bomb_icon":       (926, 3, 79, 35),
    "killfeed":        (1388, 76, 524, 196),
    "minimap":         (4, 7, 290, 286),
    "player_side_icon": (880, 928, 180, 150),
    "player_name":     (734, 1021, 192, 16),
}


SPECTATOR_PLAYER_COLORS = {
    "green": {
        "ru": "зелёный",
        "ranges": ((35, 80, 120, 88, 255, 255),),
    },
    "blue": {
        "ru": "синий",
        "ranges": ((86, 65, 110, 135, 255, 255),),
    },
    "yellow": {
        "ru": "жёлтый",
        "ranges": ((24, 80, 130, 42, 255, 255),),
    },
    "orange": {
        "ru": "оранжевый",
        "ranges": ((5, 90, 130, 24, 255, 255),),
    },
    "purple": {
        "ru": "фиолетовый",
        "ranges": ((130, 60, 110, 165, 255, 255),),
    },
}


@dataclass
class MinimapState:
    """
    Состояние миникарты: позиции игроков и направления движения.

    Миникарта CS2 — квадратная область в верхнем левом углу (282×384 при 1080p).
    Свои игроки = slot-color точки (зелёный/синий/жёлтый/оранжевый/фиолетовый).
    Враги (если видимы) = красные точки.
    Наблюдаемый игрок = точка того цвета, который подсвечен в нижнем HUD.
    """
    # Кол-во обнаруженных точек по цвету
    friendly_count: int = 0
    enemy_count: int = 0
    # Позиции точек (нормализованные 0..1 относительно миникарты)
    friendly_positions: list = field(default_factory=list)
    enemy_positions: list = field(default_factory=list)
    player_position: Optional[tuple] = None
    player_color: str = ""            # green | blue | yellow | orange | purple | ""
    player_color_ru: str = ""
    player_color_confidence: float = 0.0
    player_marker_source: str = ""    # slot_color | missing_slot_color | green_fallback | white_fallback | ""
    player_marker_count: int = 0
    slot_color_positions: dict = field(default_factory=dict)
    # Кластеры: True если >=3 своих в радиусе 20% миникарты
    friendly_clustered: bool = False
    # Движение: "advancing", "holding", "rotating", "scattered"
    formation: str = "unknown"
    # Позиции на карте (русские названия зон Dust2)
    player_zone: str = ""           # Зона наблюдаемого игрока
    friendly_zones: str = ""        # Описание позиций союзников
    enemy_zones: str = ""           # Описание позиций врагов
    player_zone_source: str = ""    # static_minimap | compass_registration | unavailable
    compass_status: str = ""        # ok | needs_registration | unavailable
    # Уверенность в зональной разметке: 1.0 — полигоны (точная карта),
    # 0.5 — прямоугольники (грубая, LLM не должен её упоминать).
    # См. build_scene_description в server/prompt_builder.py.
    zone_confidence: float = 0.0
    # Режим радара: в live-POV CS2 миникарта круглая и вращается вместе
    # с направлением взгляда, поэтому абсолютные зоны Dust2 ненадёжны.
    # В spectator/deathcam карта квадратная и статичная, зоны можно читать.
    mode: str = "unknown"  # pov_rotating | spectator_static | unknown


@dataclass
class GameState:
    """
    Структура игрового состояния, извлечённого из HUD.

    Все поля опциональны: если не удалось распознать элемент — значение None.
    """
    hp: Optional[int] = None
    armor: Optional[int] = None
    alive_t: Optional[int] = None
    alive_ct: Optional[int] = None
    round_time: Optional[str] = None
    round_time_seconds: Optional[float] = None
    bomb_planted: bool = False
    score_t: Optional[int] = None
    score_ct: Optional[int] = None
    money: Optional[int] = None

    # Ник наблюдаемого игрока (из нижней панели HUD)
    player_name: Optional[str] = None

    # Миникарта
    minimap: Optional[MinimapState] = None

    # Расширенная информация
    is_warmup: bool = False
    is_freezetime: bool = False
    # POV-смерть: центральная зона кадра почти полностью чёрная (дед-кам).
    # Кастер должен переключиться в режим «наблюдаем за тиммейтом».
    we_died: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    def to_commentary_context(self) -> str:
        """
        Формирует текстовое описание состояния для промпта LLM.
        Используется вместе с событиями для более точных комментариев.
        """
        parts: list[str] = []

        # Ник наблюдаемого игрока
        if self.player_name:
            parts.append(f"Наблюдаем за игроком: {self.player_name}.")

        if self.score_t is not None and self.score_ct is not None:
            parts.append(f"Счёт: T {self.score_t} — {self.score_ct} CT.")

        if self.alive_t is not None and self.alive_ct is not None:
            parts.append(f"Живы: {self.alive_t} террористов, {self.alive_ct} контр-террористов.")
            total = self.alive_t + self.alive_ct
            if self.alive_t == 0:
                parts.append("Все террористы мертвы!")
            elif self.alive_ct == 0:
                parts.append("Все контр-террористы мертвы!")
            elif self.alive_t == 1 and self.alive_ct >= 3:
                parts.append(f"1 на {self.alive_ct} — клатч-ситуация для T!")
            elif self.alive_ct == 1 and self.alive_t >= 3:
                parts.append(f"{self.alive_t} на 1 — клатч-ситуация для CT!")

        if self.hp is not None:
            if self.hp <= 20:
                parts.append(f"HP наблюдаемого игрока: {self.hp} — критически мало!")
            elif self.hp <= 50:
                parts.append(f"HP наблюдаемого игрока: {self.hp} — низкое здоровье.")

        if self.bomb_planted:
            parts.append("БОМБА ЗАЛОЖЕНА!")
            if self.round_time_seconds is not None and self.round_time_seconds <= 10:
                parts.append(f"До взрыва ~{self.round_time_seconds:.0f} секунд!")

        if self.round_time and not self.bomb_planted:
            parts.append(f"Время раунда: {self.round_time}.")

        if self.money is not None:
            if self.money < 2000:
                parts.append(f"Денег мало ({self.money}$) — возможна эко-покупка.")

        # Миникарта
        if self.minimap:
            mm = self.minimap
            if mm.friendly_count > 0 or mm.enemy_count > 0:
                mm_parts = []
                if mm.friendly_count > 0:
                    mm_parts.append(f"{mm.friendly_count} союзников")
                if mm.enemy_count > 0:
                    mm_parts.append(f"{mm.enemy_count} врагов видно")
                parts.append(f"Миникарта: {', '.join(mm_parts)}.")
            if mm.friendly_clustered:
                parts.append("Союзники сгруппированы — возможен execute!")
            if mm.formation == "scattered":
                parts.append("Команда рассредоточена по карте.")
            elif mm.formation == "advancing":
                parts.append("Команда продвигается вперёд.")

        return " ".join(parts) if parts else ""


class HUDParser:
    """
    Парсер HUD CS2: извлекает GameState из скриншота.

    resolution — (width, height) текущего экрана. ROI автоматически масштабируются
                 с 1920×1080 до вашего разрешения.
    ocr_engine — движок OCR: "easyocr" (рекомендуется) или "tesseract".
                 Если None — используем только цветовой анализ (без OCR).
    """

    def __init__(
        self,
        resolution: tuple[int, int] = (1920, 1080),
        ocr_engine: Optional[str] = None,
    ):
        self.resolution = resolution
        self.scale_x = resolution[0] / 1920
        self.scale_y = resolution[1] / 1080
        self.ocr_engine = ocr_engine
        self._ocr = None
        # ── Темпоральная стабилизация ────────────────────────────────────
        # OCR на счёте кадр-в-кадр выдаёт мусор: «21» вместо «1»,
        # «8» вместо «2». Без сглаживания LLM получает «T 21 — 8 CT»
        # на одном кадре и «T 2 — 19 CT» на следующем — невозможно работать.
        # Сглаживание: храним последние N OCR-значений и:
        #   1) Берём моду (наиболее частое значение) за последние 5 кадров;
        #   2) Отбрасываем «прыжки» — счёт в CS2 не меняется чаще раза в раунд
        #      (≈90 сек). Если новое значение отличается от текущего >+1 за
        #      <30 сек — это OCR-ошибка, игнорируем.
        self._score_t_hist: list[tuple[float, int]] = []
        self._score_ct_hist: list[tuple[float, int]] = []
        self._round_time_hist: list[tuple[float, float]] = []
        # Фиксированный (не вращающийся) радар: для real-time POV игрок ставит
        # cl_radar_rotate 0 + cl_radar_always_centered 0 — тогда координаты на
        # радаре абсолютны и зоны можно считать, как на зрительской карте.
        self.force_static_minimap: bool = False
        # Таймстамп текущего кадра — заполняется через parse(..., ts=)
        self._cur_ts: float = 0.0
        # Стабилизированные значения (последние «доверенные»)
        self._stable_score_t: Optional[int] = None
        self._stable_score_ct: Optional[int] = None
        # Сколько кадров подряд видели «черно» — для we_died-детектора
        self._black_screen_streak: int = 0
        self._last_player_color: str = ""
        self._last_player_position: Optional[tuple[float, float]] = None

    # ── Стабилизация счёта ──────────────────────────────────────────────
    def _smooth_score(
        self,
        ts: float,
        raw_t: Optional[int],
        raw_ct: Optional[int],
    ) -> tuple[Optional[int], Optional[int]]:
        """
        Берёт сырые OCR-значения счёта и возвращает стабильную пару (T, CT).

        Стратегия:
        • Окно — последние 5 секунд.
        • Принцип: счёт меняется максимум на 1 за раунд (~90 сек).
        • Шаг 1: добавляем сырое значение (если оно валидно по диапазону).
        • Шаг 2: считаем моду в окне; если она встречается ≥3 раз — доверяем.
        • Шаг 3: если новое значение отличается от стабильного >+1 за <30 сек —
          это почти наверняка OCR-ошибка (видели «1», теперь «21» — реально
          OCR прочитал две цифры подряд из аватарки и счёта).
        """
        WINDOW_SEC = 5.0
        MAX_JUMP_PER_30S = 2  # счёт растёт максимум +2 за 30 сек

        def _add(hist: list[tuple[float, int]], val: Optional[int]):
            if val is None:
                return
            hist.append((ts, val))
            cutoff = ts - WINDOW_SEC
            while hist and hist[0][0] < cutoff:
                hist.pop(0)

        def _mode(hist: list[tuple[float, int]]) -> Optional[int]:
            if not hist:
                return None
            from collections import Counter
            counts = Counter(v for _, v in hist)
            most_common = counts.most_common(1)[0]
            val, n = most_common
            # Доверяем только если значение встречалось ≥3 раз в окне
            if n >= 3:
                return val
            # Иначе используем медиану — устойчиво к выбросам
            sorted_vals = sorted(v for _, v in hist)
            return sorted_vals[len(sorted_vals) // 2]

        _add(self._score_t_hist, raw_t)
        _add(self._score_ct_hist, raw_ct)

        new_t = _mode(self._score_t_hist)
        new_ct = _mode(self._score_ct_hist)

        # Anti-jump: запрещаем большие скачки от стабильного
        def _reject_jump(prev: Optional[int], new_val: Optional[int]) -> Optional[int]:
            if prev is None or new_val is None:
                return new_val
            if abs(new_val - prev) > MAX_JUMP_PER_30S:
                # Слишком резкий скачок — оставляем старое
                return prev
            return new_val

        if self._stable_score_t is not None:
            new_t = _reject_jump(self._stable_score_t, new_t)
        if self._stable_score_ct is not None:
            new_ct = _reject_jump(self._stable_score_ct, new_ct)

        if new_t is not None:
            self._stable_score_t = new_t
        if new_ct is not None:
            self._stable_score_ct = new_ct

        return new_t, new_ct

    def _ensure_ocr(self):
        """Ленивая инициализация OCR. Если библиотека не установлена — отключаем OCR."""
        if self._ocr is not None:
            return

        if self.ocr_engine == "easyocr":
            try:
                import easyocr
                self._ocr = easyocr.Reader(["en"], gpu=False, verbose=False)
                logger.info("EasyOCR инициализирован")
            except ImportError:
                logger.warning("=" * 60)
                logger.warning("EasyOCR НЕ УСТАНОВЛЕН — это КРИТИЧНО для качества!")
                logger.warning("Без OCR:")
                logger.warning("  ✗ killfeed путает направление (наш фраг → 'сняли нашего')")
                logger.warning("  ✗ счёт раунда не читается → LLM выдумывает '2:2'")
                logger.warning("  ✗ ник игрока не распознаётся")
                logger.warning("Установи: pip install easyocr")
                logger.warning("=" * 60)
                self.ocr_engine = None

        elif self.ocr_engine == "tesseract":
            try:
                import pytesseract
                self._ocr = pytesseract
                logger.info("Tesseract OCR инициализирован")
            except ImportError:
                logger.warning("pytesseract не установлен — OCR отключён")
                self.ocr_engine = None

    def _get_roi(self, frame: np.ndarray, roi_name: str) -> np.ndarray:
        """
        Вырезает ROI из кадра с учётом масштабирования.

        Возвращает numpy-массив BGR — вырезанный прямоугольник.
        """
        x, y, w, h = ROI_PRESETS_1080P[roi_name]
        # Масштабируем координаты под реальное разрешение
        x1 = int(x * self.scale_x)
        y1 = int(y * self.scale_y)
        x2 = int((x + w) * self.scale_x)
        y2 = int((y + h) * self.scale_y)

        # Ограничиваем границами кадра
        h_frame, w_frame = frame.shape[:2]
        x1 = max(0, min(x1, w_frame - 1))
        y1 = max(0, min(y1, h_frame - 1))
        x2 = max(x1 + 1, min(x2, w_frame))
        y2 = max(y1 + 1, min(y2, h_frame))

        return frame[y1:y2, x1:x2]

    def _ocr_digits(self, roi_bgr: np.ndarray) -> Optional[str]:
        """
        Распознаёт цифры/текст в ROI через OCR.

        Предобработка: преобразование в grayscale → пороговая бинаризация →
        инверсия (белый текст на чёрном фоне CS2 → чёрный на белом для OCR).
        """
        if self.ocr_engine is None:
            return None

        self._ensure_ocr()

        # Предобработка для OCR
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        # Адаптивный порог — хорошо работает с полупрозрачным HUD CS2
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        # Увеличиваем для лучшего распознавания мелкого текста
        scaled = cv2.resize(binary, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

        if self.ocr_engine == "easyocr":
            results = self._ocr.readtext(scaled, detail=0, allowlist="0123456789:$")
            return " ".join(results) if results else None

        elif self.ocr_engine == "tesseract":
            # PSM 7 = single line of text; digits only
            config = "--psm 7 -c tessedit_char_whitelist=0123456789:$"
            text = self._ocr.image_to_string(scaled, config=config).strip()
            return text if text else None

        return None

    def _extract_number(self, text: Optional[str]) -> Optional[int]:
        """Извлекает первое число из строки OCR."""
        if not text:
            return None
        # Ищем последовательность цифр
        match = re.search(r"\d+", text.replace(" ", ""))
        return int(match.group()) if match else None

    def _count_alive_by_color(self, roi_bgr: np.ndarray, side: str) -> Optional[int]:
        """
        Подсчёт живых игроков по цветным иконкам в верхней панели.

        В CS2 живые иконки яркие, мёртвые — тёмные/серые. Считаем кол-во
        отдельных цветных пятен.

        ВАЖНО: иконки игроков расположены ГОРИЗОНТАЛЬНО в ряд. Если
        соседние иконки сольются в один контур (расстояние малое + HSV
        ловит фон между ними), детектор недосчитает. Решение:
        1) Узкие HSV-пороги (sat>=80, val>=130) — только яркие иконки
        2) После inRange — морфологическое открытие (убирает соединения)
        3) Считаем контуры с ограничением ширины: если контур шире чем
           реальная иконка (~ширина_ROI/5*1.5), это два слипшихся → делим.
        """
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        h_roi, w_roi = roi_bgr.shape[:2]

        if side == "t":
            # Жёлто-оранжевый T. Расширили: sat 100→80, val 150→130.
            lower = np.array([10, 80, 130])
            upper = np.array([35, 255, 255])
        else:
            # Синий CT. Аналогично смягчили.
            lower = np.array([85, 80, 130])
            upper = np.array([135, 255, 255])

        mask = cv2.inRange(hsv, lower, upper)

        # Морфологическое открытие — режем тонкие соединения между иконками.
        # Ядро 3x3 удаляет «мостики» в 1-2 пикселя.
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)

        # Ширина одной иконки ~ width_roi / 5 (5 игроков в ряд).
        # Если контур шире 1.4 * expected_width — это слипшиеся иконки,
        # делим на (width_contour / expected_width).
        expected_w = max(1, w_roi / 5)
        min_area = 25 * self.scale_x * self.scale_y  # снизили с 30

        alive = 0
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area:
                continue
            x, y, cw, ch = cv2.boundingRect(c)
            # Сколько иконок поместилось в этот контур?
            n_icons = max(1, round(cw / expected_w))
            alive += min(n_icons, 5)

        return min(alive, 5) if alive > 0 else None

    def _ocr_text(self, roi_bgr: np.ndarray) -> Optional[str]:
        """
        Распознаёт произвольный текст (ники игроков, названия карт) в ROI.
        В отличие от _ocr_digits, не ограничен цифрами.
        """
        if self.ocr_engine is None:
            return None

        self._ensure_ocr()

        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        # Бинаризация Оцу — хорошо работает для белого текста на тёмном/полупрозрачном фоне HUD
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Увеличиваем в 3 раза для OCR
        scaled = cv2.resize(binary, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

        if self.ocr_engine == "easyocr":
            results = self._ocr.readtext(scaled, detail=0)
            text = " ".join(results).strip() if results else None
            return text if text and len(text) >= 2 else None

        elif self.ocr_engine == "tesseract":
            config = "--psm 7"
            text = self._ocr.image_to_string(scaled, config=config).strip()
            return text if text and len(text) >= 2 else None

        return None

    def _parse_player_name(self, frame_bgr: np.ndarray) -> Optional[str]:
        """
        Парсит ник наблюдаемого игрока из нижней панели HUD.

        В CS2 ник отображается по центру внизу, над HP/Armor.
        Белый текст на полупрозрачном тёмном фоне.

        Препроцессинг: ROI 192×16 → upscale 5x → бинаризация Otsu →
        попробовать ОБА варианта (прямой и инвертированный).
        Это надёжнее обычного _ocr_text для маленьких ROI.
        """
        if "player_name" not in ROI_PRESETS_1080P:
            return None

        roi = self._get_roi(frame_bgr, "player_name")
        if roi.size == 0:
            return None

        if self.ocr_engine is None:
            return None
        self._ensure_ocr()
        if self._ocr is None:
            return None

        # Расширенный препроцессинг для маленького ROI
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # Upscale 5x вместо стандартных 3x — текст 16px → 80px
        scaled = cv2.resize(gray, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
        # Otsu бинаризация
        _, binary = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary_inv = 255 - binary

        candidates = []
        try:
            if self.ocr_engine == "easyocr":
                for img in (binary, binary_inv):
                    results = self._ocr.readtext(img, detail=0)
                    if results:
                        candidates.append(" ".join(results).strip())
            elif self.ocr_engine == "tesseract":
                for img in (binary, binary_inv):
                    text = self._ocr.image_to_string(img, config="--psm 7").strip()
                    if text:
                        candidates.append(text)
        except Exception:
            return None

        # Очистка и фильтр
        for cand in candidates:
            clean = re.sub(r"[^a-zA-Zа-яА-ЯёЁ0-9_ \-.]", "", cand).strip()
            # Ники обычно 3-25 символов, и не должны быть только цифрами
            if 3 <= len(clean) <= 25 and any(c.isalpha() for c in clean):
                return clean

        return None

    def _mask_for_spectator_color(self, hsv: np.ndarray, color_name: str) -> np.ndarray:
        spec = SPECTATOR_PLAYER_COLORS.get(color_name)
        if not spec:
            return np.zeros(hsv.shape[:2], dtype=np.uint8)
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for h1, s1, v1, h2, s2, v2 in spec["ranges"]:
            lower = np.array([h1, s1, v1], dtype=np.uint8)
            upper = np.array([h2, s2, v2], dtype=np.uint8)
            mask |= cv2.inRange(hsv, lower, upper)
        return mask

    def _detect_observed_player_color(self, frame_bgr: np.ndarray) -> tuple[str, float]:
        """
        Определяет slot-color наблюдаемого игрока по нижней HUD-панели.

        В spectator-режиме CS2 текущий игрок подсвечен одним из пяти цветов:
        green/blue/yellow/orange/purple. Этот цвет нужен, чтобы выбрать
        правильный маркер на миникарте.
        """
        h, w = frame_bgr.shape[:2]
        x1 = max(0, int(700 * self.scale_x))
        y1 = max(0, int(990 * self.scale_y))
        x2 = min(w, int(1100 * self.scale_x))
        y2 = min(h, int(1078 * self.scale_y))
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return "", 0.0

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        scores: dict[str, int] = {}
        for color_name in SPECTATOR_PLAYER_COLORS:
            mask = self._mask_for_spectator_color(hsv, color_name)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            scores[color_name] = int(np.count_nonzero(mask))

        best_color, best_score = max(scores.items(), key=lambda kv: kv[1])
        second_score = max((v for k, v in scores.items() if k != best_color), default=0)
        if best_score < 25:
            return "", 0.0
        confidence = min(1.0, best_score / max(second_score * 1.8, 50))
        if confidence < 0.45:
            return "", round(confidence, 3)
        return best_color, round(confidence, 3)

    def _parse_minimap(self, frame_bgr: np.ndarray) -> Optional[MinimapState]:
        """
        Парсит миникарту: находит цветные точки (игроки) и определяет формацию.

        Цвета в CS2 миникарте:
        - Свои: slot-color точки (зелёный/синий/жёлтый/оранжевый/фиолетовый)
        - Враги (если видны): красные точки
        - Наблюдаемый игрок: точка slot-color, определённого по нижнему HUD
        - Фон карты: тёмный (чёрный/тёмно-серый)

        Алгоритм:
        1. Конвертируем в HSV
        2. Фильтруем по цветовым диапазонам
        3. Находим контуры (точки)
        4. Определяем центры и считаем кластеры
        """
        if "minimap" not in ROI_PRESETS_1080P:
            return None

        roi = self._get_roi(frame_bgr, "minimap")
        if roi.size == 0:
            return None

        state = MinimapState()
        h_roi, w_roi = roi.shape[:2]
        if h_roi < 10 or w_roi < 10:
            return state

        state.mode = self._detect_minimap_mode(roi)

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # Очень маленький порог: точки на миникарте CS2 бывают 3-5px в диаметре
        # ВАЖНО: scale_x*scale_y масштабирует под разрешение, но при scale<1
        # порог становится слишком маленьким и шум проходит. Берём максимум 2.
        min_dot_area = max(2.0, 3 * self.scale_x * self.scale_y)
        max_dot_area = 800 * self.scale_x * self.scale_y

        def _find_dots(mask):
            """Находит центры точек на маске."""
            # Морфология: немного расширяем чтобы склеить разорванные пиксели
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mask = cv2.dilate(mask, kernel, iterations=1)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            centers = []
            for c in contours:
                area = cv2.contourArea(c)
                if min_dot_area < area < max_dot_area:
                    M = cv2.moments(c)
                    if M["m00"] > 0:
                        cx = M["m10"] / M["m00"] / w_roi  # нормализация 0..1
                        cy = M["m01"] / M["m00"] / h_roi
                        centers.append((round(cx, 3), round(cy, 3)))
            return centers

        def _dedupe_points(points, min_dist=0.025):
            deduped = []
            for point in points:
                px, py = point
                if any(((px - qx) ** 2 + (py - qy) ** 2) ** 0.5 < min_dist for qx, qy in deduped):
                    continue
                deduped.append(point)
            return deduped

        def _choose_marker(points, color_name: str):
            if not points:
                return None
            if self._last_player_color == color_name and self._last_player_position:
                lx, ly = self._last_player_position
                return min(points, key=lambda p: (p[0] - lx) ** 2 + (p[1] - ly) ** 2)
            return points[0]

        observed_color, observed_conf = self._detect_observed_player_color(frame_bgr)
        state.player_color = observed_color
        state.player_color_ru = SPECTATOR_PLAYER_COLORS.get(observed_color, {}).get("ru", "")
        state.player_color_confidence = observed_conf

        slot_color_dots: dict[str, list[tuple[float, float]]] = {}
        for color_name in SPECTATOR_PLAYER_COLORS:
            mask = self._mask_for_spectator_color(hsv, color_name)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            slot_color_dots[color_name] = _find_dots(mask)[:5]
        state.slot_color_positions = {
            color_name: dots for color_name, dots in slot_color_dots.items() if dots
        }

        # Красные точки (враги на миникарте) — ВЫСОКАЯ насыщенность.
        # На миникарте CS2 враги видны только если их недавно засекли —
        # обычно это 0-2 точки. 5+ красных точек = HSV-шум от UI:
        # бомба у T-игрока, иконки оружия, индикаторы кулдаунов и т.д.
        # Поэтому ужесточили sat 110→160 и val 140→180 (только реально
        # яркие красные точки CS2 миникарты).
        # Также используем специальный min_red_area = в 2-3 раза больше,
        # чтобы игнорировать одиночные красные пиксели UI.
        red_lower1 = np.array([0, 160, 180])
        red_upper1 = np.array([10, 255, 255])
        red_lower2 = np.array([165, 160, 180])
        red_upper2 = np.array([180, 255, 255])
        red_mask = cv2.inRange(hsv, red_lower1, red_upper1) | cv2.inRange(hsv, red_lower2, red_upper2)
        # Морфология: opening чтобы убить шумовые красные пиксели UI
        kernel_red = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel_red)
        # Берём максимум 3 красные точки (реалистично для CS2 — 0-3 засечённых)
        red_dots = _find_dots(red_mask)[:3]

        # Белые/яркие точки (иконка игрока)
        white_lower = np.array([0, 0, 220])
        white_upper = np.array([180, 40, 255])
        white_mask = cv2.inRange(hsv, white_lower, white_upper)
        white_dots = _find_dots(white_mask)[:3]

        if observed_color:
            observed_dots = slot_color_dots.get(observed_color) or []
            if observed_dots:
                state.player_position = _choose_marker(observed_dots, observed_color)
                state.player_marker_source = "slot_color"
                state.player_marker_count = len(observed_dots)
                self._last_player_color = observed_color
                self._last_player_position = state.player_position
            else:
                # Цвет POV уже известен, поэтому нельзя падать обратно на зелёный:
                # это будет чужой слот и неверная зона для route intent.
                state.player_marker_source = "missing_slot_color"
                state.player_marker_count = 0
        elif slot_color_dots.get("green"):
            state.player_position = _choose_marker(slot_color_dots["green"], "green")
            state.player_marker_source = "green_fallback"
            state.player_marker_count = len(slot_color_dots["green"])
        elif white_dots:
            state.player_position = white_dots[0]
            state.player_marker_source = "white_fallback"
            state.player_marker_count = len(white_dots)

        def _remove_near(points, ref, max_dist=0.035):
            if not ref:
                return list(points)
            rx, ry = ref
            filtered = []
            for px, py in points:
                dist = ((px - rx) ** 2 + (py - ry) ** 2) ** 0.5
                if dist > max_dist:
                    filtered.append((px, py))
            return filtered

        # В spectator-радаре свои игроки чаще идут slot-color маркерами
        # (зелёный, синий, жёлтый, оранжевый, фиолетовый), а враги — красным,
        # когда они засвечены. Не трактуем жёлтый/синий как стороны T/CT.
        state.friendly_positions = _dedupe_points([
            point
            for dots in slot_color_dots.values()
            for point in dots
        ])
        state.enemy_positions = red_dots

        state.enemy_positions = _remove_near(state.enemy_positions, state.player_position)
        if state.player_position:
            state.friendly_positions = _remove_near(state.friendly_positions, state.player_position)
            state.friendly_positions.append(state.player_position)

        # Белые точки могут быть маркерами своей команды, но только если
        # цветные точки вообще не нашлись. Раньше friendly_count здесь ещё
        # был 0, поэтому white_dots перезаписывали нормальную команду всегда.
        if white_dots and not state.friendly_positions:
            state.friendly_positions = white_dots

        state.friendly_count = len(state.friendly_positions)
        state.enemy_count = len(state.enemy_positions)

        # Кластеризация: есть ли группа из >=3 союзников в радиусе 20% миникарты
        if state.friendly_count >= 3:
            for i, (x1, y1) in enumerate(state.friendly_positions):
                nearby = 0
                for j, (x2, y2) in enumerate(state.friendly_positions):
                    if i != j:
                        dist = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
                        if dist < 0.20:
                            nearby += 1
                if nearby >= 2:
                    state.friendly_clustered = True
                    break

        # Формация: рассредоточены или сгруппированы
        if state.friendly_count >= 2:
            xs = [p[0] for p in state.friendly_positions]
            ys = [p[1] for p in state.friendly_positions]
            spread_x = max(xs) - min(xs)
            spread_y = max(ys) - min(ys)
            spread = max(spread_x, spread_y)

            if spread < 0.15:
                state.formation = "advancing"  # все близко → идут вместе
            elif spread < 0.35:
                state.formation = "holding"    # средний разброс → держат позиции
            else:
                state.formation = "scattered"  # далеко друг от друга

        # Маппинг позиций → именованные зоны Dust2.
        # На круглом POV-радаре карта вращается, поэтому x/y уже не являются
        # абсолютными координатами Dust2. Зоны включаем только на статичной
        # квадратной карте spectator/deathcam.
        # Зоны мапим, если радар статичный: либо это зрительская карта, либо
        # игрок включил фиксированный радар в POV (force_static_minimap).
        radar_static = (state.mode == "spectator_static") or self.force_static_minimap
        if radar_static and (state.player_marker_source == "slot_color"
                             or self.force_static_minimap):
            try:
                from client.map_zones import (
                    get_player_zone_ru, get_positions_summary, get_zone_confidence,
                )
                state.player_zone = get_player_zone_ru(state.player_position)
                state.friendly_zones = get_positions_summary(state.friendly_positions)
                state.enemy_zones = get_positions_summary(state.enemy_positions)
                state.player_zone_source = "static_minimap"
                state.compass_status = "ok"
                # 1.0 если есть полигоны (точная карта), 0.5 если только прямоугольники.
                # build_scene_description упоминает зоны только при confidence >= 0.8.
                state.zone_confidence = get_zone_confidence()
            except ImportError:
                pass  # map_zones недоступен — работаем без зон
        else:
            state.player_zone = ""
            if not radar_static:
                state.friendly_zones = ""
                state.enemy_zones = ""
                state.player_zone_source = "unavailable"
                state.compass_status = "needs_registration" if state.mode == "pov_rotating" else "unavailable"
            state.zone_confidence = 0.0

        return state

    def _detect_minimap_mode(self, roi_bgr: np.ndarray) -> str:
        """Отличает круглый POV-радар от квадратной spectator-карты."""
        try:
            gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape[:2]
            corner = max(8, int(min(h, w) * 0.14))
            corners = [
                gray[:corner, :corner],
                gray[:corner, w - corner:],
                gray[h - corner:, :corner],
                gray[h - corner:, w - corner:],
            ]
            corner_dark = [float(np.mean(c < 28)) for c in corners if c.size]
            center = gray[int(h * 0.35):int(h * 0.65), int(w * 0.35):int(w * 0.65)]
            center_dark = float(np.mean(center < 28)) if center.size else 0.0
            dark_corners = sum(1 for ratio in corner_dark if ratio > 0.72)
            if dark_corners >= 3 and center_dark < 0.65:
                return "pov_rotating"
            return "spectator_static"
        except Exception:
            return "unknown"

    def _detect_bomb_planted(self, roi_bgr: np.ndarray) -> bool:
        """
        Определяет, поставлена ли бомба, по красному индикатору.

        Когда бомба заложена, в центре экрана появляется мигающий красный значок.
        Проверяем долю красных пикселей в ROI.
        """
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

        # Красный цвет в HSV (два диапазона, т.к. красный на границе 0/180)
        lower_red1 = np.array([0, 120, 150])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([160, 120, 150])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask = mask1 | mask2

        # Если > 15% пикселей красные — бомба заложена
        red_ratio = np.count_nonzero(mask) / mask.size
        return red_ratio > 0.15

    def _parse_time(self, text: Optional[str]) -> tuple[Optional[str], Optional[float]]:
        """
        Парсит строку времени (M:SS или SS) в (строка, секунды).
        """
        if not text:
            return None, None

        clean = text.replace(" ", "")
        # Формат M:SS
        match = re.search(r"(\d):(\d{2})", clean)
        if match:
            minutes = int(match.group(1))
            seconds = int(match.group(2))
            total = minutes * 60 + seconds
            return f"{minutes}:{seconds:02d}", float(total)

        # Формат SS (только секунды)
        match = re.search(r"(\d{1,2})", clean)
        if match:
            secs = int(match.group(1))
            return f"0:{secs:02d}", float(secs)

        return None, None

    def parse(self, frame_bgr: np.ndarray, ts: float = 0.0) -> GameState:
        """
        Парсит один кадр экрана и возвращает GameState.

        Комбинирует OCR (для цифр) и цветовой анализ (для иконок и индикаторов).
        Если OCR не настроен — используется только цветовой анализ.

        ts (новое в v2): таймстамп кадра в секундах. Используется для темпорального
        сглаживания счёта (анти-выбросы OCR).
        """
        state = GameState()
        self._cur_ts = float(ts)

        try:
            # HP и Armor — через OCR
            if self.ocr_engine:
                hp_roi = self._get_roi(frame_bgr, "hp")
                hp_text = self._ocr_digits(hp_roi)
                hp_val = self._extract_number(hp_text)
                if hp_val is not None and 0 <= hp_val <= 100:
                    state.hp = hp_val

                armor_roi = self._get_roi(frame_bgr, "armor")
                armor_text = self._ocr_digits(armor_roi)
                armor_val = self._extract_number(armor_text)
                if armor_val is not None and 0 <= armor_val <= 100:
                    state.armor = armor_val

                # Таймер раунда
                time_roi = self._get_roi(frame_bgr, "round_time")
                time_text = self._ocr_digits(time_roi)
                state.round_time, state.round_time_seconds = self._parse_time(time_text)

                # Счёт — RAW + темпоральное сглаживание
                score_t_roi = self._get_roi(frame_bgr, "score_t")
                score_t_text = self._ocr_digits(score_t_roi)
                raw_t = self._extract_number(score_t_text)
                if raw_t is not None and not (0 <= raw_t <= 30):
                    raw_t = None

                score_ct_roi = self._get_roi(frame_bgr, "score_ct")
                score_ct_text = self._ocr_digits(score_ct_roi)
                raw_ct = self._extract_number(score_ct_text)
                if raw_ct is not None and not (0 <= raw_ct <= 30):
                    raw_ct = None

                # Стабильные значения (мода/медиана + анти-jump)
                stable_t, stable_ct = self._smooth_score(self._cur_ts, raw_t, raw_ct)
                state.score_t = stable_t
                state.score_ct = stable_ct

                # Деньги
                money_roi = self._get_roi(frame_bgr, "money")
                money_text = self._ocr_digits(money_roi)
                money_val = self._extract_number(money_text)
                if money_val is not None and 0 <= money_val <= 16000:
                    state.money = money_val

            # Живые игроки — через цветовой анализ (работает без OCR)
            alive_t_roi = self._get_roi(frame_bgr, "alive_t")
            state.alive_t = self._count_alive_by_color(alive_t_roi, "t")

            alive_ct_roi = self._get_roi(frame_bgr, "alive_ct")
            state.alive_ct = self._count_alive_by_color(alive_ct_roi, "ct")

            # Статус бомбы — через цветовой анализ
            bomb_roi = self._get_roi(frame_bgr, "bomb_icon")
            state.bomb_planted = self._detect_bomb_planted(bomb_roi)

            # Ник наблюдаемого игрока (через OCR)
            if self.ocr_engine:
                state.player_name = self._parse_player_name(frame_bgr)

            # Миникарта — цветовой анализ (работает без OCR)
            state.minimap = self._parse_minimap(frame_bgr)

            # ── Детектор смерти POV ─────────────────────────────────────
            # Если центральная часть экрана чёрная >70% площади — игрок в
            # дед-каме (смотрит на тиммейтов или на чёрный экран после
            # смерти). Это критично: всё, что говорит кастер про «наш»
            # должно интерпретироваться как «наш игрок переключился».
            try:
                h_f, w_f = frame_bgr.shape[:2]
                # Центральная зона ~50% × 50%, исключая HUD сверху/снизу
                cx0, cy0 = int(w_f * 0.25), int(h_f * 0.30)
                cx1, cy1 = int(w_f * 0.75), int(h_f * 0.75)
                center = frame_bgr[cy0:cy1, cx0:cx1]
                if center.size > 0:
                    # Считаем долю «почти чёрных» пикселей (среднее < 20)
                    gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
                    black_ratio = float(np.mean(gray < 20))
                    if black_ratio > 0.70:
                        self._black_screen_streak += 1
                    else:
                        self._black_screen_streak = 0
                    # 3+ подряд кадров с чёрным центром = действительно дед-кам
                    state.we_died = self._black_screen_streak >= 3
            except Exception:
                state.we_died = False

        except Exception as e:
            logger.error("Ошибка парсинга HUD: %s", e, exc_info=True)

        return state

    def debug_draw_rois(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Рисует все ROI на кадре — для отладки и визуализации в дипломе.

        Каждый ROI обведён прямоугольником с подписью.
        """
        out = frame_bgr.copy()
        colors = {
            "hp": (0, 255, 0),       # зелёный
            "armor": (255, 200, 0),   # голубой
            "alive_t": (0, 200, 255), # оранжевый
            "alive_ct": (255, 150, 0),# синий
            "round_time": (0, 255, 255), # жёлтый
            "score_t": (0, 200, 255),
            "score_ct": (255, 150, 0),
            "bomb_icon": (0, 0, 255), # красный
            "killfeed": (200, 200, 200),
            "minimap": (150, 255, 150),
            "money": (0, 255, 200),
            "player_name": (255, 255, 0),
        }

        for name, (x, y, w, h) in ROI_PRESETS_1080P.items():
            x1 = int(x * self.scale_x)
            y1 = int(y * self.scale_y)
            x2 = int((x + w) * self.scale_x)
            y2 = int((y + h) * self.scale_y)
            color = colors.get(name, (255, 255, 255))

            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            cv2.putText(out, name, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        return out
