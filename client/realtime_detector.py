"""
Реалтайм-детектор: экран/видео → YOLO/ByteTrack/HUD/killfeed → события.

Модуль обрабатывает кадры по одному и хранит короткий кольцевой буфер состояния.
Realtime Lab забирает найденные события, фильтрует их через demo-safe слой и
передаёт дальше в генератор комментариев.

Использование:
    detector = RealtimeDetector()
    detector.start()  # запускает фоновый поток захвата + детекции
    ...
    events = detector.get_new_events()  # забираем свежие события
    detector.stop()
"""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

# Добавляем корень проекта для импортов
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.settings import (
    CAPTURE_INTERVAL,
    FRAME_BUFFER_SIZE,
    YOLO_MIN_CONSECUTIVE,
    YOLO_TRACKER,
    YOLO_WEIGHTS,
)
from client.hud_parser import HUDParser, ROI_PRESETS_1080P
from client.kill_attribution import detect_pov_highlight, infer_alive_victim_side
from client.screen_capture import ScreenCapturer
from client.demo_safe import (
    SMOKE_MOLLY_DEBOUNCE_RADIUS_PX,
    SMOKE_MOLLY_DEBOUNCE_WINDOW_SEC,
    SpatialDebounce,
)
from client.killfeed_detector import _kf_detect_kill

logger = logging.getLogger("realtime-detector")


def _count_key(class_name: str) -> Optional[str]:
    """Маппинг имени класса YOLO в ключ счётчика сцены."""
    n = class_name.strip().lower().replace(" ", "_").replace("-", "_")

    if n in {"ct", "counter_terrorist", "counterterrorist", "counterterror", "ct_player"}:
        return "ct_count"
    if n in {"t", "terrorist", "terror", "t_player", "terr"}:
        return "t_count"
    if "smoke" in n:
        return "smoke_count"
    if "molly" in n or "incendiary" in n or "molotov" in n:
        return "molly_count"
    return None


def _is_t(name: str) -> bool:
    n = name.strip().lower().replace(" ", "_").replace("-", "_")
    if n in {"ct", "counter_terrorist", "counterterrorist", "counterterror", "ct_player"}:
        return False
    return n in {"t", "terrorist", "terror", "t_player", "terr"}


def _is_ct(name: str) -> bool:
    n = name.strip().lower().replace(" ", "_").replace("-", "_")
    return n in {"ct", "counter_terrorist", "counterterrorist", "counterterror", "ct_player"}


def _is_player(name: str) -> bool:
    return _is_t(name) or _is_ct(name)


def _is_smoke(name: str) -> bool:
    return "smoke" in name.strip().lower()


def _is_molly(name: str) -> bool:
    n = name.strip().lower()
    return "molly" in n or "incendiary" in n or "molotov" in n


class RealtimeDetector:
    """
    Реалтайм-пайплайн: захват экрана → YOLO → события.

    Работает в отдельном потоке. Realtime Lab забирает события через
    get_new_events() и передаёт их в слой комментариев/озвучки.
    """

    def __init__(
        self,
        weights: Path = YOLO_WEIGHTS,
        tracker: str = YOLO_TRACKER,
        min_consecutive: int = YOLO_MIN_CONSECUTIVE,
        capture_interval: float = CAPTURE_INTERVAL,
        buffer_size: int = FRAME_BUFFER_SIZE,
        monitor_index: int = 1,
        engagement_px: int = 200,
        miss_frames: int = 10,
        lookback: int = 15,
        region: Optional[tuple[int, int, int, int]] = None,
        yolo_conf: float = 0.25,
        yolo_imgsz: int = 640,
        capture_width: int = 1280,
        video_path: Optional[Path | str] = None,
        player_side: Optional[str] = None,
        enable_killfeed: bool = True,
        killfeed_ocr: bool = False,
        auto_screen_crop: bool = True,
        enable_minimap: bool = True,
        minimap_interval: float = 1.0,
        radar_fixed: bool = False,
        auto_player_side: bool = True,
    ):
        self.weights = weights
        self.tracker = tracker
        self.min_consecutive = min_consecutive
        self.capture_interval = capture_interval
        self.buffer_size = buffer_size
        self.monitor_index = monitor_index
        self.engagement_px = engagement_px
        self.miss_frames = miss_frames
        self.lookback = lookback
        self.region = region
        self.yolo_conf = yolo_conf
        self.yolo_imgsz = yolo_imgsz
        self.capture_width = capture_width
        self.video_path = Path(video_path).expanduser() if video_path else None
        if self.video_path and not self.video_path.is_absolute():
            self.video_path = _project_root / self.video_path
        self.player_side = player_side if player_side in {"CT", "T"} else None
        self.enable_killfeed = enable_killfeed
        self.killfeed_ocr = killfeed_ocr
        self.auto_screen_crop = auto_screen_crop
        self.enable_minimap = enable_minimap
        self.minimap_interval = minimap_interval
        self.radar_fixed = radar_fixed
        self.auto_player_side = auto_player_side

        # Буфер кадров: хранит последние buffer_size результатов анализа.
        self._frame_buffer: deque[dict] = deque(maxlen=buffer_size)
        # Очередь новых событий для Realtime Lab.
        self._event_queue: deque[dict] = deque()
        self._event_lock = threading.Lock()

        # Состояние трекинга
        self._streaks: dict[int, int] = {}
        self._frame_counter = 0

        # Состояние realtime-детектора событий.
        self._last_seen: dict[int, int] = {}  # track_id → frame_id
        self._player_kind: dict[int, str] = {}  # track_id → "T" / "CT"
        self._dead_emitted: dict[int, bool] = {}
        self._prev_engaged = False
        self._known_smoke_ids: set[int] = set()
        self._known_molly_ids: set[int] = set()
        # Пространственный дебаунс smoke/molly: track_id «прыгает» из-за churn
        # трекера, и один и тот же дым/молотов повторно эмитится под новым id.
        # Гасим повтор того же типа в радиусе ~140 px за ~3 с поверх track_id.
        self._utility_debounce = SpatialDebounce(
            radius_px=SMOKE_MOLLY_DEBOUNCE_RADIUS_PX,
            window_sec=SMOKE_MOLLY_DEBOUNCE_WINDOW_SEC,
        )
        self._killfeed_events: list[dict] = []
        self._kf_prev_grays: list[np.ndarray | None] = [None, None, None]
        self._kf_line_cooldown_until: list[float] = [0.0, 0.0, 0.0]
        self._kf_cooldown_until = 0.0
        self._black_screen_streak = 0
        self._pov_dead_streak = 0
        self._pov_alive_streak = 0
        self._last_pov_life_state: dict = {}
        self._last_side_state: dict = {}
        self._side_detect_streak = 0
        self._side_last_candidate: str | None = None
        self._last_we_died_state = False
        # Гистерезис стороны POV: голоса автодетекта (ts, side). Переключение
        # только по устойчивому большинству — раньше любой кадр с conf>=0.55
        # перещёлкивал сторону и инвертировал «наш/враг» в комментариях.
        self._side_votes: deque[tuple[float, str]] = deque(maxlen=24)
        # История счётчиков живых (ts, alive_t, alive_ct) — независимый сигнал
        # для атрибуции стороны фрага (падение счётчика = сторона жертвы).
        self._alive_history: deque[tuple[float, Optional[int], Optional[int]]] = deque(maxlen=60)
        self._alive_parser: Optional[HUDParser] = None
        self._last_alive_parse_ts: float = -999.0
        # Последние счётчики живых — для round outcome (итерация 3).
        self._last_alive_t: Optional[int] = None
        self._last_alive_ct: Optional[int] = None

        # Управление потоком
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._debug_lock = threading.Lock()
        self._started_at: float | None = None
        self._processed_frames = 0
        self._events_seen = 0
        self._processing_total_ms = 0.0
        self._last_processing_ms = 0.0
        self._last_error: str | None = None
        self._last_raw_counts = {"t_count": 0, "ct_count": 0, "smoke_count": 0, "molly_count": 0}
        self._last_stable_counts = {"t_count": 0, "ct_count": 0, "smoke_count": 0, "molly_count": 0}
        self._last_detections: list[dict] = []
        self._last_debug_jpeg: bytes | None = None
        self._last_source_shape: tuple[int, int] | None = None
        self._last_crop: tuple[int, int, int, int] | None = None
        self._last_processed_shape: tuple[int, int] | None = None
        self._recent_debug_frames: deque[tuple[float, bytes]] = deque(maxlen=90)

        # Ленивая загрузка
        self._model: Optional[YOLO] = None
        self._capturer: Optional[ScreenCapturer] = None
        self._video_cap: Optional[cv2.VideoCapture] = None
        self._hud_parser: Optional[HUDParser] = None
        self._minimap_parser: Optional[HUDParser] = None
        self._last_minimap_state: dict | None = None
        self._last_minimap_parse_ts: float = -999.0
        self._video_fps = 30.0
        self._video_total_frames = 0
        self._video_next_frame = 0
        self._video_eof = False

    def _ensure_resources(self):
        """Загрузка модели и инициализация capturer."""
        if self._model is None:
            logger.info("Загрузка YOLO модели: %s", self.weights)
            self._model = YOLO(str(self.weights))
            self._model_names = {
                int(k): str(v) for k, v in self._model.names.items()
            }
            logger.info("Классы модели: %s", self._model_names)

        if self.video_path:
            if self._video_cap is None:
                self._video_cap = cv2.VideoCapture(str(self.video_path))
                if not self._video_cap.isOpened():
                    raise FileNotFoundError(f"Не удалось открыть видео: {self.video_path}")
                self._video_fps = float(self._video_cap.get(cv2.CAP_PROP_FPS) or 30.0)
                self._video_total_frames = int(self._video_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                logger.info(
                    "Источник: видео %s (%.1f FPS, %d кадров)",
                    self.video_path,
                    self._video_fps,
                    self._video_total_frames,
                )
            return

        if self._capturer is None:
            self._capturer = ScreenCapturer(monitor_index=self.monitor_index, region=self.region)
            info = self._capturer.get_monitor_info()
            if self.region:
                logger.info("Область захвата: left=%d top=%d width=%d height=%d",
                            self.region[0], self.region[1], self.region[2], self.region[3])
            else:
                logger.info("Монитор: %dx%d", info["width"], info["height"])

    def _resize_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Приводит кадр к целевой ширине без изменения пропорций."""
        if not self.capture_width or frame_bgr.shape[1] == self.capture_width:
            return frame_bgr
        scale = self.capture_width / frame_bgr.shape[1]
        target_h = max(1, int(round(frame_bgr.shape[0] * scale)))
        return cv2.resize(frame_bgr, (self.capture_width, target_h), interpolation=cv2.INTER_AREA)

    @staticmethod
    def crop_to_16_9(frame_bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """
        Обрезает кадр до центральной области 16:9.

        Для screen-режима это лечит главный случай на Mac: монитор 1710x1107,
        а fullscreen-видео CS2 внутри него 1710x962 с чёрными полосами сверху/снизу.
        Killfeed ROI рассчитан именно на игровой 16:9 кадр.
        """
        h, w = frame_bgr.shape[:2]
        target = 16 / 9
        aspect = w / h if h else target

        if abs(aspect - target) < 0.01:
            return frame_bgr, (0, 0, w, h)

        if aspect < target:
            new_h = max(1, int(round(w / target)))
            y = max(0, (h - new_h) // 2)
            return frame_bgr[y:y + new_h, :], (0, y, w, new_h)

        new_w = max(1, int(round(h * target)))
        x = max(0, (w - new_w) // 2)
        return frame_bgr[:, x:x + new_w], (x, 0, new_w, h)

    def _read_source_frame(self) -> tuple[np.ndarray | None, np.ndarray | None, float]:
        """
        Читает очередной кадр.

        Возвращает (frame_resized, frame_orig, ts):
        - frame_resized — кадр, ужатый до capture_width (вход YOLO);
        - frame_orig — кадр ПОЛНОГО разрешения (после 16:9-кропа) для
          HUD-анализа: киллфид, красная рамка POV, счётчики живых, иконка
          стороны. На 1280px эти сигналы гибнут (рамка тоньше пикселя,
          иконки нечитаемы) — диагностика сессии 13.06: alive_victim_side
          был null в 100% фрагов, рамка ловилась в ~15% случаев.
        """
        if self.video_path:
            if self._video_cap is None:
                return None, None, 0.0
            if self._video_total_frames and self._video_next_frame >= self._video_total_frames:
                self._video_eof = True
                return None, None, self._video_next_frame / max(self._video_fps, 1.0)

            frame_idx = int(self._video_next_frame)
            self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = self._video_cap.read()
            if not ok:
                self._video_eof = True
                return None, None, frame_idx / max(self._video_fps, 1.0)

            step = max(1, int(round(self.capture_interval * self._video_fps)))
            self._video_next_frame += step
            self._last_source_shape = (frame.shape[1], frame.shape[0])
            frame_orig = frame
            frame = self._resize_frame(frame)
            self._last_crop = (0, 0, frame_orig.shape[1], frame_orig.shape[0])
            self._last_processed_shape = (frame.shape[1], frame.shape[0])
            return frame, frame_orig, frame_idx / max(self._video_fps, 1.0)

        assert self._capturer is not None
        frame = self._capturer.capture()
        self._last_source_shape = (frame.shape[1], frame.shape[0])
        if self.auto_screen_crop and self.region is None:
            frame, self._last_crop = self.crop_to_16_9(frame)
        else:
            self._last_crop = (0, 0, frame.shape[1], frame.shape[0])
        frame_orig = frame
        frame = self._resize_frame(frame)
        self._last_processed_shape = (frame.shape[1], frame.shape[0])
        source_ts = time.monotonic() - self._started_at if self._started_at else 0.0
        return frame, frame_orig, source_ts

    def _process_frame(
        self,
        frame_bgr: np.ndarray,
        source_ts: float | None = None,
        frame_orig: np.ndarray | None = None,
    ) -> dict:
        """
        Обрабатывает один кадр: YOLO → трекинг → фичи.

        frame_bgr — ужатый кадр (вход YOLO); frame_orig — полное разрешение
        для HUD-анализа (миникарта, иконка стороны, экран смерти, живые).
        Возвращает словарь состояния одного обработанного кадра.
        """
        hud_frame = frame_orig if frame_orig is not None else frame_bgr
        results = self._model.track(
            source=frame_bgr,
            persist=True,
            tracker=self.tracker,
            conf=self.yolo_conf,
            imgsz=self.yolo_imgsz,
            verbose=False,
        )
        r = results[0]

        track_ids_in_frame: set[int] = set()
        xyxy = np.zeros((0, 4), dtype=np.float32)
        tids = np.zeros((0,), dtype=np.int64)
        cls_ids = np.zeros((0,), dtype=np.int64)
        confs = np.zeros((0,), dtype=np.float32)

        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls_ids = r.boxes.cls.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy().astype(float)
            if r.boxes.id is not None:
                tids = r.boxes.id.cpu().numpy().astype(int)
                track_ids_in_frame = {int(x) for x in tids}
            else:
                tids = np.full((len(xyxy),), -1, dtype=np.int64)

        # Обновляем серии
        for tid in track_ids_in_frame:
            self._streaks[tid] = self._streaks.get(tid, 0) + 1
        for tid in list(self._streaks.keys()):
            if tid not in track_ids_in_frame:
                del self._streaks[tid]

        # Собираем признаки кадра для событийного слоя.
        raw_counts = {"t_count": 0, "ct_count": 0, "smoke_count": 0, "molly_count": 0}
        counts = {"t_count": 0, "ct_count": 0, "smoke_count": 0, "molly_count": 0}
        tracks: list[dict] = []
        detections: list[dict] = []

        for i in range(len(tids)):
            tid = int(tids[i])
            x1, y1, x2, y2 = xyxy[i].tolist()
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            cls_idx = int(cls_ids[i])
            class_name = str(self._model_names.get(cls_idx, str(cls_idx)))
            conf = float(confs[i])

            ck = _count_key(class_name)
            if ck:
                raw_counts[ck] += 1

            stable = tid >= 0 and self._streaks.get(tid, 0) >= self.min_consecutive
            detections.append({
                "track_id": tid,
                "class": class_name,
                "confidence": round(conf, 3),
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "stable": stable,
            })

            if not stable:
                continue

            if ck:
                counts[ck] += 1

            tracks.append({
                "track_id": tid,
                "class": class_name,
                "center_x": cx,
                "center_y": cy,
                "confidence": conf,
            })

        frame_ts = round(float(source_ts if source_ts is not None else 0.0), 3)
        self._store_debug_frame(frame_bgr, detections, raw_counts, counts, frame_ts)

        frame_data = {
            "frame_id": self._frame_counter,
            "timestamp": frame_ts,
            **counts,
            "raw_counts": raw_counts,
            "stable_counts": counts,
            "detections": detections,
            "tracks": tracks,
        }
        minimap = self._parse_minimap_for_frame(hud_frame, frame_ts)
        if minimap:
            frame_data["minimap"] = minimap
        side_state = self._detect_player_side_icon(hud_frame)
        self._last_side_state = side_state
        detected_side = side_state.get("side")
        if self.auto_player_side:
            self._update_player_side_vote(
                detected_side,
                float(side_state.get("confidence", 0.0) or 0.0),
                frame_ts,
            )
        frame_data["player_side"] = self.player_side
        self._track_alive_counts(hud_frame, frame_ts)
        pov_life_state = self._detect_pov_life_state(hud_frame)
        self._last_pov_life_state = pov_life_state
        frame_data["game_state"] = {
            "we_died": bool(pov_life_state.get("we_died")),
            "pov_life_state": pov_life_state,
            "hud_visible": bool(pov_life_state.get("hud_visible")),
            "hud_missing": bool(pov_life_state.get("hud_missing")),
            "death_confidence": float(pov_life_state.get("death_confidence", 0.0) or 0.0),
            "detected_player_side": detected_side,
            "player_side_confidence": float(side_state.get("confidence", 0.0) or 0.0),
            "player_side_source": side_state.get("source", ""),
            "player_side_state": side_state,
            "player_side": self.player_side,
            # Счётчики живых для round outcome (итерация 3). score_* пока None
            # (требует OCR; выключен по умолчанию) — монитор это безопасно учитывает.
            "alive_t": self._last_alive_t,
            "alive_ct": self._last_alive_ct,
            "score_t": None,
            "score_ct": None,
        }
        self._frame_counter += 1
        return frame_data

    def _scaled_roi(self, frame_bgr: np.ndarray, roi_name: str) -> np.ndarray:
        roi = ROI_PRESETS_1080P.get(roi_name)
        if not roi:
            return np.zeros((0, 0, 3), dtype=np.uint8)
        h, w = frame_bgr.shape[:2]
        scale_x = w / 1920
        scale_y = h / 1080
        x1 = max(0, int(roi[0] * scale_x))
        y1 = max(0, int(roi[1] * scale_y))
        x2 = min(w, int((roi[0] + roi[2]) * scale_x))
        y2 = min(h, int((roi[1] + roi[3]) * scale_y))
        return frame_bgr[y1:y2, x1:x2]

    @staticmethod
    def _roi_activity(roi_bgr: np.ndarray) -> float:
        """Оценивает, есть ли в HUD-области текст/иконки без OCR."""
        if roi_bgr.size == 0:
            return 0.0
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        bright_ratio = float(np.mean(gray > 55))
        contrast = min(1.0, float(np.std(gray)) / 64.0)
        try:
            edges = cv2.Canny(gray, 40, 120)
            edge_ratio = float(np.mean(edges > 0))
        except Exception:
            edge_ratio = 0.0
        # На живом HUD даже маленькая цифра HP даёт контраст/границы; на смерти
        # нижние блоки обычно пустеют или заменяются другим spectator overlay.
        return max(bright_ratio, contrast * 0.35, edge_ratio * 4.0)

    def _detect_player_side_icon(self, frame_bgr: np.ndarray) -> dict:
        """
        Определяет сторону POV по нижней командной иконке.

        Это лёгкая realtime-эвристика без OCR: CT в CS2 обычно даёт сине-голубой
        HUD-акцент вокруг нижнего значка, T — тёплый/жёлто-оранжевый. Если
        уверенности мало, возвращаем пустую сторону и оставляем предыдущую.
        """
        roi = self._scaled_roi(frame_bgr, "player_side_icon")
        if roi.size == 0:
            return {"side": "", "confidence": 0.0, "source": "side_icon_empty"}

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        b, g, r = cv2.split(roi)
        # Синие/голубые UI-пиксели CT. Условие по B/R отсекает тёплый фон карты.
        ct_mask = (
            (hsv[:, :, 0] >= 82)
            & (hsv[:, :, 0] <= 128)
            & (hsv[:, :, 1] >= 24)
            & (hsv[:, :, 2] >= 95)
            & (b.astype(np.int16) > r.astype(np.int16) + 8)
        )
        # Тёплые UI-пиксели T. Вес ниже, потому что фон Dust2 тоже тёплый.
        t_mask = (
            (hsv[:, :, 0] >= 6)
            & (hsv[:, :, 0] <= 36)
            & (hsv[:, :, 1] >= 85)
            & (hsv[:, :, 2] >= 145)
            & (r.astype(np.int16) > b.astype(np.int16) + 35)
        )
        white_mask = (hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 150)

        ct_score = int(np.count_nonzero(ct_mask))
        t_score_raw = int(np.count_nonzero(t_mask))
        white_score = int(np.count_nonzero(white_mask))
        # Компенсируем оранжевый фон карты: T считаем только если CT-сигнала
        # почти нет, а тёплый сигнал заметно сильный.
        t_score = int(t_score_raw * 0.18)

        candidate = ""
        confidence = 0.0
        if ct_score >= 180:
            candidate = "CT"
            confidence = min(1.0, 0.55 + ct_score / 900.0)
        elif ct_score < 90 and t_score_raw >= 900 and white_score >= 120:
            candidate = "T"
            confidence = min(0.85, 0.45 + t_score / 700.0)

        if candidate and candidate == self._side_last_candidate:
            self._side_detect_streak += 1
        else:
            self._side_detect_streak = 1 if candidate else 0
            self._side_last_candidate = candidate or None

        stable = bool(candidate and (confidence >= 0.70 or self._side_detect_streak >= 2))
        side = candidate if stable else ""
        return {
            "side": side,
            "candidate": candidate,
            "confidence": round(confidence if stable else min(confidence, 0.49), 3),
            "source": "player_side_icon",
            "ct_score": ct_score,
            "t_score_raw": t_score_raw,
            "white_score": white_score,
            "streak": self._side_detect_streak,
        }

    def _update_player_side_vote(self, detected_side, confidence: float, ts: float) -> None:
        """
        Гистерезис стороны POV (фикс класса ошибок B из оценок 11–12.06).

        Раньше: любой кадр с conf>=0.55 переписывал player_side → сторона
        скакала CT↔T внутри сессии и инвертировала «наш/враг».
        Теперь: установка с нуля — 3 одинаковых голоса подряд; переключение
        уже выбранной стороны — только если >=10 из последних 12 голосов
        против текущей и они растянуты минимум на 4 секунды.
        """
        if detected_side not in {"CT", "T"} or confidence < 0.55:
            return
        self._side_votes.append((ts, detected_side))

        if self.player_side is None:
            recent = [s for _, s in list(self._side_votes)[-3:]]
            if len(recent) == 3 and len(set(recent)) == 1:
                self.player_side = detected_side
                logger.info("player_side установлен автодетектом: %s", detected_side)
            return

        if detected_side == self.player_side:
            return

        votes = list(self._side_votes)
        if len(votes) < 12:
            return
        window = votes[-12:]
        against = [s for _, s in window if s != self.player_side]
        span = window[-1][0] - window[0][0]
        if len(against) >= 10 and span >= 4.0:
            logger.warning(
                "player_side переключён %s → %s (устойчивое большинство %d/12 за %.1f с)",
                self.player_side, detected_side, len(against), span,
            )
            self.player_side = detected_side
            self._side_votes.clear()

    def _track_alive_counts(self, frame_bgr: np.ndarray, frame_ts: float) -> None:
        """Дешёвый (без OCR) трекинг счётчиков живых — сигнал для атрибуции фрагов."""
        if frame_ts - self._last_alive_parse_ts < 0.5:
            return
        self._last_alive_parse_ts = frame_ts
        try:
            if self._alive_parser is None:
                h, w = frame_bgr.shape[:2]
                self._alive_parser = HUDParser(resolution=(w, h), ocr_engine=None)
            alive_t = self._alive_parser._count_alive_by_color(
                self._alive_parser._get_roi(frame_bgr, "alive_t"), "t"
            )
            alive_ct = self._alive_parser._count_alive_by_color(
                self._alive_parser._get_roi(frame_bgr, "alive_ct"), "ct"
            )
            self._alive_history.append((frame_ts, alive_t, alive_ct))
            self._last_alive_t = alive_t
            self._last_alive_ct = alive_ct
        except Exception as exc:  # noqa: BLE001
            logger.debug("alive-счётчики не распознаны: %s", exc)

    def get_alive_victim_side(self, kill_ts: float) -> Optional[str]:
        """Сторона жертвы по падению счётчика живых вокруг момента фрага (или None)."""
        return infer_alive_victim_side(list(self._alive_history), kill_ts)

    def _detect_pov_life_state(self, frame_bgr: np.ndarray) -> dict:
        """Оценивает смерть наблюдаемого игрока по HUD + death overlay."""
        try:
            h_f, w_f = frame_bgr.shape[:2]
            cx0, cy0 = int(w_f * 0.25), int(h_f * 0.30)
            cx1, cy1 = int(w_f * 0.75), int(h_f * 0.75)
            center = frame_bgr[cy0:cy1, cx0:cx1]
            if center.size == 0:
                return {"we_died": False, "reason": "empty_center"}

            gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
            black_ratio = float(np.mean(gray < 22))
            dim_ratio = float(np.mean(gray < 45))
            b, g, r = cv2.split(center)
            red_mask = (
                (r > 45)
                & (r > (g.astype(np.float32) * 1.25))
                & (r > (b.astype(np.float32) * 1.25))
                & ((r.astype(np.int16) - g.astype(np.int16)) > 18)
                & (gray < 145)
            )
            death_red_ratio = float(np.mean(red_mask))

            hud_rois = ("hp", "armor", "money", "ammo")
            hud_activity = {
                name: round(self._roi_activity(self._scaled_roi(frame_bgr, name)), 4)
                for name in hud_rois
            }
            visible_hud_blocks = sum(1 for score in hud_activity.values() if score >= 0.045)
            hud_visible = visible_hud_blocks >= 2
            hud_missing = visible_hud_blocks <= 1

            visual_death = (
                black_ratio > 0.55
                or death_red_ratio > 0.14
                or (dim_ratio > 0.70 and death_red_ratio > 0.045)
            )
            strong_blackout = black_ratio > 0.80
            death_candidate = (hud_missing and visual_death) or strong_blackout

            if black_ratio > 0.70:
                self._black_screen_streak += 1
            else:
                self._black_screen_streak = 0

            if death_candidate:
                self._pov_dead_streak += 1
                self._pov_alive_streak = 0
            elif hud_visible:
                self._pov_alive_streak += 1
                self._pov_dead_streak = 0
            else:
                self._pov_dead_streak = max(0, self._pov_dead_streak - 1)

            we_died = self._pov_dead_streak >= 2
            confidence = min(
                1.0,
                (0.35 if hud_missing else 0.0)
                + min(0.45, black_ratio * 0.55)
                + min(0.35, death_red_ratio * 1.8)
                + (0.20 if self._black_screen_streak >= 2 else 0.0),
            )

            reasons = []
            if hud_missing:
                reasons.append("hud_missing")
            if black_ratio > 0.55:
                reasons.append("blackout")
            if death_red_ratio > 0.045:
                reasons.append("red_death_overlay")
            if strong_blackout:
                reasons.append("strong_blackout")

            return {
                "we_died": bool(we_died),
                "hud_visible": bool(hud_visible),
                "hud_missing": bool(hud_missing),
                "visible_hud_blocks": int(visible_hud_blocks),
                "hud_activity": hud_activity,
                "black_ratio": round(black_ratio, 4),
                "dim_ratio": round(dim_ratio, 4),
                "death_red_ratio": round(death_red_ratio, 4),
                "death_confidence": round(confidence, 3),
                "dead_streak": int(self._pov_dead_streak),
                "alive_streak": int(self._pov_alive_streak),
                "reasons": reasons,
            }
        except Exception as exc:
            logger.debug("POV life detector failed: %s", exc)
            return {"we_died": False, "reason": "error"}

    def _detect_we_died(self, frame_bgr: np.ndarray) -> bool:
        """Совместимость: новый детектор возвращает расширенное состояние."""
        return bool(self._detect_pov_life_state(frame_bgr).get("we_died"))

    def _parse_minimap_for_frame(self, frame_bgr: np.ndarray, frame_ts: float) -> dict | None:
        """Быстро читает позиции с миникарты без OCR, не чаще заданного интервала."""
        if not self.enable_minimap:
            return None
        if self._last_minimap_state and frame_ts - self._last_minimap_parse_ts < self.minimap_interval:
            return self._last_minimap_state
        try:
            if self._minimap_parser is None:
                h, w = frame_bgr.shape[:2]
                self._minimap_parser = HUDParser(resolution=(w, h), ocr_engine=None)
                self._minimap_parser.force_static_minimap = self.radar_fixed
            state = self._minimap_parser._parse_minimap(frame_bgr)
            if state:
                self._last_minimap_state = asdict(state)
                self._last_minimap_parse_ts = frame_ts
        except Exception as exc:
            logger.debug("Миникарта не распознана: %s", exc)
        return self._last_minimap_state

    def _detect_killfeed_events(
        self,
        frame_bgr: np.ndarray,
        frame_data: dict,
        frame_orig: np.ndarray | None = None,
    ) -> list[dict]:
        """Лёгкий realtime-детектор убийств по killfeed-полосе.

        Анализ идёт по кадру ПОЛНОГО разрешения (frame_orig): на ужатом до
        1280px кадре красная рамка POV-записи и тонкие цветные ники теряются.
        """
        if not self.enable_killfeed or _kf_detect_kill is None:
            return []
        if frame_orig is not None:
            frame_bgr = frame_orig

        ts = float(frame_data.get("timestamp", 0.0))
        fid = int(frame_data.get("frame_id", 0))
        if ts < 5.0:
            return []

        h, w = frame_bgr.shape[:2]
        roi = ROI_PRESETS_1080P.get("killfeed", (1388, 76, 524, 196))
        scale_x = w / 1920
        scale_y = h / 1080
        x1 = max(0, int(roi[0] * scale_x))
        y1 = max(0, int(roi[1] * scale_y))
        x2 = min(w, int((roi[0] + roi[2]) * scale_x))
        y2 = min(h, int((roi[1] + roi[3]) * scale_y))
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return []

        line_h = max(20, int(40 * scale_y))
        events: list[dict] = []
        # Проверяем строки killfeed независимо. Для trade-kill старая запись
        # остаётся сверху, а ответный фраг появляется ниже; глобальный cooldown
        # в этом месте превращал размен в отдельный smoke/Yolo-эвент.
        max_lines = min(len(self._kf_prev_grays), max(1, crop.shape[0] // line_h))
        for line_idx in range(max_lines):
            if line_idx < len(self._kf_line_cooldown_until) and ts < self._kf_line_cooldown_until[line_idx]:
                continue
            ly1 = line_idx * line_h
            ly2 = min(crop.shape[0], (line_idx + 1) * line_h)
            line = crop[ly1:ly2]
            gray = cv2.cvtColor(line, cv2.COLOR_BGR2GRAY)
            prev = self._kf_prev_grays[line_idx]

            if prev is not None and prev.shape == gray.shape:
                diff = np.abs(gray.astype(np.int16) - prev.astype(np.int16))
                changed = int(np.count_nonzero(diff > 25))
                change_ratio = changed / gray.size if gray.size else 0.0
                # Ответный фраг часто появляется второй/третьей строкой и даёт
                # только 5-10% изменившихся пикселей: сама строка короткая,
                # а фон почти не меняется. Цветовые фильтры внутри
                # _kf_detect_kill отсекают шум, поэтому нижний порог можно
                # держать ниже, чем в офлайн-пайплайне.
                if 0.05 <= change_ratio <= 0.80:
                    before = len(self._killfeed_events)
                    hud_parser = None
                    if self.killfeed_ocr:
                        if self._hud_parser is None:
                            self._hud_parser = HUDParser(resolution=(w, h), ocr_engine="easyocr")
                        hud_parser = self._hud_parser

                    detected = _kf_detect_kill(
                        line,
                        fid,
                        ts,
                        change_ratio,
                        self._killfeed_events,
                        logger,
                        40,
                        10000,
                        line_idx=line_idx,
                        kf_verbose=False,
                        hud_parser=hud_parser,
                    )
                    if detected and len(self._killfeed_events) > before:
                        kf = self._killfeed_events[-1]
                        # Независимые сигналы для мультисигнальной атрибуции
                        # (client/kill_attribution.py): красная рамка записи
                        # killfeed (участие POV-игрока) и падение счётчика
                        # живых. Слияние выполняет realtime_lab при аннотации.
                        highlight = detect_pov_highlight(line)
                        events.append({
                            "timestamp": ts,
                            "event_type": "player_killed",
                            "details": {
                                "frame_id": fid,
                                "source_frame_time": ts,
                                "killer_side": kf.get("killer_side"),
                                "victim_side": kf.get("victim_side"),
                                "player_side": self.player_side,
                                "source": "killfeed",
                                "side_method": "ocr" if self.killfeed_ocr else "visual_color",
                                "change_ratio": kf.get("change_ratio"),
                                "color_pixels": kf.get("color_pixels"),
                                "pov_highlight": bool(highlight.get("highlight")),
                                "pov_highlight_strength": float(highlight.get("strength", 0.0)),
                                "alive_victim_side": self.get_alive_victim_side(ts),
                                "nick_match_ratio": float(kf.get("nick_match_ratio", 0.0) or 0.0),
                                "nick_match_role": str(kf.get("nick_match_role", "") or ""),
                            },
                        })
                        # Killfeed-запись висит на экране несколько секунд,
                        # поэтому cooldown оставляем, но только для строки,
                        # где уже поймали запись.
                        self._kf_line_cooldown_until[line_idx] = ts + 6.0
                        self._kf_cooldown_until = min(self._kf_line_cooldown_until)
                        self._kf_prev_grays[line_idx] = gray.copy()
                        break

            self._kf_prev_grays[line_idx] = gray.copy()

        return events

    def _detect_events_for_frame(
        self,
        frame_data: dict,
        frame_bgr: np.ndarray,
        frame_orig: np.ndarray | None = None,
    ) -> list[dict]:
        """
        Проверяет новый кадр относительно буфера и эмитит realtime-события.
        Возвращает список новых событий (если есть).
        """
        events: list[dict] = []
        tracks = frame_data.get("tracks", [])
        ts = frame_data.get("timestamp", 0.0)
        fid = frame_data.get("frame_id", 0)

        # --- smoke_deployed / molly_deployed ---
        for tr in tracks:
            cls = str(tr.get("class", ""))
            tid = int(tr.get("track_id", -1))
            if tid < 0:
                continue
            cx = float(tr.get("center_x", 0.0))
            cy = float(tr.get("center_y", 0.0))

            if _is_smoke(cls) and tid not in self._known_smoke_ids:
                self._known_smoke_ids.add(tid)
                # Spatial guard поверх track_id: повтор того же дыма рядом и
                # недавно (новый track_id != новый дым) помечается флагом и не
                # озвучивается (фильтруется в realtime_lab), но остаётся в логе.
                deduped = not self._utility_debounce.should_emit("smoke_deployed", cx, cy, ts)
                events.append({
                    "timestamp": ts,
                    "event_type": "smoke_deployed",
                    "details": {
                        "frame_id": fid, "track_id": tid,
                        "center_x": round(cx, 1), "center_y": round(cy, 1),
                        "deduped_by_spatial_debounce": deduped,
                    },
                })

            if _is_molly(cls) and tid not in self._known_molly_ids:
                self._known_molly_ids.add(tid)
                deduped = not self._utility_debounce.should_emit("molly_deployed", cx, cy, ts)
                events.append({
                    "timestamp": ts,
                    "event_type": "molly_deployed",
                    "details": {
                        "frame_id": fid, "track_id": tid,
                        "center_x": round(cx, 1), "center_y": round(cy, 1),
                        "deduped_by_spatial_debounce": deduped,
                    },
                })

        # --- player_disappeared ---
        current_player_ids: set[int] = set()
        for tr in tracks:
            cls = str(tr.get("class", ""))
            if not _is_player(cls):
                continue
            tid = int(tr.get("track_id", -1))
            if tid < 0:
                continue
            current_player_ids.add(tid)
            self._last_seen[tid] = fid
            self._player_kind[tid] = "T" if _is_t(cls) else "CT"
            self._dead_emitted[tid] = False

        for tid, last_fid in list(self._last_seen.items()):
            if tid in current_player_ids:
                continue
            gap = fid - last_fid
            if gap >= self.miss_frames and not self._dead_emitted.get(tid, False):
                events.append({
                    "timestamp": ts,
                    "event_type": "player_disappeared",
                    "details": {
                        "frame_id": fid,
                        "track_id": tid,
                        "side": self._player_kind.get(tid, "?"),
                        "missing_frames": gap,
                    },
                })
                self._dead_emitted[tid] = True

        # --- engagement ---
        ts_list, cts_list = [], []
        for tr in tracks:
            cls = str(tr.get("class", ""))
            tid = int(tr.get("track_id", -1))
            cx = float(tr.get("center_x", 0))
            cy = float(tr.get("center_y", 0))
            if _is_t(cls):
                ts_list.append((tid, cx, cy))
            elif _is_ct(cls):
                cts_list.append((tid, cx, cy))

        engaged_now = False
        best_pair = None
        for tid_t, xt, yt in ts_list:
            for tid_c, xc, yc in cts_list:
                d = math.hypot(xt - xc, yt - yc)
                if d < self.engagement_px:
                    engaged_now = True
                    if best_pair is None or d < best_pair[2]:
                        best_pair = (tid_t, tid_c, d)

        if engaged_now and not self._prev_engaged and best_pair:
            events.append({
                "timestamp": ts,
                "event_type": "engagement",
                "details": {
                    "frame_id": fid,
                    "t_track_id": best_pair[0],
                    "ct_track_id": best_pair[1],
                        "distance_px": round(best_pair[2], 2),
                },
            })
        self._prev_engaged = engaged_now

        # --- POV-смерть ---
        current_we_died = bool((frame_data.get("game_state") or {}).get("we_died"))
        if current_we_died and not self._last_we_died_state:
            events.append({
                "timestamp": ts,
                "event_type": "we_died",
                "details": {
                    "frame_id": fid,
                    "player_side": self.player_side,
                    "source": "pov_black_screen",
                },
            })
        self._last_we_died_state = current_we_died

        events.extend(self._detect_killfeed_events(frame_bgr, frame_data, frame_orig=frame_orig))

        return events

    def _capture_loop(self):
        """Основной цикл: захват → детекция → буферизация (работает в фоновом потоке)."""
        self._ensure_resources()
        logger.info("Реалтайм-детектор запущен (интервал %.2f сек)", self.capture_interval)

        while self._running:
            t0 = time.monotonic()

            try:
                # 1. Захват кадра из выбранного источника
                frame_bgr, frame_orig, source_ts = self._read_source_frame()
                if frame_bgr is None:
                    if self.video_path and self._video_eof:
                        logger.info("Видеоисточник закончился: %s", self.video_path)
                        self._running = False
                        break
                    time.sleep(0.1)
                    continue

                # 2. YOLO + фичи (HUD-сигналы — с кадра полного разрешения)
                frame_data = self._process_frame(
                    frame_bgr, source_ts=source_ts, frame_orig=frame_orig
                )
                frame_data["processing_ms"] = round((time.monotonic() - t0) * 1000, 1)

                # 3. Добавляем в буфер
                self._frame_buffer.append(frame_data)

                # 4. Детекция событий (киллфид — с кадра полного разрешения)
                new_events = self._detect_events_for_frame(
                    frame_data, frame_bgr, frame_orig=frame_orig
                )

                # 5. Добавляем в очередь событий
                if new_events:
                    with self._event_lock:
                        self._event_queue.extend(new_events)
                    self._events_seen += len(new_events)
                    logger.info("Обнаружено %d событий: %s",
                                len(new_events),
                                [e["event_type"] for e in new_events])

            except Exception as e:
                self._last_error = str(e)
                logger.error("Ошибка в capture_loop: %s", e, exc_info=True)

            elapsed_ms = (time.monotonic() - t0) * 1000
            self._processed_frames += 1
            self._processing_total_ms += elapsed_ms
            self._last_processing_ms = elapsed_ms

            # Соблюдаем интервал захвата
            elapsed = elapsed_ms / 1000
            sleep_time = max(0, self.capture_interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)

    def start(self):
        """Запускает детектор в фоновом потоке."""
        if self._running:
            logger.warning("Детектор уже запущен")
            return
        self._running = True
        self._started_at = time.monotonic()
        self._processed_frames = 0
        self._events_seen = 0
        self._frame_counter = 0
        self._video_next_frame = 0
        self._video_eof = False
        self._frame_buffer.clear()
        self._event_queue.clear()
        self._streaks.clear()
        self._last_seen.clear()
        self._player_kind.clear()
        self._dead_emitted.clear()
        self._known_smoke_ids.clear()
        self._known_molly_ids.clear()
        self._utility_debounce.reset()
        self._killfeed_events = []
        self._kf_prev_grays = [None, None, None]
        self._kf_line_cooldown_until = [0.0, 0.0, 0.0]
        self._kf_cooldown_until = 0.0
        self._black_screen_streak = 0
        self._pov_dead_streak = 0
        self._pov_alive_streak = 0
        self._last_pov_life_state = {}
        self._last_side_state = {}
        self._side_detect_streak = 0
        self._side_last_candidate = None
        self._last_we_died_state = False
        self._last_minimap_state = None
        self._last_minimap_parse_ts = -999.0
        self._prev_engaged = False
        self._processing_total_ms = 0.0
        self._last_processing_ms = 0.0
        self._last_error = None
        self._recent_debug_frames.clear()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info("Реалтайм-детектор запущен в фоне")

    def stop(self):
        """Останавливает фоновый поток."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._capturer:
            self._capturer.close()
            self._capturer = None
        if self._video_cap:
            self._video_cap.release()
            self._video_cap = None
        self._hud_parser = None
        self._minimap_parser = None
        logger.info("Реалтайм-детектор остановлен")

    def get_new_events(self) -> list[dict]:
        """
        Забирает все накопившиеся события и очищает очередь.
        Вызывается из Realtime Lab.
        """
        with self._event_lock:
            events = list(self._event_queue)
            self._event_queue.clear()
        return events

    def _store_debug_frame(
        self,
        frame_bgr: np.ndarray,
        detections: list[dict],
        raw_counts: dict,
        stable_counts: dict,
        source_ts: float,
    ) -> None:
        """Сохраняет последний кадр с YOLO-рамками для debug-панели."""
        canvas = frame_bgr.copy()
        colors = {
            "ct-player": (255, 160, 70),
            "t-player": (70, 170, 255),
            "smoke": (180, 180, 180),
            "molly": (60, 90, 255),
        }

        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.get("bbox", [0, 0, 0, 0])]
            cls = str(det.get("class", ""))
            conf = float(det.get("confidence", 0.0))
            tid = int(det.get("track_id", -1))
            stable = bool(det.get("stable"))
            color = colors.get(cls, (90, 220, 120))
            thickness = 3 if stable else 1
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
            label = f"{cls} {conf:.2f}"
            if tid >= 0:
                label += f" #{tid}"
            if not stable:
                label += " raw"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(canvas, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 3, max(12, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

        if self.enable_killfeed:
            h, w = canvas.shape[:2]
            roi = ROI_PRESETS_1080P.get("killfeed", (1388, 76, 524, 196))
            sx, sy = w / 1920, h / 1080
            x1 = max(0, int(roi[0] * sx))
            y1 = max(0, int(roi[1] * sy))
            x2 = min(w, int((roi[0] + roi[2]) * sx))
            y2 = min(h, int((roi[1] + roi[3]) * sy))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 255), 2)
            cv2.putText(
                canvas,
                "killfeed ROI",
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 255),
                2,
                cv2.LINE_AA,
            )

        if self.enable_minimap:
            h, w = canvas.shape[:2]
            roi = ROI_PRESETS_1080P.get("minimap", (4, 7, 290, 286))
            sx, sy = w / 1920, h / 1080
            x1 = max(0, int(roi[0] * sx))
            y1 = max(0, int(roi[1] * sy))
            x2 = min(w, int((roi[0] + roi[2]) * sx))
            y2 = min(h, int((roi[1] + roi[3]) * sy))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (120, 255, 120), 2)
            cv2.putText(
                canvas,
                "minimap ROI",
                (x1, min(h - 8, y2 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (120, 255, 120),
                2,
                cv2.LINE_AA,
            )

        summary = (
            f"raw T={raw_counts['t_count']} CT={raw_counts['ct_count']} "
            f"S={raw_counts['smoke_count']} M={raw_counts['molly_count']} | "
            f"stable T={stable_counts['t_count']} CT={stable_counts['ct_count']} "
            f"S={stable_counts['smoke_count']} M={stable_counts['molly_count']}"
        )
        cv2.rectangle(canvas, (8, 8), (min(canvas.shape[1] - 8, 860), 42), (10, 12, 15), -1)
        cv2.putText(canvas, summary, (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 240, 245), 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"t={source_ts:.1f}s",
            (min(canvas.shape[1] - 180, 880), 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (230, 240, 245),
            2,
            cv2.LINE_AA,
        )

        ok, encoded = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        with self._debug_lock:
            self._last_raw_counts = dict(raw_counts)
            self._last_stable_counts = dict(stable_counts)
            self._last_detections = list(detections)
            if ok:
                jpg = encoded.tobytes()
                self._last_debug_jpeg = jpg
                self._recent_debug_frames.append((source_ts, jpg))

    def get_current_scene(self) -> dict:
        """Возвращает последний обработанный кадр (текущую сцену) для промпт-билдера."""
        if self._frame_buffer:
            return self._frame_buffer[-1]
        return {"t_count": 0, "ct_count": 0, "smoke_count": 0, "molly_count": 0, "tracks": []}

    def get_frame_buffer(self) -> list[dict]:
        """Копия буфера последних кадров для диагностики и контекстных проверок."""
        return list(self._frame_buffer)

    def get_latest_frame_bgr(self) -> "Optional[np.ndarray]":
        """Последний кадр (BGR) для детекции баннера конца раунда (итерация 8).
        Декодирует последний debug-JPEG. Возвращает None, если кадра нет."""
        try:
            with self._debug_lock:
                jpg = self._last_debug_jpeg
            if not jpg:
                return None
            return cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:  # noqa: BLE001
            return None

    def get_stats(self) -> dict:
        """Лёгкая статистика для realtime-интерфейса."""
        elapsed = time.monotonic() - self._started_at if self._started_at else 0.0
        avg_ms = self._processing_total_ms / self._processed_frames if self._processed_frames else 0.0
        return {
            "running": self._running,
            "elapsed_sec": round(elapsed, 1),
            "frames_processed": self._processed_frames,
            "effective_fps": round(self._processed_frames / elapsed, 2) if elapsed > 0 else 0.0,
            "avg_processing_ms": round(avg_ms, 1),
            "last_processing_ms": round(self._last_processing_ms, 1),
            "events_seen": self._events_seen,
            "buffer_size": len(self._frame_buffer),
            "raw_counts": dict(self._last_raw_counts),
            "stable_counts": dict(self._last_stable_counts),
            "detections": list(self._last_detections[-20:]),
            "source_shape": self._last_source_shape,
            "crop": self._last_crop,
            "processed_shape": self._last_processed_shape,
            "minimap": self._last_minimap_state,
            "pov_life_state": dict(self._last_pov_life_state),
            "player_side_state": dict(self._last_side_state),
            "last_error": self._last_error,
        }

    def get_debug_jpeg(self) -> bytes | None:
        """Последний обработанный кадр с YOLO-рамками."""
        with self._debug_lock:
            return self._last_debug_jpeg

    def save_debug_artifacts(self, output_dir: Path, stem: str, clip_seconds: float = 5.0) -> dict:
        """Сохраняет debug-скриншот и короткий pre-roll клип для разбора комментария."""
        output_dir.mkdir(parents=True, exist_ok=True)
        with self._debug_lock:
            screenshot = self._last_debug_jpeg
            frames = list(self._recent_debug_frames)
            stats = self.get_stats()

        result: dict = {"stats": stats, "screenshot": None, "clip": None, "clip_frames": 0}
        if screenshot:
            shot_path = output_dir / f"{stem}.jpg"
            shot_path.write_bytes(screenshot)
            result["screenshot"] = str(shot_path)

        if frames:
            last_ts = frames[-1][0]
            selected = [(ts, jpg) for ts, jpg in frames if last_ts - ts <= clip_seconds]
            if len(selected) >= 2:
                first = cv2.imdecode(np.frombuffer(selected[0][1], dtype=np.uint8), cv2.IMREAD_COLOR)
                if first is not None:
                    h, w = first.shape[:2]
                    raw_clip_path = output_dir / f"{stem}_raw.mp4"
                    clip_path = output_dir / f"{stem}.mp4"
                    fps = max(1.0, min(12.0, len(selected) / max(clip_seconds, 0.1)))
                    writer = cv2.VideoWriter(
                        str(raw_clip_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (w, h),
                    )
                    if writer.isOpened():
                        written = 0
                        for _, jpg in selected:
                            frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                            if frame is None:
                                continue
                            if frame.shape[:2] != (h, w):
                                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
                            writer.write(frame)
                            written += 1
                        writer.release()
                        if written:
                            ffmpeg = shutil.which("ffmpeg")
                            if ffmpeg:
                                converted = output_dir / f"{stem}_h264.mp4"
                                cmd = [
                                    ffmpeg,
                                    "-y",
                                    "-loglevel",
                                    "error",
                                    "-i",
                                    str(raw_clip_path),
                                    "-an",
                                    "-c:v",
                                    "libx264",
                                    "-pix_fmt",
                                    "yuv420p",
                                    "-movflags",
                                    "+faststart",
                                    str(converted),
                                ]
                                proc = subprocess.run(cmd, capture_output=True, text=True)
                                if proc.returncode == 0 and converted.exists() and converted.stat().st_size > 0:
                                    converted.replace(clip_path)
                                    raw_clip_path.unlink(missing_ok=True)
                                else:
                                    raw_clip_path.replace(clip_path)
                            else:
                                raw_clip_path.replace(clip_path)
                            result["clip"] = str(clip_path)
                            result["clip_frames"] = written
                    else:
                        writer.release()

        return result
