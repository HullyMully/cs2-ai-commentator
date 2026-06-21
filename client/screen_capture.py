"""
Модуль захвата экрана для клиентской части ИИ-комментатора.

Делает скриншот экрана (или конкретного окна) и возвращает его как numpy-массив BGR,
готовый для передачи в YOLOv8.

Для новичка:
- Захват экрана — это получение «фотографии» того, что сейчас отображается на мониторе.
- mss (MSSScreenShot) — быстрая кроссплатформенная библиотека для скриншотов.
  Работает быстрее, чем PIL.ImageGrab, потому что обращается к ОС напрямую через C-API.
- Результат — numpy-массив формата BGR (Blue-Green-Red), как ожидает OpenCV и YOLO.

Использование:
    capturer = ScreenCapturer()
    frame_bgr = capturer.capture()  # numpy (H, W, 3), dtype=uint8, BGR
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger("screen-capture")


class ScreenCapturer:
    """
    Захватывает экран через библиотеку mss (кроссплатформенно: macOS, Windows, Linux).

    monitor_index — какой монитор захватывать:
        0 — все мониторы как одно изображение (не рекомендуется: слишком широко)
        1 — основной монитор (по умолчанию)
        2, 3, ... — дополнительные мониторы
    region — опционально: (left, top, width, height) для захвата только части экрана.
             Полезно, если CS2 запущен в окне и вы знаете его позицию.
    """

    def __init__(
        self,
        monitor_index: int = 1,
        region: Optional[tuple[int, int, int, int]] = None,
    ):
        self.monitor_index = monitor_index
        self.region = region
        # mss инициализируется лениво — не все системы имеют X11/Quartz при импорте
        self._sct = None

    def _ensure_sct(self):
        """Создаёт объект mss при первом вызове."""
        if self._sct is None:
            import mss
            self._sct = mss.mss()

    def capture(self) -> np.ndarray:
        """
        Захватывает один кадр экрана.

        Возвращает:
            numpy.ndarray формата BGR, dtype=uint8, shape=(height, width, 3)

        Скорость: на MacBook Pro ~3–5 мс на скриншот (1920×1080).
        """
        self._ensure_sct()

        if self.region:
            # Захват конкретной области экрана
            left, top, width, height = self.region
            monitor = {"left": left, "top": top, "width": width, "height": height}
        else:
            # Захват всего монитора
            monitor = self._sct.monitors[self.monitor_index]

        # sct.grab возвращает ScreenShot-объект с данными BGRA (4 канала: Blue, Green, Red, Alpha)
        screenshot = self._sct.grab(monitor)

        # Преобразуем в numpy: BGRA → BGR (удаляем альфа-канал, он не нужен для YOLO)
        frame_bgra = np.array(screenshot, dtype=np.uint8)
        frame_bgr = cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2BGR)

        return frame_bgr

    def capture_and_resize(self, target_width: int = 1280) -> np.ndarray:
        """
        Захватывает экран и масштабирует до target_width (с сохранением пропорций).

        Зачем: YOLOv8n обучена на 640×640, но принимает любой размер и сама масштабирует.
        Однако если монитор 4K (3840×2160), передавать полный кадр расточительно:
        YOLO всё равно уменьшит до 640, а мы потратим CPU на передачу лишних пикселей.
        target_width=1280 — хороший баланс между качеством детекции и скоростью.
        """
        frame = self.capture()
        h, w = frame.shape[:2]

        if w <= target_width:
            return frame

        scale = target_width / w
        new_h = int(h * scale)
        # INTER_AREA — лучший метод для уменьшения (не даёт муар, быстрее бикубического)
        resized = cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)
        return resized

    def get_monitor_info(self) -> dict:
        """Информация о текущем мониторе (для отладки и конфигурации)."""
        self._ensure_sct()
        mon = self._sct.monitors[self.monitor_index]
        return {
            "index": self.monitor_index,
            "left": mon["left"],
            "top": mon["top"],
            "width": mon["width"],
            "height": mon["height"],
        }

    def close(self):
        """Освобождает ресурсы mss."""
        if self._sct:
            self._sct.close()
            self._sct = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def benchmark_capture(n_frames: int = 100) -> None:
    """
    Замер производительности захвата экрана.
    Полезно для дипломной работы: показывает, что захват ~3-5 мс/кадр (200-300 FPS).
    """
    capturer = ScreenCapturer()
    info = capturer.get_monitor_info()
    print(f"Монитор: {info['width']}x{info['height']}")

    t0 = time.perf_counter()
    for _ in range(n_frames):
        capturer.capture()
    elapsed = time.perf_counter() - t0

    fps = n_frames / elapsed
    ms_per_frame = elapsed / n_frames * 1000
    print(f"Захвачено {n_frames} кадров за {elapsed:.2f} сек")
    print(f"Скорость: {fps:.1f} FPS ({ms_per_frame:.1f} мс/кадр)")

    capturer.close()


if __name__ == "__main__":
    benchmark_capture()
