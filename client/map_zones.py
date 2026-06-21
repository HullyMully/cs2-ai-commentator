"""
Мультикартовая привязка координат миникарты → именованные зоны (callouts).

Ответ на замечание рецензента №3: «привязка зон реализована только для Dust2;
для турниров с ротацией карт нужно расширение на другие популярные карты».

Архитектура (обобщение прежнего dust2_map.py):
  - Зоны хранятся ПО КАРТАМ. Для каждой карты два источника:
      1) полигоны из data/maps/{map}_zones.json (точно; рисуются в
         отдельном dev-инструменте до финальной сборки); zone_confidence = 1.0
      2) прямоугольники RECT_ZONES_BY_MAP[map] в коде (приближение);
         zone_confidence = 0.5
  - Есть «активная карта»: set_active_map("mirage"); дальше get_zone_name(x, y)
    работает по ней. Это позволяет переключать карту при ротации без правок кода.
  - dust2_map.py оставлен как тонкий совместимый шим (re-export).

Использование:
    from client.map_zones import set_active_map, get_zone_name_ru
    set_active_map("mirage")
    get_zone_name_ru(0.5, 0.3)   # → callout на Mirage

Координаты прямоугольников для Mirage/Inferno — резервное приближение. Для
защиты используются готовые JSON-полигоны из data/maps/.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_MAPS_DIR = Path(__file__).resolve().parent.parent / "data" / "maps"


# ── Типы зон ──────────────────────────────────────────────────────────────────

@dataclass
class MapZone:
    """Зона-прямоугольник (нормализованные координаты 0..1)."""
    name: str
    name_ru: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    priority: int = 0

    def contains(self, x: float, y: float) -> bool:
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max


@dataclass
class PolygonZone:
    """Зона-многоугольник (нормализованные координаты)."""
    name: str
    name_ru: str
    polygon: list[tuple[float, float]]
    priority: int = 3

    def contains(self, x: float, y: float) -> bool:
        n = len(self.polygon)
        if n < 3:
            return False
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = self.polygon[i]
            xj, yj = self.polygon[j]
            if (yi > y) != (yj > y):
                x_int = (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi
                if x < x_int:
                    inside = not inside
            j = i
        return inside


# ── Прямоугольные зоны по картам (приближение) ────────────────────────────────

DUST2_ZONES: list[MapZone] = [
    MapZone("a_site", "Плент А", 0.35, 0.58, 0.05, 0.25, 5),
    MapZone("a_long", "Лонг", 0.05, 0.35, 0.10, 0.45, 3),
    MapZone("a_short", "Шорт", 0.35, 0.55, 0.25, 0.45, 4),
    MapZone("a_ramp", "Рампа А", 0.55, 0.68, 0.10, 0.25, 4),
    MapZone("a_pit", "Ямка А", 0.20, 0.35, 0.05, 0.20, 4),
    MapZone("b_site", "Плент Б", 0.60, 0.85, 0.55, 0.80, 5),
    MapZone("b_tunnels", "Тоннели Б", 0.40, 0.62, 0.60, 0.85, 3),
    MapZone("b_doors", "Двери Б", 0.55, 0.70, 0.45, 0.60, 4),
    MapZone("b_window", "Окно Б", 0.65, 0.80, 0.45, 0.58, 4),
    MapZone("mid", "Мид", 0.30, 0.55, 0.40, 0.60, 2),
    MapZone("mid_doors", "Мид-дверь", 0.20, 0.35, 0.35, 0.55, 3),
    MapZone("xbox", "Иксбокс", 0.35, 0.50, 0.35, 0.48, 4),
    MapZone("ct_mid", "КТ-мид", 0.50, 0.68, 0.30, 0.48, 3),
    MapZone("t_spawn", "Т-респ", 0.10, 0.35, 0.65, 0.95, 1),
    MapZone("ct_spawn", "КТ-респ", 0.60, 0.85, 0.15, 0.40, 1),
    MapZone("t_ramp", "Т-рампа", 0.05, 0.25, 0.50, 0.70, 2),
    MapZone("outside_long", "Лонг-двери", 0.02, 0.18, 0.30, 0.50, 3),
]

# Mirage (радар fixed): A — справа сверху, B — слева, мид по центру.
MIRAGE_ZONES: list[MapZone] = [
    MapZone("a_site", "Плент А", 0.62, 0.88, 0.10, 0.32, 5),
    MapZone("a_ramp", "Рампа А", 0.60, 0.75, 0.30, 0.45, 4),
    MapZone("a_palace", "Дворец", 0.78, 0.95, 0.28, 0.50, 4),
    MapZone("a_tetris", "Тетрис", 0.55, 0.68, 0.18, 0.30, 3),
    MapZone("a_default", "Дефолт А", 0.66, 0.80, 0.18, 0.30, 3),
    MapZone("b_site", "Плент Б", 0.10, 0.34, 0.18, 0.42, 5),
    MapZone("b_apps", "Апартаменты", 0.05, 0.22, 0.05, 0.20, 4),
    MapZone("b_market", "Маркет", 0.28, 0.45, 0.30, 0.48, 4),
    MapZone("b_van", "Фургон", 0.12, 0.26, 0.40, 0.52, 3),
    MapZone("mid", "Мид", 0.40, 0.62, 0.40, 0.62, 2),
    MapZone("mid_window", "Окно", 0.45, 0.58, 0.30, 0.42, 4),
    MapZone("mid_connector", "Коннектор", 0.55, 0.70, 0.45, 0.60, 3),
    MapZone("mid_jungle", "Джангл", 0.60, 0.74, 0.55, 0.68, 3),
    MapZone("mid_top", "Топ-мид", 0.35, 0.50, 0.52, 0.66, 3),
    MapZone("ct_spawn", "КТ-респ", 0.70, 0.92, 0.55, 0.78, 1),
    MapZone("t_spawn", "Т-респ", 0.25, 0.55, 0.75, 0.97, 1),
    MapZone("t_ramp", "Т-рампа", 0.45, 0.62, 0.66, 0.82, 2),
]

# Inferno (радар fixed): A — справа сверху (через апы/лонг), B — слева сверху
# (через банан), мид/центр между ними.
INFERNO_ZONES: list[MapZone] = [
    MapZone("a_site", "Плент А", 0.58, 0.84, 0.10, 0.34, 5),
    MapZone("a_apps", "Апартаменты", 0.62, 0.80, 0.32, 0.48, 4),
    MapZone("a_balcony", "Балкон", 0.78, 0.92, 0.12, 0.28, 4),
    MapZone("a_pit", "Ямка А", 0.50, 0.62, 0.14, 0.28, 4),
    MapZone("a_graveyard", "Кладбище", 0.46, 0.60, 0.05, 0.18, 3),
    MapZone("a_long", "Лонг", 0.55, 0.72, 0.48, 0.66, 3),
    MapZone("b_site", "Плент Б", 0.14, 0.40, 0.10, 0.34, 5),
    MapZone("b_banana", "Банан", 0.20, 0.38, 0.34, 0.60, 4),
    MapZone("b_car", "Машина", 0.16, 0.30, 0.18, 0.30, 4),
    MapZone("b_construction", "Стройка", 0.10, 0.24, 0.30, 0.44, 3),
    MapZone("mid", "Мид", 0.40, 0.60, 0.40, 0.62, 2),
    MapZone("mid_arch", "Арка", 0.42, 0.56, 0.30, 0.42, 3),
    MapZone("mid_boiler", "Бойлер", 0.48, 0.62, 0.60, 0.72, 3),
    MapZone("ct_spawn", "КТ-респ", 0.60, 0.84, 0.62, 0.82, 1),
    MapZone("t_spawn", "Т-респ", 0.30, 0.60, 0.78, 0.98, 1),
    MapZone("t_ramp", "Т-рампа", 0.34, 0.52, 0.64, 0.80, 2),
]

RECT_ZONES_BY_MAP: dict[str, list[MapZone]] = {
    "dust2": DUST2_ZONES,
    "mirage": MIRAGE_ZONES,
    "inferno": INFERNO_ZONES,
}

# Псевдонимы названий карт (как их может прислать клиент / HUD).
MAP_ALIASES = {
    "de_dust2": "dust2", "dust_2": "dust2", "d2": "dust2",
    "de_mirage": "mirage",
    "de_inferno": "inferno",
}

SUPPORTED_MAPS = sorted(RECT_ZONES_BY_MAP.keys())


def normalize_map_name(name: str) -> str:
    n = (name or "").strip().lower()
    return MAP_ALIASES.get(n, n)


# ── Состояние активной карты ──────────────────────────────────────────────────

_ACTIVE_MAP = "dust2"
_POLY_CACHE: dict[str, list[PolygonZone]] = {}


def set_active_map(name: str) -> str:
    """Переключает активную карту. Также прокидывает CURRENT_MAP в окружение
    (его читает server/prompt_builder.py). Возвращает нормализованное имя."""
    global _ACTIVE_MAP
    norm = normalize_map_name(name)
    if norm not in RECT_ZONES_BY_MAP:
        # Карта без разметки — продолжаем, но зоны будут unknown.
        pass
    _ACTIVE_MAP = norm or "dust2"
    os.environ["CURRENT_MAP"] = _ACTIVE_MAP
    return _ACTIVE_MAP


def get_active_map() -> str:
    return _ACTIVE_MAP


# ── Загрузка полигонов по карте ───────────────────────────────────────────────

def _zones_json_path(map_name: str) -> Path:
    return _MAPS_DIR / f"{map_name}_zones.json"


def _load_polygon_zones(map_name: str) -> list[PolygonZone]:
    if map_name in _POLY_CACHE:
        return _POLY_CACHE[map_name]
    path = _zones_json_path(map_name)
    zones: list[PolygonZone] = []
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            for z in data.get("zones", []):
                polygon = [(float(x), float(y)) for x, y in z["polygon_norm"]]
                zones.append(PolygonZone(
                    name=z["name"], name_ru=z.get("name_ru", z["name"]),
                    polygon=polygon, priority=int(z.get("priority", 3)),
                ))
        except Exception:
            zones = []
    _POLY_CACHE[map_name] = zones
    return zones


def reload_polygon_zones(map_name: Optional[str] = None) -> int:
    """Сбрасывает кеш полигонов (для одной карты или всех). Возвращает кол-во
    зон активной карты после перезагрузки."""
    if map_name is None:
        _POLY_CACHE.clear()
    else:
        _POLY_CACHE.pop(normalize_map_name(map_name), None)
    return len(_load_polygon_zones(_ACTIVE_MAP))


def has_polygon_zones(map_name: Optional[str] = None) -> bool:
    return bool(_load_polygon_zones(normalize_map_name(map_name) if map_name else _ACTIVE_MAP))


def get_zone_confidence(map_name: Optional[str] = None) -> float:
    """1.0 — есть полигоны (точно); 0.5 — только прямоугольники (грубо)."""
    return 1.0 if has_polygon_zones(map_name) else 0.5


# ── Основной поиск зоны ───────────────────────────────────────────────────────

def get_zone(x: float, y: float, map_name: Optional[str] = None) -> Optional[MapZone]:
    m = normalize_map_name(map_name) if map_name else _ACTIVE_MAP
    poly = _load_polygon_zones(m)
    if poly:
        matching = [z for z in poly if z.contains(x, y)]
        if matching:
            best = max(matching, key=lambda z: z.priority)
            return MapZone(best.name, best.name_ru, 0, 1, 0, 1, best.priority)
        return None
    rects = RECT_ZONES_BY_MAP.get(m, [])
    matching = [z for z in rects if z.contains(x, y)]
    if not matching:
        return None
    return max(matching, key=lambda z: z.priority)


def get_zone_name(x: float, y: float, map_name: Optional[str] = None) -> str:
    z = get_zone(x, y, map_name)
    return z.name if z else "unknown"


def get_zone_name_ru(x: float, y: float, map_name: Optional[str] = None) -> str:
    z = get_zone(x, y, map_name)
    return z.name_ru if z else "неизвестно"


def get_positions_summary(positions: list[tuple[float, float]], side: str = "",
                          map_name: Optional[str] = None) -> str:
    if not positions:
        return ""
    counts: dict[str, int] = {}
    for x, y in positions:
        z = get_zone_name_ru(x, y, map_name)
        counts[z] = counts.get(z, 0) + 1
    prefix = f"{side} " if side else ""
    return ", ".join(f"{c} {prefix}на {z}"
                     for z, c in sorted(counts.items(), key=lambda kv: -kv[1]))


def get_player_zone_ru(player_pos: Optional[tuple[float, float]],
                       map_name: Optional[str] = None) -> str:
    if not player_pos:
        return "неизвестно"
    return get_zone_name_ru(player_pos[0], player_pos[1], map_name)
