"""
[Совместимость] Привязка зон Dust2.

Логика обобщена и перенесена в client/map_zones.py (мультикартовая поддержка:
Dust2 / Mirage / Inferno + загрузка полигонов по карте). Этот модуль оставлен
как тонкий шим, чтобы не ломать существующие импорты:
    from client.dust2_map import get_zone_name, get_positions_summary, ...

Для новых карт используйте map_zones напрямую:
    from client.map_zones import set_active_map, get_zone_name_ru
    set_active_map("mirage")
"""
from __future__ import annotations

from client.map_zones import (  # noqa: F401
    MapZone,
    PolygonZone,
    DUST2_ZONES,
    get_zone,
    get_zone_name,
    get_zone_name_ru,
    get_positions_summary,
    get_player_zone_ru,
    get_zone_confidence,
    has_polygon_zones,
    reload_polygon_zones,
    set_active_map,
    get_active_map,
)

__all__ = [
    "MapZone", "PolygonZone", "DUST2_ZONES", "get_zone", "get_zone_name",
    "get_zone_name_ru", "get_positions_summary", "get_player_zone_ru",
    "get_zone_confidence", "has_polygon_zones", "reload_polygon_zones",
    "set_active_map", "get_active_map",
]
