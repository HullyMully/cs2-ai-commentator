"""
Отчёт качества demo-safe прогона Realtime Lab.

Качество считается ТОЛЬКО по реально озвученным комментариям. Заглушённые
demo-safe события (skipped_events / kind="skipped_event") — это не реплики и в
оценку не входят.

Итерация 7 добавляет:
  • контроль killfeed_tempo (должно быть 0);
  • пропущенные важные моменты (POV-фраги/размены);
  • честное объяснение пустого round_outcomes (required_signals).

Запуск (без тяжёлых зависимостей):
    python3 tools/analyze_realtime_feedback.py            # последняя сессия
    python3 tools/analyze_realtime_feedback.py PATH.json  # конкретная
    python3 tools/analyze_realtime_feedback.py --json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SESSIONS_DIR = PROJECT_ROOT / "data" / "realtime_lab"

BAD_LABELS = {"wrong", "late", "early", "mute"}
INCIDENT_KILL = "pov_confirmed_kill"
INCIDENT_TRADE = "possible_trade"


def _latest_session(sessions_dir: Path) -> Path | None:
    files = sorted(sessions_dir.glob("session_*.json"))
    return files[-1] if files else None


def is_skipped_card(comment: dict) -> bool:
    """Карточка-заглушка (не реальная озвученная реплика)."""
    if str(comment.get("kind") or "") == "skipped_event":
        return True
    if comment.get("tts") is False and (
        comment.get("skip_reason") or comment.get("mute_reason") or comment.get("was_dropped")
    ):
        return True
    return False


def _primary_event(comment: dict) -> str:
    events = comment.get("events") or []
    if comment.get("event_type"):
        return str(comment.get("event_type"))
    return str(events[0]) if events else "(none)"


def _d(e: dict) -> dict:
    return e.get("details") if isinstance(e.get("details"), dict) else {}


def analyze_session(data: dict) -> dict:
    comments = data.get("comments") or []
    skipped = list(data.get("skipped_events") or [])
    round_outcomes = list(data.get("round_outcomes") or [])
    events = data.get("events") or []
    locked_side = data.get("locked_player_side")
    side_lock = bool(data.get("side_lock"))
    round_state = data.get("round_state") or {}
    cfg = data.get("config") or {}
    cfg_demo_safe = bool(cfg.get("demo_safe"))
    cfg_llm_mode = str(cfg.get("llm_mode") or "")
    radar_fixed = bool(cfg.get("radar_fixed"))
    free_llm_warning = bool(data.get("free_llm_warning") or (not cfg_demo_safe and cfg_llm_mode == "deepseek"))

    voiced: list[dict] = []
    for c in comments:
        if is_skipped_card(c):
            skipped.append(c)
        elif c.get("tts"):
            voiced.append(c)
        else:
            skipped.append(c)

    voiced_labeled = [c for c in voiced if c.get("label")]
    wrong_voiced = [c for c in voiced_labeled if c.get("label") in BAD_LABELS]
    good_voiced = [c for c in voiced_labeled if c.get("label") == "good"]
    wrong_rate = round(len(wrong_voiced) / len(voiced_labeled), 3) if voiced_labeled else None

    skipped_by_reason = Counter(
        str(c.get("skip_reason") or c.get("tts_skipped") or c.get("mute_reason") or "unknown")
        for c in skipped
    )

    voiced_by_event: Counter = Counter(_primary_event(c) for c in voiced)
    labels_by_event: dict[str, Counter] = {}
    for c in voiced:
        et = _primary_event(c)
        labels_by_event.setdefault(et, Counter())
        labels_by_event[et][str(c.get("label") or "—")] += 1

    wrong_list = [
        {"id": c.get("id"), "event": _primary_event(c), "text": c.get("text"),
         "note": c.get("note") or ""}
        for c in wrong_voiced
    ]

    voiced_times = sorted(float(c.get("at") or 0.0) for c in voiced if c.get("at") is not None)
    intervals = [round(b - a, 1) for a, b in zip(voiced_times, voiced_times[1:])]
    avg_interval = round(sum(intervals) / len(intervals), 1) if intervals else None
    all_times = [float(c.get("at") or 0.0) for c in (voiced + skipped) if c.get("at") is not None]
    all_times += [float(e.get("at") or 0.0) for e in events if e.get("at") is not None]
    duration_sec = max(all_times) if all_times else 0.0
    minutes = duration_sec / 60.0 if duration_sec > 0 else 0.0
    comments_per_minute = round(len(voiced) / minutes, 2) if minutes > 0 else None
    skipped_per_minute = round(len(skipped) / minutes, 2) if minutes > 0 else None

    # Источник реплик.
    comments_by_source = Counter(str(c.get("comment_source") or "unknown") for c in voiced)
    _text_counts = Counter(
        " ".join(str(c.get("text") or "").split()).strip().lower()
        for c in voiced if c.get("text")
    )
    repeated_texts = {t: n for t, n in _text_counts.items() if n > 1}

    # ── killfeed_tempo контроль ──
    killfeed_tempo_comments = sum(
        1 for c in comments
        if _primary_event(c) == "killfeed_tempo" or "killfeed_tempo" in (c.get("events") or [])
    )

    # ── Пропущенные важные моменты ──
    pov_kill_events = [
        e for e in events
        if e.get("event_type") == "player_killed"
        and _d(e).get("viewpoint") == "pov_visible_kill"
        and _d(e).get("killer_side") == locked_side
    ]
    strong_pov_kills = [
        e for e in pov_kill_events
        if int(_d(e).get("screen_enemy_frames") or 0) >= 3
        and float(_d(e).get("screen_enemy_conf") or 0) >= 0.50
    ]
    voiced_pov_kills = sum(
        1 for c in voiced
        if _primary_event(c) == INCIDENT_KILL or INCIDENT_KILL in (c.get("events") or [])
    )
    kill_ts = [float(_d(e).get("source_at") or e.get("source_at") or 0) for e in events
               if e.get("event_type") == "player_killed" and _d(e).get("killer_side") == locked_side]
    we_died_events = [e for e in events if e.get("event_type") == "we_died"]
    death_with_kill = [
        e for e in we_died_events
        if any(abs(float(e.get("source_at") or 0) - kt) <= 3.0 for kt in kill_ts if kt > 0)
    ]
    voiced_trades = sum(
        1 for c in voiced
        if _primary_event(c) == INCIDENT_TRADE or INCIDENT_TRADE in (c.get("events") or [])
    )

    # ── Итерация 8: round_end_unknown, banned phrases, зоны при radar off ──
    round_end_unknown_count = sum(
        1 for o in round_outcomes if str(o.get("event_type") or "") == "round_end_unknown"
    )
    try:
        from client.demo_safe import contains_banned_phrase, text_mentions_zone
    except Exception:  # noqa: BLE001
        contains_banned_phrase = lambda t: False  # noqa: E731
        text_mentions_zone = lambda t: False      # noqa: E731
    banned_phrase_comments = [
        {"id": c.get("id"), "text": c.get("text")}
        for c in voiced if contains_banned_phrase(c.get("text"))
    ]
    zone_while_radar_off = (
        [{"id": c.get("id"), "text": c.get("text")}
         for c in voiced if text_mentions_zone(c.get("text"))]
        if not radar_fixed else []
    )

    return {
        "duration_sec": round(duration_sec, 1),
        "voiced_comments": len(voiced),
        "voiced_labeled": len(voiced_labeled),
        "good_voiced": len(good_voiced),
        "wrong_voiced": len(wrong_voiced),
        "wrong_rate_voiced": wrong_rate,
        "skipped_events": len(skipped),
        "skipped_by_reason": dict(skipped_by_reason.most_common()),
        "voiced_by_event": dict(voiced_by_event.most_common()),
        "labels_by_event": {et: dict(c) for et, c in labels_by_event.items()},
        "wrong_comments": wrong_list,
        "avg_interval_sec": avg_interval,
        "comments_per_minute": comments_per_minute,
        "skipped_per_minute": skipped_per_minute,
        "comments_by_source": dict(comments_by_source.most_common()),
        "repeated_texts": repeated_texts,
        # killfeed_tempo контроль + пропущенные моменты + раунды.
        "killfeed_tempo_comments": killfeed_tempo_comments,
        "pov_visible_kills": len(pov_kill_events),
        "strong_pov_kills": len(strong_pov_kills),
        "voiced_pov_kills": voiced_pov_kills,
        "missed_pov_kills": max(0, len(strong_pov_kills) - voiced_pov_kills),
        "deaths_with_nearby_kill": len(death_with_kill),
        "voiced_trades": voiced_trades,
        "missed_trades": max(0, len(death_with_kill) - voiced_trades),
        "round_outcomes_count": len(round_outcomes),
        "round_end_unknown_count": round_end_unknown_count,
        "round_state": round_state,
        "side_lock": side_lock,
        "locked_player_side": locked_side,
        # Итерация 8: режим + предупреждения.
        "config_demo_safe": cfg_demo_safe,
        "config_llm_mode": cfg_llm_mode,
        "radar_fixed": radar_fixed,
        "free_llm_warning": free_llm_warning,
        "banned_phrase_comments": banned_phrase_comments,
        "zone_while_radar_off": zone_while_radar_off,
    }


def format_report(stats: dict, session_file: str) -> str:
    lines = [
        "═══ Качество demo-safe прогона (только озвученные реплики) ═══",
        f"Сессия: {session_file}",
        "",
    ]
    lines += [
        f"  Режим: demo_safe={stats.get('config_demo_safe')} llm_mode={stats.get('config_llm_mode')!r} "
        f"radar_fixed={stats.get('radar_fixed')}",
    ]
    if stats.get("free_llm_warning"):
        lines += [
            "  ⚠️ WARNING: сейчас включён свободный LLM-режим (deepseek, demo_safe=false).",
            "     Для защиты используйте Demo-safe / Defense autonomous.",
        ]
    if stats.get("banned_phrase_comments"):
        lines.append(f"  ⚠️ Реплик с запрещёнными фразами: {len(stats['banned_phrase_comments'])} "
                     f"(пример: {stats['banned_phrase_comments'][0].get('text')!r})")
    if stats.get("zone_while_radar_off"):
        lines.append(f"  ⚠️ Названы зоны при radar_fixed=false: {len(stats['zone_while_radar_off'])} "
                     f"(пример: {stats['zone_while_radar_off'][0].get('text')!r})")
    lines.append("")
    lines += [
        f"  Озвучено реплик:            {stats['voiced_comments']}",
        f"  Из них оценено:             {stats['voiced_labeled']}",
        f"    OK (good):                {stats['good_voiced']}",
        f"    Плохих (wrong/late/...):  {stats['wrong_voiced']}",
        "  WRONG-RATE (по озвученным): "
        + (f"{stats['wrong_rate_voiced']*100:.1f}%" if stats["wrong_rate_voiced"] is not None else "—"),
        "",
        f"  Заглушено (не оценивается): {stats['skipped_events']}",
        "  Заглушки по причинам:",
    ]
    if stats["skipped_by_reason"]:
        for reason, n in stats["skipped_by_reason"].items():
            lines.append(f"    {reason:<28} {n}")
    else:
        lines.append("    —")

    # killfeed_tempo + пропущенные моменты.
    lines.append("")
    kt = stats.get("killfeed_tempo_comments", 0)
    lines.append(f"  killfeed_tempo в comments: {kt} "
                 + ("✅" if kt == 0 else "❌ killfeed_tempo НЕ должен озвучиваться!"))
    lines.append("  Важные моменты:")
    lines.append(f"    POV-фраги (видимые): {stats.get('pov_visible_kills', 0)} "
                 f"(сильных {stats.get('strong_pov_kills', 0)})")
    lines.append(f"    Озвучено pov_confirmed_kill: {stats.get('voiced_pov_kills', 0)} "
                 f"| ПРОПУЩЕНО: {stats.get('missed_pov_kills', 0)}")
    lines.append(f"    Смерти с фрагом рядом: {stats.get('deaths_with_nearby_kill', 0)} "
                 f"| озвучено размен: {stats.get('voiced_trades', 0)} "
                 f"| ПРОПУЩЕНО: {stats.get('missed_trades', 0)}")
    if stats.get("round_end_unknown_count", 0):
        lines.append(f"    round_end_unknown (баннер был, текст не распознан): {stats['round_end_unknown_count']}")
    rs = stats.get("round_state") or {}
    if stats.get("round_outcomes_count", 0) == 0:
        lines.append(f"    ⚠ round_outcomes=0. reason={rs.get('reason', 'score_and_alive_unavailable')} "
                     f"(score_available={rs.get('score_available')}, alive_available={rs.get('alive_available')}).")
        lines.append("      required_signals=score_delta|alive_wipe|round_end_banner")
        lines.append("      Win/loss НЕ объявляются без надёжного сигнала — это честно.")

    # Источник реплик.
    lines.append("")
    lines.append("  Источник озвученных реплик:")
    if stats.get("comments_by_source"):
        total = sum(stats["comments_by_source"].values()) or 1
        for src, n in stats["comments_by_source"].items():
            lines.append(f"    {src:<22} {n:>2}  ({100*n/total:.0f}%)")
    else:
        lines.append("    —")
    if stats.get("repeated_texts"):
        lines.append("")
        lines.append("  ⚠ Повторяющиеся тексты:")
        for t, n in stats["repeated_texts"].items():
            lines.append(f"    ×{n}: {t}")

    # Темп.
    lines.append("")
    lines.append("  Темп:")
    lines.append(f"    Длительность: {stats['duration_sec']} c | реплик/мин: {stats['comments_per_minute']} "
                 f"| средний интервал: {stats['avg_interval_sec']} c")

    # Ошибочные.
    lines.append("")
    lines.append("  Ошибочные (wrong/late/early/mute) озвученные:")
    if stats["wrong_comments"]:
        for w in stats["wrong_comments"]:
            note = f"  | заметка: {w['note']}" if w["note"] else ""
            lines.append(f"    #{w['id']} [{w['event']}] {w['text']}{note}")
    else:
        lines.append("    — (нет)")

    # Озвучено по типам.
    lines.append("")
    lines.append("  Озвучено по типам событий (метки):")
    if stats["voiced_by_event"]:
        for et, n in stats["voiced_by_event"].items():
            labels = stats["labels_by_event"].get(et, {})
            lab = ", ".join(f"{k}:{v}" for k, v in labels.items())
            lines.append(f"    {et:<20} {n:>2}  ({lab})")
    else:
        lines.append("    —")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Отчёт качества demo-safe прогона Realtime Lab")
    parser.add_argument("session", nargs="?", help="Путь к session JSON (по умолчанию — последняя)")
    parser.add_argument("--json", action="store_true", help="Вывести как JSON")
    args = parser.parse_args()

    path = Path(args.session) if args.session else _latest_session(DEFAULT_SESSIONS_DIR)
    if not path or not path.is_file():
        print(f"Не найден session JSON ({path}).", file=sys.stderr)
        sys.exit(1)
    data = json.loads(path.read_text(encoding="utf-8"))
    stats = analyze_session(data)
    if args.json:
        print(json.dumps({"session_file": str(path), **stats}, ensure_ascii=False, indent=2))
    else:
        print(format_report(stats, str(path)))


if __name__ == "__main__":
    main()
