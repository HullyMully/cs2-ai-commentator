"""
Regression-тесты хирургического фикса автономного demo-safe (итерация 7).

Покрывает Задачу 10: маршрутизация incident-событий, приоритеты, possible_trade
как «размен», POV-kill пороги, effective side, unsafe-зоны, раунды, killfeed_tempo.

Запуск:
    python3 -m unittest discover -s tools -p 'test_*.py' -v
Зависимости: только стандартная библиотека (без cv2/torch/fastapi).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from server.prompt_builder import EVENT_IMPORTANCE, sort_events_by_importance  # noqa: E402
from client.demo_safe import (  # noqa: E402
    DEMO_SAFE_TEMPLATES,
    RoundOutcomeMonitor,
    contains_banned_phrase,
    demo_safe_template,
)
from client.incident_aggregator import (  # noqa: E402
    IncidentAggregator,
    RoundEndBannerDetector,
    classify_death,
    make_round_outcome,
    pov_kill_level,
)
from tools.analyze_realtime_feedback import analyze_session  # noqa: E402

_LAB_SRC = (PROJECT_ROOT / "tools" / "realtime_lab.py").read_text(encoding="utf-8")


def _kill(vp, frames, econf, killer="CT", conf=0.55, hl=False, hls=0.0, vis=True,
          srcs=None, at=0.0):
    return {"event_type": "player_killed", "source_at": at, "timestamp": at, "details": {
        "viewpoint": vp, "killer_side": killer, "victim_side": "T" if killer == "CT" else "CT",
        "screen_enemy_frames": frames, "screen_enemy_conf": econf, "screen_enemy_visible": vis,
        "pov_highlight": hl, "pov_highlight_strength": hls,
        "side_sources": srcs or ["killfeed_color"], "side_confidence": conf}}


# 1. possible_trade + engagement сортируется как possible_trade
class TestIncidentPriority(unittest.TestCase):
    def test_possible_trade_beats_engagement(self):
        evs = [{"event_type": "engagement", "details": {}},
               {"event_type": "possible_trade", "details": {"confidence": "high"}}]
        self.assertEqual(sort_events_by_importance(evs)[0]["event_type"], "possible_trade")

    def test_pov_kill_beats_contact(self):
        evs = [{"event_type": "tactical_contact", "details": {}},
               {"event_type": "engagement", "details": {}},
               {"event_type": "pov_confirmed_kill", "details": {}}]
        self.assertEqual(sort_events_by_importance(evs)[0]["event_type"], "pov_confirmed_kill")

    def test_incident_importance_above_engagement(self):
        for t in ("round_outcome", "possible_trade", "pov_confirmed_kill",
                  "contact_then_death", "pov_confirmed_death", "tactical_contact"):
            self.assertGreater(EVENT_IMPORTANCE[t], EVENT_IMPORTANCE["engagement"], t)

    def test_strict_incident_order(self):
        order = ["round_outcome", "possible_trade", "pov_confirmed_kill",
                 "contact_then_death", "pov_confirmed_death"]
        vals = [EVENT_IMPORTANCE[t] for t in order]
        self.assertEqual(vals, sorted(vals, reverse=True))


# 2 + 4. possible_trade всегда «размен», даже рядом с engagement
class TestTradeAlwaysRazmen(unittest.TestCase):
    def test_trade_context_says_razmen(self):
        # engagement event_type, но context.possible_trade=True -> всё равно размен
        text = demo_safe_template({"event_type": "engagement", "details": {}}, "CT",
                                  context={"possible_trade": True, "incident_type": "possible_trade",
                                           "confidence": "high"})
        low = text.lower()
        # trade-вокабуляр (размен/ответ/забрали), но НЕ контакт.
        self.assertTrue(any(w in low for w in ("размен", "ответ", "забрал")), text)
        self.assertNotIn("контакт близко", low)
        self.assertNotIn("аккуратнее", low)

    def test_trade_event_says_razmen(self):
        # Все фразы trade_high — это размен (явно «размен» или «успел ответить»),
        # никогда не контакт/аккуратнее.
        for phrase in DEMO_SAFE_TEMPLATES["trade_high"]:
            low = phrase.lower()
            self.assertTrue(any(w in low for w in ("размен", "ответ", "забрали соперника")), phrase)
            self.assertNotIn("контакт близко", low)
            self.assertNotIn("аккуратнее", low)

    def test_trade_low_hedged(self):
        text = demo_safe_template({"event_type": "possible_trade", "details": {}}, "CT",
                                  context={"confidence": "low"})
        self.assertIn("размен", text.lower())


# 3. tactical_context форсится из incident (проверяем по исходнику лаба)
class TestTacticalContextForced(unittest.TestCase):
    def test_lab_forces_incident_context(self):
        self.assertIn("_find_primary_incident", _LAB_SRC)
        self.assertIn('tactical_context["incident_type"]', _LAB_SRC)
        self.assertIn('tactical_context["possible_trade"] = True', _LAB_SRC)


# 4. effective side helper (locked over config.auto)
class TestEffectiveSide(unittest.TestCase):
    def test_helper_exists_and_prefers_locked(self):
        self.assertIn("def _effective_player_side", _LAB_SRC)
        self.assertIn("self._locked_player_side", _LAB_SRC)

    def test_incident_uses_effective_side(self):
        # killer_side CT + locked CT -> наш фраг
        agg = IncidentAggregator()
        agg.locked_player_side = "CT"  # эмулируем effective side из locked при config=auto
        ev = _kill("pov_visible_kill", 7, 0.72, killer="CT", at=10.0)
        agg.observe_kill(ev)
        self.assertIsNotNone(agg.kill_incident(ev))


# 5 + 6. POV kill пороги
class TestPovKillThresholds(unittest.TestCase):
    def test_frames5_conf060_high(self):
        self.assertEqual(pov_kill_level(_kill("pov_visible_kill", 5, 0.60), "CT"), "high")

    def test_strength025_high(self):
        self.assertEqual(pov_kill_level(
            _kill("killfeed_only", 0, 0.0, hl=True, hls=0.25, vis=False), "CT"), "high")

    def test_strength015_medium(self):
        self.assertEqual(pov_kill_level(
            _kill("pov_visible_kill", 0, 0.0, hl=True, hls=0.15, vis=False), "CT"), "medium")

    def test_frames3_medium(self):
        self.assertEqual(pov_kill_level(_kill("pov_visible_kill", 3, 0.55), "CT"), "medium")

    def test_killfeed_only_no_screen_none(self):
        self.assertIsNone(pov_kill_level(_kill("killfeed_only", 0, 0.0, vis=False), "CT"))

    def test_enemy_kill_not_ours(self):
        self.assertIsNone(pov_kill_level(_kill("pov_visible_kill", 7, 0.72, killer="T"), "CT"))


# 7. medium pov kill говорит «похоже/кажется», не generic contact
class TestPovKillMediumWording(unittest.TestCase):
    def test_medium_says_hedged(self):
        text = demo_safe_template({"event_type": "pov_confirmed_kill", "details": {}}, "CT",
                                  context={"confidence": "medium"})
        low = text.lower()
        self.assertTrue(any(w in low for w in ("похоже", "кажется", "фраг за нами", "соперник падает")), text)
        self.assertNotIn("контакт близко", low)

    def test_high_says_zabrali(self):
        # high — эмоциональный фраг: забира/снял/минус/красава/выстрел/падает.
        text = demo_safe_template({"event_type": "pov_confirmed_kill", "details": {}}, "CT",
                                  context={"confidence": "high"})
        low = text.lower()
        self.assertTrue(any(w in low for w in ("забира", "снял", "минус у них", "соперник падает",
                                               "красава", "выстрел")), text)


# 8. killfeed_only without POV not voiced as our kill
class TestKillfeedOnlyNotKill(unittest.TestCase):
    def test_killfeed_only_no_incident(self):
        agg = IncidentAggregator()
        agg.locked_player_side = "CT"
        ev = _kill("killfeed_only", 0, 0.0, killer="CT", vis=False)
        agg.observe_kill(ev)
        self.assertIsNone(agg.kill_incident(ev))


# 9. radar_fixed=false zone not voiced (gate + behaviour)
class TestUnsafeZone(unittest.TestCase):
    def test_zone_gate_in_lab(self):
        self.assertIn("def _zone_voice_allowed", _LAB_SRC)
        self.assertIn("self._config.radar_fixed", _LAB_SRC)
        self.assertIn('tactical_context["zone"] = ""', _LAB_SRC)

    def test_template_without_zone_has_no_zone_words(self):
        # Когда зона очищена, шаблон не должен называть кэтволк/мид/лонг.
        text = demo_safe_template({"event_type": "contact_then_death", "details": {}}, "CT",
                                  context={"zone": "", "after_contact": True})
        low = text.lower()
        for z in ("кэтволк", "мид", "шорт", "лонг", "тоннел", "сити", "сайт", "ловер"):
            self.assertNotIn(z, low, text)


# 10. round outcome only with winner side
class TestRoundHonest(unittest.TestCase):
    def test_no_outcome_without_score(self):
        m = RoundOutcomeMonitor()
        self.assertIsNone(m.update(player_side="CT"))

    def test_no_outcome_unknown_winner(self):
        self.assertIsNone(make_round_outcome(None, "CT", "round_banner", 100.0))

    def test_banner_creates_outcome(self):
        out = make_round_outcome("CT", "CT", "round_banner", 100.0)
        self.assertEqual(out["result"], "win")

    def test_banner_classify(self):
        self.assertEqual(RoundEndBannerDetector.classify_text("Counter-Terrorists Win"), "CT")
        self.assertIsNone(RoundEndBannerDetector.classify_text("noise"))


# 11. killfeed_tempo never voiced
class TestKillfeedTempoOff(unittest.TestCase):
    def test_broadcast_disabled(self):
        self.assertIn("voiced killfeed_tempo и round_start_candidate ОТКЛЮЧЕНЫ", _LAB_SRC)

    def test_killfeed_tempo_not_commentable(self):
        # killfeed_tempo не должен быть в COMMENTABLE_EVENTS лаба.
        # (грубая проверка: нет добавления killfeed_tempo в commentable set)
        self.assertNotIn('"killfeed_tempo",\n    "pov_confirmed_kill"', _LAB_SRC)


# 12. banned generic phrases
class TestBannedGeneric(unittest.TestCase):
    def test_generic_phrases_banned(self):
        for bad in ["На карте проходят фраги", "Идёт серия фрагов", "темп растёт",
                    "ситуация меняется", "новый отрезок", "раунд раскачивается",
                    "по фрагам пошёл быстрый обмен"]:
            self.assertTrue(contains_banned_phrase(bad), bad)


# 13 + 14. analyzer warnings
class TestAnalyzerWarnings(unittest.TestCase):
    def _session(self):
        return {
            "locked_player_side": "CT",
            "round_outcomes": [],
            "round_state": {"reason": "score_and_alive_unavailable",
                            "score_available": False, "alive_available": False},
            "events": [
                {"event_type": "player_killed", "source_at": 77.0, "details": {
                    "viewpoint": "pov_visible_kill", "killer_side": "CT",
                    "screen_enemy_frames": 7, "screen_enemy_conf": 0.72}},
                {"event_type": "we_died", "source_at": 39.0, "details": {}},
                {"event_type": "player_killed", "source_at": 37.5, "details": {
                    "viewpoint": "pov_visible_kill", "killer_side": "CT",
                    "screen_enemy_frames": 3, "screen_enemy_conf": 0.6}},
            ],
            "comments": [
                {"id": 1, "kind": "event", "tts": True, "label": "wrong",
                 "text": "Темп растёт", "events": ["killfeed_tempo"],
                 "event_type": "killfeed_tempo", "comment_source": "broadcast_director"},
            ],
            "skipped_events": [],
        }

    def test_round_outcomes_empty_reported(self):
        stats = analyze_session(self._session())
        self.assertEqual(stats["round_outcomes_count"], 0)
        self.assertEqual(stats["round_state"]["reason"], "score_and_alive_unavailable")

    def test_killfeed_tempo_flagged(self):
        stats = analyze_session(self._session())
        self.assertEqual(stats["killfeed_tempo_comments"], 1)

    def test_missed_pov_and_trades_reported(self):
        stats = analyze_session(self._session())
        self.assertGreaterEqual(stats["missed_pov_kills"], 1)
        self.assertGreaterEqual(stats["missed_trades"], 1)

    def test_required_signals_in_report(self):
        from tools.analyze_realtime_feedback import format_report
        rep = format_report(analyze_session(self._session()), "x")
        self.assertIn("required_signals=score_delta|alive_wipe|round_end_banner", rep)


# Bonus: end-to-end possible_trade from death+kill memory
class TestTradeEndToEnd(unittest.TestCase):
    def test_classify_death_trade(self):
        rk = [_kill("pov_visible_kill", 7, 0.72, killer="CT", at=36.5)]
        inc = classify_death(39.0, rk, "CT")
        self.assertEqual(inc["incident_type"], "possible_trade")
        self.assertEqual(inc["confidence"], "high")


if __name__ == "__main__":
    unittest.main(verbosity=2)
