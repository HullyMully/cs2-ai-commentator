"""
Regression-тесты итерации 8: round-end banner, эмоции, kill/trade/death,
side lock, sanitize LLM. Покрывает Задачу 10 (15 пунктов).

Запуск: python3 -m unittest discover -s tools -p 'test_*.py' -v
Зависимости: только стандартная библиотека.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from client.incident_aggregator import (  # noqa: E402
    RoundEndBannerDetector,
    classify_death,
    kill_is_screen_confirmed,
    make_round_outcome,
    pov_kill_level,
)
from client.demo_safe import (  # noqa: E402
    DEMO_SAFE_TEMPLATES,
    contains_banned_phrase,
    demo_safe_template,
    sanitize_comment_text,
)
from tools.analyze_realtime_feedback import analyze_session  # noqa: E402

_LAB_SRC = (PROJECT_ROOT / "tools" / "realtime_lab.py").read_text(encoding="utf-8")


def _kill(vp, frames, econf, killer="CT", conf=0.55, hl=False, hls=0.0, vis=True, srcs=None, at=0.0):
    return {"event_type": "player_killed", "source_at": at, "timestamp": at, "details": {
        "viewpoint": vp, "killer_side": killer, "screen_enemy_frames": frames,
        "screen_enemy_conf": econf, "screen_enemy_visible": vis, "pov_highlight": hl,
        "pov_highlight_strength": hls, "side_sources": srcs or ["killfeed_color"], "side_confidence": conf}}


# 1-4. round-end banner
class TestRoundBanner(unittest.TestCase):
    def test_vy_pobedili_win(self):
        v = RoundEndBannerDetector.classify_banner("ВЫ ПОБЕДИЛИ", "CT")
        self.assertEqual(v["result"], "win")
        self.assertEqual(v["winner_side"], "CT")

    def test_vy_proigrali_loss(self):
        v = RoundEndBannerDetector.classify_banner("ВЫ ПРОИГРАЛИ", "CT")
        self.assertEqual(v["result"], "loss")
        self.assertEqual(v["winner_side"], "T")

    def test_terrorists_win_ct_loss(self):
        v = RoundEndBannerDetector.classify_banner("ТЕРРОРИСТЫ ПОБЕДИЛИ", "CT")
        self.assertEqual(v["winner_side"], "T")
        self.assertEqual(v["result"], "loss")

    def test_you_won_english(self):
        v = RoundEndBannerDetector.classify_banner("YOU WON", "T")
        self.assertEqual(v["result"], "win")

    def test_unknown_banner_none(self):
        self.assertIsNone(RoundEndBannerDetector.classify_banner("случайный шум интерфейса", "CT"))

    def test_make_outcome_requires_winner(self):
        self.assertIsNone(make_round_outcome(None, "CT", "round_banner_ocr", 1.0))
        self.assertEqual(make_round_outcome("CT", "CT", "round_banner_ocr", 1.0)["result"], "win")


# 5-6. эмоциональные round templates
class TestRoundEmotion(unittest.TestCase):
    def test_win_emotional(self):
        joined = " ".join(DEMO_SAFE_TEMPLATES["round_won"]).lower()
        self.assertTrue(any(w in joined for w in ("ура", "победа", "раунд наш", "раунд за нами")))

    def test_loss_emotional(self):
        joined = " ".join(DEMO_SAFE_TEMPLATES["round_lost"]).lower()
        self.assertTrue(any(w in joined for w in ("эх", "увы", "обидно", "жаль")))

    def test_round_template_win_loss(self):
        win = demo_safe_template({"event_type": "round_outcome", "details": {"result": "win"}}, "CT")
        loss = demo_safe_template({"event_type": "round_outcome", "details": {"result": "loss"}}, "CT")
        self.assertFalse(contains_banned_phrase(win))
        self.assertFalse(contains_banned_phrase(loss))


# 7. analyzer warns on free deepseek
class TestFreeLlmWarning(unittest.TestCase):
    def test_warning_set(self):
        stats = analyze_session({
            "config": {"demo_safe": False, "llm_mode": "deepseek"},
            "comments": [], "skipped_events": [],
        })
        self.assertTrue(stats["free_llm_warning"])

    def test_no_warning_demo_safe(self):
        stats = analyze_session({
            "config": {"demo_safe": True, "llm_mode": "template"},
            "comments": [], "skipped_events": [],
        })
        self.assertFalse(stats["free_llm_warning"])


# 8. banned LLM phrases fallback (sanitizer returns None)
class TestSanitizer(unittest.TestCase):
    def test_banned_fallback(self):
        for bad in ["Дуэль — кто кого, бой идёт", "Фраг прошёл, темп нарастает", "Фраг в замесе"]:
            self.assertIsNone(sanitize_comment_text(bad))

    def test_zone_off_fallback(self):
        self.assertIsNone(sanitize_comment_text("Враг на кэтволке", zone_voice_allowed=False))

    def test_winloss_no_outcome_fallback(self):
        self.assertIsNone(sanitize_comment_text("Раунд за нами!", round_outcome_present=False))

    def test_winloss_with_outcome_ok(self):
        self.assertIsNotNone(sanitize_comment_text("Раунд за нами!", round_outcome_present=True))

    def test_clean_passes(self):
        self.assertEqual(sanitize_comment_text("Есть! Наш забирает соперника!"),
                         "Есть! Наш забирает соперника!")


# 9. effective side (locked CT stays CT even if raw T)
class TestEffectiveSide(unittest.TestCase):
    def test_helper_prefers_locked(self):
        self.assertIn("def _effective_player_side", _LAB_SRC)

    def test_side_lock_on_explicit_side(self):
        # side lock включается при явно выбранной стороне (не только demo_safe).
        self.assertIn("explicit_side = config.player_side in {\"CT\", \"T\"}", _LAB_SRC)
        self.assertIn("self._side_lock = bool(self._demo_safe or explicit_side)", _LAB_SRC)


# 10-13. kill / trade / death distinction
class TestKillTradeDeath(unittest.TestCase):
    def test_death_no_kill_is_death(self):
        inc = classify_death(20.0, [], "CT")
        self.assertNotEqual(inc["incident_type"], "possible_trade")
        self.assertEqual(inc["incident_type"], "pov_confirmed_death")

    def test_kill_plus_death_is_trade(self):
        rk = [_kill("pov_visible_kill", 5, 0.7, killer="CT", at=18.5)]
        inc = classify_death(20.0, rk, "CT")
        self.assertEqual(inc["incident_type"], "possible_trade")

    def test_killfeed_only_death_not_trade(self):
        rk = [_kill("killfeed_only", 0, 0.0, killer="CT", vis=False, at=18.5)]
        inc = classify_death(20.0, rk, "CT")
        self.assertNotEqual(inc["incident_type"], "possible_trade")

    def test_far_kill_not_trade(self):
        rk = [_kill("pov_visible_kill", 5, 0.7, killer="CT", at=10.0)]
        inc = classify_death(20.0, rk, "CT")
        self.assertNotEqual(inc["incident_type"], "possible_trade")

    def test_kill_is_screen_confirmed(self):
        self.assertTrue(kill_is_screen_confirmed(_kill("pov_visible_kill", 5, 0.7), "CT"))
        self.assertFalse(kill_is_screen_confirmed(_kill("killfeed_only", 0, 0.0, vis=False), "CT"))


# 14. medium POV kill frames=1 conf=0.45
class TestMediumPovKill(unittest.TestCase):
    def test_frames1_conf045_medium(self):
        self.assertEqual(pov_kill_level(_kill("pov_visible_kill", 1, 0.45), "CT"), "medium")

    def test_medium_template_cautious(self):
        text = demo_safe_template({"event_type": "pov_confirmed_kill", "details": {}}, "CT",
                                  context={"confidence": "medium"})
        low = text.lower()
        self.assertTrue(any(w in low for w in ("похоже", "кажется", "соперник падает")), text)

    def test_frames1_conf040_none(self):
        self.assertIsNone(pov_kill_level(_kill("pov_visible_kill", 1, 0.40), "CT"))


# 15. no zone voice when radar_fixed=false (gate in lab + sanitizer)
class TestNoZoneRadarOff(unittest.TestCase):
    def test_lab_zone_gate(self):
        self.assertIn("def _zone_voice_allowed", _LAB_SRC)
        self.assertIn("self._config.radar_fixed", _LAB_SRC)

    def test_sanitizer_blocks_zone(self):
        self.assertIsNone(sanitize_comment_text("Контакт на лонге", zone_voice_allowed=False))

    def test_template_no_zone_when_empty(self):
        text = demo_safe_template({"event_type": "contact_then_death", "details": {}}, "CT",
                                  context={"zone": "", "after_contact": True})
        for z in ("кэтволк", "мид", "лонг", "шорт", "тоннел"):
            self.assertNotIn(z, text.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
