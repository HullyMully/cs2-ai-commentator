"""
Killfeed detector used by the realtime stand.

The module extracts a CS2 killfeed row into a compact event:
killer side, victim side, optional OCR text and confidence evidence.
It is independent from the UI and server layers.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _opposite(side: str) -> str:
    return "T" if side == "CT" else "CT"


def _kf_count_colors(hsv_region):
    """HSV color count used only as a coarse overlay filter."""
    red1 = cv2.inRange(hsv_region, np.array([0, 60, 60]), np.array([30, 255, 255]))
    red2 = cv2.inRange(hsv_region, np.array([155, 60, 60]), np.array([180, 255, 255]))
    red_count = int(np.count_nonzero(red1 | red2))
    blue = cv2.inRange(hsv_region, np.array([85, 40, 60]), np.array([140, 255, 255]))
    blue_count = int(np.count_nonzero(blue))
    return red_count, blue_count


def _kf_color_masks_bgr(bgr_region):
    """Return masks for CS2 T orange/yellow text and CT blue/cyan text."""
    b, g, r = cv2.split(bgr_region)
    b_i = b.astype(np.int16)
    g_i = g.astype(np.int16)
    r_i = r.astype(np.int16)

    rg_mid = (r_i + g_i) // 2
    orange_diff = rg_mid - b_i
    orange_mask = ((orange_diff > 30) & (r_i > 140) & (r_i > g_i + 10)).astype(np.uint8)

    rg_max = np.maximum(r_i, g_i)
    blue_diff = b_i - rg_max
    blue_mask = ((blue_diff > 10) & (b_i > 90)).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    orange_mask = cv2.morphologyEx(orange_mask, cv2.MORPH_OPEN, kernel)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel)
    return orange_mask, blue_mask


def _kf_find_dominant_x(mask):
    """Return weighted horizontal center of a binary mask."""
    count = int(mask.sum())
    if count < 30:
        return -1.0, count
    col_sums = mask.sum(axis=0).astype(np.float32)
    if col_sums.sum() == 0:
        return -1.0, count
    xs = np.arange(mask.shape[1], dtype=np.float32)
    return float((xs * col_sums).sum() / col_sums.sum()), count


def _kf_hsv_team_masks(bgr_region):
    """HSV fallback masks for dark or heavily compressed scenes."""
    hsv = cv2.cvtColor(bgr_region, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, np.array([0, 60, 60]), np.array([30, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([155, 60, 60]), np.array([180, 255, 255]))
    t_mask = ((red1 | red2) > 0).astype(np.uint8)
    ct_mask = (
        cv2.inRange(hsv, np.array([85, 40, 60]), np.array([140, 255, 255])) > 0
    ).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return (
        cv2.morphologyEx(t_mask, cv2.MORPH_OPEN, kernel),
        cv2.morphologyEx(ct_mask, cv2.MORPH_OPEN, kernel),
    )


def _kf_determine_sides_hybrid(bgr_region, logger=None, ts=0.0, line_idx=0):
    """
    Determine (killer_side, victim_side) by colored text position.

    CS2 killfeed format is visually left-to-right:
    killer name, weapon icon, victim name. If BGR masks see both team colors,
    use them; otherwise fall back to HSV masks.
    """
    orange_mask, blue_mask = _kf_color_masks_bgr(bgr_region)
    orange_x, orange_n = _kf_find_dominant_x(orange_mask)
    blue_x, blue_n = _kf_find_dominant_x(blue_mask)
    w = bgr_region.shape[1]

    if orange_n >= 30 and blue_n >= 30:
        if blue_x < orange_x:
            return "CT", "T", f"[BGR] orange_x={orange_x:.0f} blue_x={blue_x:.0f}"
        return "T", "CT", f"[BGR] orange_x={orange_x:.0f} blue_x={blue_x:.0f}"

    t_mask, ct_mask = _kf_hsv_team_masks(bgr_region)
    t_x, t_n = _kf_find_dominant_x(t_mask)
    ct_x, ct_n = _kf_find_dominant_x(ct_mask)
    info = f"[HSV-fallback] t_n={t_n} x={t_x:.0f} | ct_n={ct_n} x={ct_x:.0f}"

    if t_n >= 30 and ct_n >= 30:
        return ("T", "CT", info) if t_x < ct_x else ("CT", "T", info)
    if ct_n >= 30 and t_n < 30:
        return ("CT", "T", info) if ct_x < w * 0.45 else ("T", "CT", info)
    if t_n >= 30 and ct_n < 30:
        return ("T", "CT", info) if t_x < w * 0.45 else ("CT", "T", info)
    return None, None, info + " [too few colored pixels]"


def _kf_ocr_has_text(kf_line, hud_parser, min_alnum=1):
    """Return (ok, text, words) for a killfeed row using the configured OCR."""
    try:
        if hud_parser.ocr_engine is None:
            return True, "(no-ocr-engine)", []
        hud_parser._ensure_ocr()
        if hud_parser._ocr is None:
            return True, "(ocr-init-failed)", []

        gray = cv2.cvtColor(kf_line, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        scaled = cv2.resize(binary, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        scaled_inv = 255 - scaled
        line_w = scaled.shape[1] or 1

        def _extract(img):
            if hud_parser.ocr_engine != "easyocr":
                try:
                    return hud_parser._ocr.image_to_string(img, config="--psm 7").strip(), []
                except Exception:
                    return None, []
            try:
                results = hud_parser._ocr.readtext(img, detail=1)
            except Exception:
                return None, []
            words: list[dict] = []
            texts: list[str] = []
            for bbox, txt, _conf in results or []:
                if not txt:
                    continue
                xs = [p[0] for p in bbox]
                cx = (min(xs) + max(xs)) / 2
                words.append({"text": txt, "x_center_norm": cx / line_w})
                texts.append(txt)
            return " ".join(texts).strip(), words

        text1, words1 = _extract(scaled)
        if text1 and sum(1 for c in text1 if c.isalnum()) >= min_alnum:
            return True, text1, words1

        text2, words2 = _extract(scaled_inv)
        if text2 and sum(1 for c in text2 if c.isalnum()) >= min_alnum:
            return True, text2, words2

        return False, (text1 or text2 or ""), (words1 or words2 or [])
    except Exception as exc:
        return True, f"(ocr-err: {exc})", []


def _kf_text_similarity(a: str, b: str) -> float:
    """OCR-tolerant similarity for deduplicating the same killfeed row."""
    a, b = a.lower().strip(), b.lower().strip()
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) < 6 or len(b) < 6:
        return 1.0 if a == b else 0.0
    grams_a = {a[i:i + 3] for i in range(len(a) - 2)}
    grams_b = {b[i:i + 3] for i in range(len(b) - 2)}
    if not grams_a or not grams_b:
        return 0.0
    return len(grams_a & grams_b) / max(len(grams_a), len(grams_b))


def _kf_text_seen_recently(
    killfeed_events: list[dict],
    ts: float,
    text: str,
    window: float = 8.0,
    threshold: float = 0.15,
) -> bool:
    if not text or len(text) < 4:
        return False
    for ev in reversed(killfeed_events):
        if abs(ev.get("timestamp", 0) - ts) > window:
            break
        if _kf_text_similarity(text, ev.get("ocr_text", "")) >= threshold:
            return True
    return False


def _kf_sides_seen_recently(
    killfeed_events: list[dict],
    ts: float,
    killer_side: str,
    victim_side: str,
    window: float = 4.0,
) -> bool:
    for ev in reversed(killfeed_events):
        if abs(ev.get("timestamp", 0) - ts) > window:
            break
        if ev.get("killer_side") == killer_side and ev.get("victim_side") == victim_side:
            return True
    return False


def _apply_player_name_override(
    *,
    killer_side: str,
    victim_side: str,
    ocr_words: list[dict],
    orange_count: int,
    blue_count: int,
    logger,
    ts: float,
    line_idx: int,
    kf_verbose: bool,
) -> tuple[str, str, float, str]:
    """Use OCR player-name position as a weak fallback when BGR is not confident."""
    bgr_confident = orange_count >= 100 and blue_count >= 100
    player_name = (os.environ.get("PLAYER_NAME", "") or "").strip().lower()
    player_side = (os.environ.get("PLAYER_SIDE", "") or "").strip().upper()
    if bgr_confident or not player_name or player_side not in {"CT", "T"} or not ocr_words:
        return killer_side, victim_side, 0.0, ""

    from difflib import SequenceMatcher
    import re

    name_parts = [p for p in re.findall(r"[a-zA-Z0-9_]{5,}", player_name)]
    if not name_parts:
        name_parts = [p for p in re.findall(r"[a-zA-Z0-9_]{3,}", player_name)]

    best_ratio = 0.0
    best_xnorm = -1.0
    best_word = ""
    for word in ocr_words:
        tok = re.sub(r"[^a-zA-Z0-9_]", "", (word.get("text") or "").lower().strip())
        if len(tok) < 3:
            continue
        xnorm = float(word.get("x_center_norm", 0))
        for part in name_parts:
            ratio = SequenceMatcher(None, tok, part).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_xnorm = xnorm
                best_word = tok

    if best_ratio < 0.7 or best_xnorm < 0:
        return killer_side, victim_side, 0.0, ""

    role = "killer" if best_xnorm < 0.5 else "victim"
    new_killer = player_side if role == "killer" else _opposite(player_side)
    if new_killer != killer_side and kf_verbose:
        logger.info(
            "KF override [%.1fs L%d]: player name %r matched %r "
            "(ratio=%.2f, x=%.2f) -> killer %s->%s",
            ts, line_idx, player_name, best_word, best_ratio, best_xnorm,
            killer_side, new_killer,
        )
    return new_killer, _opposite(new_killer), round(best_ratio, 3), role


def _kf_detect_kill(
    kf_line,
    frame_id,
    ts,
    change_ratio,
    killfeed_events,
    logger,
    min_color_px,
    max_color_px=600,
    line_idx=0,
    kf_verbose=False,
    hud_parser=None,
):
    """
    Detect a killfeed row and append a normalized event to killfeed_events.

    Returns True only when a new killfeed event was accepted.
    """
    hsv_kf = cv2.cvtColor(kf_line, cv2.COLOR_BGR2HSV)
    red_total_hsv, blue_total_hsv = _kf_count_colors(hsv_kf)

    orange_mask, blue_mask = _kf_color_masks_bgr(kf_line)
    orange_count = int(orange_mask.sum())
    blue_count = int(blue_mask.sum())
    color_total = orange_count + blue_count

    if color_total < min_color_px:
        if kf_verbose:
            logger.info(
                "KF reject [%.1fs L%d]: color_px=%d < min=%d",
                ts, line_idx, color_total, min_color_px,
            )
        return False

    if (red_total_hsv + blue_total_hsv) > max_color_px * 3:
        logger.info(
            "KF reject [%.1fs L%d]: HSV color_px=%d > max=%d",
            ts, line_idx, red_total_hsv + blue_total_hsv, max_color_px * 3,
        )
        return False

    if not (orange_count >= 15 and blue_count >= 15) and color_total < min_color_px * 2:
        return False

    if os.getenv("SAVE_KF_DEBUG") == "1":
        debug_dir = PROJECT_ROOT / "data" / "kf_debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_dir / f"kf_{ts:.1f}s_o{orange_count}_b{blue_count}.png"), kf_line)

    killer_side, victim_side, info = _kf_determine_sides_hybrid(kf_line, logger, ts, line_idx)
    if killer_side is None:
        if kf_verbose:
            logger.info("KF reject [%.1fs L%d]: side detection failed (%s)", ts, line_idx, info)
        return False

    if _kf_sides_seen_recently(killfeed_events, ts, killer_side, victim_side, window=8.0):
        return False

    if color_total < min_color_px * 2:
        return False
    if (orange_count >= 30 and blue_count < 20) or (blue_count >= 30 and orange_count < 20):
        return False

    text_seen = ""
    nick_match_ratio = 0.0
    nick_match_role = ""
    ocr_disabled = bool(int(os.environ.get("KF_OCR_DISABLED", "0") or "0"))
    if hud_parser is not None and not ocr_disabled:
        has_text, text_seen, ocr_words = _kf_ocr_has_text(kf_line, hud_parser, min_alnum=5)
        if not has_text:
            return False
        killer_side, victim_side, nick_match_ratio, nick_match_role = _apply_player_name_override(
            killer_side=killer_side,
            victim_side=victim_side,
            ocr_words=ocr_words,
            orange_count=orange_count,
            blue_count=blue_count,
            logger=logger,
            ts=ts,
            line_idx=line_idx,
            kf_verbose=kf_verbose,
        )
        if _kf_text_seen_recently(killfeed_events, ts, text_seen, window=10.0):
            return False

    killfeed_events.append({
        "frame_id": frame_id,
        "timestamp": ts,
        "killer_side": killer_side,
        "victim_side": victim_side,
        "change_ratio": round(change_ratio, 3),
        "color_pixels": color_total,
        "source": "killfeed",
        "ocr_text": text_seen[:40],
        "nick_match_ratio": nick_match_ratio,
        "nick_match_role": nick_match_role,
    })
    logger.info(
        "KILLFEED [%.1fs]: %s killed %s (changed=%.1f%%, orange=%d blue=%d)",
        ts, killer_side, victim_side, change_ratio * 100, orange_count, blue_count,
    )
    return True
