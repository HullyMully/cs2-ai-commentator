"""
Построение промптов для LLM-комментатора CS2.

Модуль берёт realtime-события, состояние HUD/сцены и формирует компактный
промпт для LLM. В demo-safe режиме эти же типы событий используются шаблонным
генератором без обращения к сети.

Ключевые принципы:
1. Эмоциональные индикаторы задают тон комментария.
2. Контекстные переменные повышают ситуационную точность.
3. Балльная система приоритетов сначала выбирает важные события.
4. Явные запреты снижают риск неподтверждённых утверждений.
"""

from __future__ import annotations

import random

# ── Эмоциональные индикаторы ────────────────────────────────────────────────
# v2: используем КОДЫ тона (HYPE_HIGH / SAD / TENSE / CALM / ALERT и т.д.),
# а не русские поэтичные фразы. Раньше «шок и восторг, кто-то упал» дословно
# просачивалось в комментарий («Красава! Забрал, шок и восторг!»). Коды нельзя
# процитировать — LLM либо переведёт смысл, либо проигнорирует.
# Каждый код — abbreviation + короткая (английская) подсказка стиля.
# Чёткое правило в _COMMON_RULES: «TONE — внутренняя метка, не цитируй её».

EMOTION_MAP = {
    # Боевые события
    "engagement":           "TONE=COMBAT_HOT (азарт, бой только начался)",
    "ongoing_fight":        "TONE=COMBAT_HOT (бой идёт, кто кого)",
    "duel_1v1":             "TONE=DUEL (всё решается секундами)",
    "multi_kill":           "TONE=HYPE_MAX (мультифраг, хайлайт)",
    "trade_kill":           "TONE=TRADE (обмен фрагами, классика)",
    "round_winning_kill":   "TONE=TRIUMPH (раунд закрыт)",
    "player_killed_us":     "TONE=JOY (наш фраг, радость)",
    "player_killed_them":   "TONE=SAD (нашего сняли, расстройство)",
    "player_killed":        "TONE=KILL (фраг — выбери JOY если наш, SAD если враг)",

    # Тактические
    "smoke_deployed":       "TONE=TACTICAL (тактический разбор)",
    "molly_deployed":       "TONE=PRESSURE (давление, зона горит)",
    "t_push":               "TONE=HYPE_HIGH (раш, ломят)",

    # Стратегические (HUD)
    "bomb_planted":         "TONE=BOMB_TICK (бомба тикает)",
    "clutch_situation":     "TONE=DRAMA (один против всех)",
    "low_hp":               "TONE=DANGER (на волоске)",
    "eco_round":            "TONE=ANALYTICAL (эко, пистолетки)",

    # Утилиты
    "flash_blind":          "TONE=SHOCK (ослепили)",

    # Пауза / filler
    "scene_calm":           "TONE=CALM (спокойный разбор позиций)",

    # Замечания
    "saw_enemy":                "TONE=ALERT (враг в прицеле)",

    # Спецсостояния (новые)
    "we_died":                  "TONE=SAD (мы погибли — POV переключился на спектатор)",
    "spectator_mode":           "TONE=ANALYTICAL (наблюдаем за тиммейтами)",
}

# Запрещённые слова в выходном тексте — пост-санитайзер их вырезает.
# Это слова, которые модель часто берёт ИЗ TONE-метки или EMOTION_MAP
# и вставляет дословно. Кастер-человек так не говорит.
LEAKED_TONE_WORDS = {
    # из старых описаний эмоций
    "адреналин", "адреналина", "адреналином",
    "арена", "арене", "арены", "ареной",
    "восторг", "восторгом", "восторга",
    "напряжение", "напряжения", "напряжением", "напряжении",
    "драматично", "драматически", "драматизм",
    "захватывающ", "эпичн", "невероятн",
    "финал", "финале",  # на «финале Major» — это про систпромпт
    "шок,", "шок!", "шок ", "шока", "шоком",
    # бессмысленные клише
    "момент истины",
    "что-то упал",
}

# ── Балльная система приоритетов событий ─────────────────────────────────────
# Чем выше балл — тем раньше комментируем это событие.
# Это определяет порядок: если одновременно бомба и дым — бомба важнее.

EVENT_IMPORTANCE = {
    "bomb_planted":         100,  # Бомба заложена — всё меняется
    "bomb_defused":          98,  # Дефьюз — CT забирают раунд (замечание №5)
    "bomb_exploded":         97,  # Взрыв — раунд за T (замечание №5)
    # ── Итерация 7: incident-типы (IncidentAggregator) ВЫШЕ engagement ──
    # Иначе sort_events_by_importance выбирал engagement как primary, и
    # possible_trade озвучивался как «Контакт близко». Порядок строгий.
    "round_outcome":         96,  # Подтверждённый итог раунда
    "clutch_situation":      95,  # Клатч 1vN — кульминация раунда
    "round_winning_kill":    94,  # Решающий кил завершающий раунд
    "possible_trade":        93,  # РАЗМЕН (наш фраг рядом со смертью) — главнее всего
    "trade_kill":            92,  # Размен
    "pov_confirmed_kill":    91,  # Подтверждённый POV-фраг основного игрока
    "multi_kill":            90,  # Мультикилл — хайлайт
    "contact_then_death":   90.5, # Смерть после контакта
    "pov_confirmed_death":  89.5, # Подтверждённая POV-смерть
    "we_died":               89,  # POV: наш игрок умер (чёрный экран)
    "player_killed":         88,  # Фраг — ОДНО ИЗ ГЛАВНЫХ событий, выше боя
    "tactical_contact":      86,  # Контакт/опасность (НЕ фраг) — выше engagement
    "engagement":            85,  # Перестрелка — основа экшена
    "duel_1v1":              85,  # Дуэль — драма
    "ongoing_fight":         80,  # Бой продолжается
    "t_push":                70,  # Раш
    "flash_blind":           70,  # Ослепление флешкой — было 60, всегда виден
    "saw_enemy":             65,  # Видит врага в прицеле — напряжение нарастает
    "molly_deployed":        50,  # Молотов
    "smoke_deployed":        45,  # Смоук
    "low_hp":                35,  # Мало HP
    "eco_round":             30,  # Эко
    "scene_calm":            10,  # Фоновый комментарий (последний выбор)
    "player_disappeared":     0,  # НЕ комментируем (уход за стену ≠ событие)
}

# События, которые НЕ стоит комментировать сами по себе (только как контекст).
# Если группа содержит ТОЛЬКО эти события — пропускаем или делаем filler.
SKIP_SOLO_EVENTS = {"player_disappeared"}

# ── Фразы по ТИПАМ событий ──────────────────────────────────────────────────
# Фразы разделены по смыслу, чтобы не смешивать радость от нашего фрага
# и реакцию на потерю своего игрока.

# НАШ убил врага — РАДУЕМСЯ
OUR_FRAG_PHRASES = [
    "Снял!",
    "Забрал!",
    "Какой фраг!",
    "Красава!",
    "Вот это выстрел!",
    "Чисто работает!",
    "ДА! Минус один!",
]

# ВРАГ убил нашего — РАССТРАИВАЕМСЯ
WE_DIED_PHRASES = [
    "Нееет, потеряли!",
    "Чёрт, сняли нашего!",
    "Это больно!",
    "Минус один у нас.",
    "Эх, не повезло...",
    "Жёстко.",
]

# Перестрелка идёт — НАПРЯЖЕНИЕ
ENGAGE_PHRASES = [
    "Кто кого?!",
    "Перестрелка!",
    "Стволы заговорили!",
    "Завязался бой!",
    "Есть контакт!",
]

# Нейтральные фразы для фрага с неизвестной стороной. Без слова «киллфид» —
# кастер говорит об игре, а не о датчиках (правило 13).
UNCERTAIN_KILL_PHRASES = [
    "Фраг проходит!",
    "Прошёл минус!",
    "Кто-то уже лёг!",
    "Есть фраг вне камеры!",
]

# Клатч — ДРАМА
CLUTCH_PHRASES = [
    "Один против всех!",
    "Невероятная драма!",
    "Всё на одного!",
    "Какое давление!",
]

# Бомба — НАПРЯЖЕНИЕ ПИКОВОЕ
BOMB_PHRASES = [
    "Бомба заложена! Тикает!",
    "Пошёл отсчёт!",
    "Время уходит!",
]

# Бомба обезврежена — CT забирают раунд (добавлено по замечанию №5).
DEFUSE_PHRASES = [
    "Дефьюз! CT снимают бомбу — раунд их!",
    "Обезврежено! Контры успели в последний момент!",
    "Бомба обезврежена — чисто отработали ретейк!",
]

# Бомба взорвалась — раунд за террористами.
EXPLODE_PHRASES = [
    "Бомба сработала! Раунд за террористами!",
    "Взрыв! Т дожали сайт!",
]

# Фразы для тактических пауз (спокойные, аналитические)
CALM_PHRASES = [
    "Тишина перед бурей.",
    "Команды ждут момента.",
    "Читают оппонентов.",
    "Пока без контакта.",
    "Тактическая пауза.",
    "Ждут ошибки соперника.",
    "Собирают информацию.",
    "Позиции заняты.",
]

# Глобальный реестр недавно использованных hype-фраз — чтобы случайный
# выбор не повторял «Красава!» три раза подряд (это самый раздражающий
# дефект из baseline-логов).
_RECENT_HYPE: list[str] = []
_RECENT_HYPE_MAX = 4


def _pick_phrase(bucket: list[str]) -> str:
    """random.choice + анти-повтор: исключает фразы из _RECENT_HYPE.
    Если все варианты использованы — берёт случайную и сбрасывает реестр."""
    available = [p for p in bucket if p not in _RECENT_HYPE]
    if not available:
        _RECENT_HYPE.clear()
        available = list(bucket)
    pick = random.choice(available)
    _RECENT_HYPE.append(pick)
    if len(_RECENT_HYPE) > _RECENT_HYPE_MAX:
        _RECENT_HYPE.pop(0)
    return pick


# Порог уверенности мультисигнальной атрибуции (client/kill_attribution.py).
# Значение продублировано: сервер не должен импортировать client-пакет.
SIDE_CONFIDENCE_RELIABLE = 0.80


def _kill_sides_reliable(event: dict) -> bool:
    """Можно ли уверенно говорить 'наш фраг' или 'нас сняли'."""
    details = event.get("details") if isinstance(event.get("details"), dict) else {}
    killer = details.get("killer_side")
    victim = details.get("victim_side")
    if not killer or not victim:
        return False
    # Новый путь: realtime_lab кладёт side_confidence из мультисигнальной
    # атрибуции (цвет killfeed + дельта живых + красная рамка POV + контекст).
    # Согласие >=2 независимых сигналов даёт >=0.8 → направленная реплика.
    conf = details.get("side_confidence")
    if conf is not None:
        try:
            return float(conf) >= SIDE_CONFIDENCE_RELIABLE
        except (TypeError, ValueError):
            pass
    # Старый путь: цветовая эвристика killfeed в одиночку часто путает CT/T —
    # не превращаем её в относительный факт "наш/враг".
    if details.get("source") == "killfeed" and details.get("side_method") == "visual_color":
        return False
    return True


def choose_hype_phrase(events: list[dict], scene: dict | None = None) -> str:
    """
    Выбирает HYPE-фразу строго по смыслу основного события + без повторов.

    _pick_phrase ведёт реестр последних вариантов, чтобы короткие реакции
    не повторялись подряд.
    """
    player_side = scene.get("player_side") if scene else None

    # Ищем самое приоритетное событие
    sorted_evs = sort_events_by_importance(events)
    if not sorted_evs:
        return ""

    main = sorted_evs[0]
    etype = main.get("event_type", "")
    details = main.get("details", {})

    if etype == "bomb_planted":
        return _pick_phrase(BOMB_PHRASES)
    if etype == "bomb_defused":
        return _pick_phrase(DEFUSE_PHRASES)
    if etype == "bomb_exploded":
        return _pick_phrase(EXPLODE_PHRASES)
    if etype == "clutch_situation":
        return _pick_phrase(CLUTCH_PHRASES)
    if etype == "we_died":
        return _pick_phrase(WE_DIED_PHRASES)
    if etype == "player_killed":
        # Определяем, наш фраг или нашего убили
        killer = details.get("killer_side")
        if not _kill_sides_reliable(main):
            return _pick_phrase(UNCERTAIN_KILL_PHRASES)
        if player_side and killer:
            if killer == player_side:
                return _pick_phrase(OUR_FRAG_PHRASES)
            else:
                return _pick_phrase(WE_DIED_PHRASES)
        # Если стороны не знаем — нейтральная реакция
        return _pick_phrase(ENGAGE_PHRASES)
    if etype in ("engagement", "ongoing_fight", "duel_1v1"):
        return _pick_phrase(ENGAGE_PHRASES)
    return ""


def get_round_phase(scene: dict) -> str:
    """
    Определяет фазу раунда по времени и событиям.

    Фазы:
    - "buy_time" — первые ~15 сек, закупка, никаких боёв
    - "early" — 15-45 сек, тактическая фаза, разведка
    - "mid" — 45-90 сек, основные бои и тейки
    - "late" — после 90 сек или <30 сек на таймере, клатчи
    - "post_plant" — бомба заложена

    Возвращает строку с контекстом для LLM.
    """
    # Если бомба заложена — это всегда post_plant
    if scene.get("bomb_planted"):
        return "post_plant"

    # Пробуем получить round_time_seconds из scene
    rt = scene.get("round_time_seconds")
    if rt is None:
        # Пробуем парсить строку round_time
        rt_str = scene.get("round_time", "")
        if ":" in str(rt_str):
            try:
                parts = str(rt_str).split(":")
                rt = int(parts[0]) * 60 + int(parts[1])
            except (ValueError, IndexError):
                pass

    if rt is None:
        return "unknown"

    # CS2: раунд длится 1:55 (115 сек). Таймер идёт вниз.
    if rt > 100:
        return "buy_time"
    elif rt > 70:
        return "early"
    elif rt > 30:
        return "mid"
    else:
        return "late"


def get_phase_instruction(phase: str, has_combat_events: bool) -> str:
    """Инструкция для LLM в зависимости от фазы раунда."""
    if phase == "buy_time":
        return (
            "ФАЗА: Закупка. Раунд ТОЛЬКО начался. "
            "НЕ говори что матч захватывающий или что-то происходит — ещё НИЧЕГО не произошло. "
            "Можно коротко про экономику или тактику."
        )
    elif phase == "early":
        if not has_combat_events:
            return (
                "ФАЗА: Ранняя. Команды занимают позиции, контакта ещё нет. "
                "Коротко про расстановку или ожидания."
            )
        return "ФАЗА: Ранняя, но контакт уже есть! Реагируй на бой!"
    elif phase == "late":
        return (
            "ФАЗА: Концовка раунда, время на исходе! "
            "Максимальное напряжение, каждая секунда на счету!"
        )
    elif phase == "post_plant":
        return "ФАЗА: Бомба заложена! Тикает! Всё решается СЕЙЧАС!"
    return ""


# ── Системный промпт ────────────────────────────────────────────────────────

# Ротация системных промптов: LLM получает разные стили → разнообразие
_COMMON_RULES = (
    "ПРАВИЛА (СТРОГО):\n"
    "1. УБИЙСТВА: комментируй ТОЛЬКО фраги из СОБЫТИЙ с пометкой 'Килфид подтверждает'.\n"
    "   Если 'Наш убивает' — РАДУЙСЯ. Если 'Враг убивает нашего' — РАССТРОЙСЯ.\n"
    "   Если написано, что сторона killfeed не подтверждена — НЕ говори 'наш фраг' и НЕ говори 'нас сняли'.\n"
    "   НЕ выдумывай фраги, которых нет в СОБЫТИЯХ.\n"
    "2. КАРТА: Dust2 (известна). Можно использовать зоны: А сайт, Б сайт,\n"
    "   шорт, лонг, кэтволк, мид, кт-мид, топ-мид, ловер, танел, машина,\n"
    "   яма, бокс, дабл-дорс, пальма, суицид, сити, Т-спаун — НО только\n"
    "   если они есть в блоке ПОЗИЦИИ или ДАННЫЕ HUD.\n"
    "   НЕЛЬЗЯ ВЫДУМЫВАТЬ: ники игроков, модели оружия (AWP, AK, M4),\n"
    "   типы выстрелов (хедшот, уан-тап), СЧЁТ матча, ВРЕМЯ раунда, HP.\n"
    "3. ЗОНЫ ИГРОКОВ ≠ МЕСТО УБИЙСТВА. ПОЗИЦИИ показывает где сейчас\n"
    "   ЖИВЫЕ игроки на миникарте. Если фраг — не пиши 'снял на А',\n"
    "   только если в ДАННЫХ HUD явно указано иначе. Просто 'забрал!'\n"
    "4. НЕЛЬЗЯ повторять последнее слово/фразу из ПРЕДЫДУЩЕГО КОММЕНТАРИЯ.\n"
    "5. ДЛИНА: 1 живое предложение, 14–24 слова. ЭМОЦИЯ + факт.\n"
    "   Не руби мысль слишком рано: зритель должен почувствовать, что ты болеешь.\n"
    "6. ПРИОРИТЕТ событий: ФРАГ > клатч/бомба > перестрелка > смоук/молли > тактика.\n"
    "   Если есть ФРАГ — пиши ТОЛЬКО про фраг. Не упоминай smoke/molly параллельно.\n"
    "7. Учитывай ФАЗУ раунда и ДАННЫЕ HUD (счёт, alive, бомба) — если они есть.\n"
    "8. СЛЕНГ киберспорта: фраг, клатч, раш, смоук, молли, пик, холд, трейд, размен,\n"
    "   эко, форс, экзекьют. Используй уверенно, но не каждое слово.\n"
    "9. Стиль: ты живой кастер матча по CS2 и БОЛЕЕШЬ ЗА НАШИХ.\n"
    "   Наш успех — радость и энергия; потеря нашего — боль, досада, но без паники.\n"
    "   НЕ ПРИВЕТСТВУЙ зрителей. НЕ ОБОБЩАЙ ('какой матч!'). Реагируй на КОНКРЕТНОЕ событие.\n"
    "10. ЗАПРЕТ слов: 'испарился', 'растворился', 'исчез', 'упал', 'падает',\n"
    "    'захватывающий', 'эпичный', 'невероятный', 'адреналин', 'арена',\n"
    "    'момент истины', 'финал Major', 'шок и восторг', 'драматизм'.\n"
    "    Эти слова — клише, кастер-человек так не говорит.\n"
    "11. ⚠ ТОН (TONE=...) — это ВНУТРЕННЯЯ метка стиля для тебя.\n"
    "    КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО:\n"
    "    - цитировать слова после '=' (HYPE_MAX, JOY, SAD, DRAMA…) — это коды, не текст;\n"
    "    - копировать пояснение в скобках («драма нарастает», «выстрел вот-вот»);\n"
    "    - использовать сами английские слова (combat, joy, drama, alert).\n"
    "    Просто ОТРАЖАЙ настроение через подходящую эмоциональную лексику.\n"
    "12. POV-СМЕРТЬ (TONE=SAD + событие 'we_died'): ты как комментатор\n"
    "    реагируешь на смерть НАШЕГО игрока. Коротко, с сожалением:\n"
    "    «Эх, сняли его...», «Минус один у нас.» Без обобщений и без хайпа.\n"
    "13. ⚠ НИКОГДА не говори о работе системы распознавания. ЗАПРЕЩЕНЫ слова\n"
    "    и фразы: 'киллфид', 'килфид', 'ждём подтверждения', 'ждём ясности',\n"
    "    'неясно кто кого', 'непонятно кто', 'не разобрать', 'сторона не\n"
    "    подтверждена', 'держим кулаки в ожидании'. Ты видишь ИГРУ, а не\n"
    "    датчики. Если чей фраг — неизвестно: одна нейтральная фраза о темпе\n"
    "    боя («Фраг проходит — бой кипит!») БЕЗ указания стороны.\n"
)

# ── FEW-SHOT примеры ────────────────────────────────────────────────────────
# Это самый мощный приём против белиберды. LLM учится по шаблону:
# вход (события) → правильный ответ. Если поведение модели уходит в галлюцинации,
# она "вспоминает" примеры и подстраивается под них.
_FEW_SHOT_EXAMPLES = (
    "ПРИМЕРЫ (точно следуй формату — короткое, эмоциональное, БЕЗ зон/имён):\n\n"
    "Пример 1 — наш фраг:\n"
    "СОБЫТИЯ: ФРАГ! Наш КТ убивает вражеского T! Килфид подтверждает.\n"
    "ОТВЕТ: Снял! Красава, минус один враг.\n\n"
    "Пример 2 — мы потеряли:\n"
    "СОБЫТИЯ: ПОТЕРЯ! Вражеский T убивает нашего КТ. Килфид подтверждает.\n"
    "ОТВЕТ: Нееет, сняли нашего, это больно!\n\n"
    "Пример 3 — двойной кил:\n"
    "СОБЫТИЯ: ФРАГ x2! Наш КТ убил T. Размен — Враг T убил нашего КТ.\n"
    "ОТВЕТ: Размен один в один! Жёстко идёт.\n\n"
    "Пример 4 — смоук:\n"
    "СОБЫТИЯ: Смоук раскрылся.\n"
    "ОТВЕТ: Смоук пошёл — готовят выход.\n\n"
    "Пример 5 — перестрелка:\n"
    "СОБЫТИЯ: ПЕРЕСТРЕЛКА! T и КТ столкнулись на 200px.\n"
    "ОТВЕТ: Стволы заговорили! Кто кого?!\n\n"
    "Пример 6 — тактическая пауза (БЕЗ событий):\n"
    "СОБЫТИЯ: пусто.\n"
    "ОТВЕТ: Команды держат позиции, ждут пика.\n\n"
    "Пример 7 — бомба (HUD):\n"
    "ДАННЫЕ HUD: БОМБА ЗАЛОЖЕНА! Счёт: T 8 — 7 CT.\n"
    "ОТВЕТ: Бомба на месте! Тикает, кто успеет?\n\n"
    "Пример 8 — клатч (HUD):\n"
    "ДАННЫЕ HUD: Живы: 1T vs 3CT. КЛАТЧ 1v3 для T!\n"
    "ОТВЕТ: Один против троих! Драма года, давай!\n\n"
    "Пример 9 — НЕЛЬЗЯ называть зону:\n"
    "ПОЗИЦИИ: Союзники: 1 в правой части миникарты.\n"
    "СОБЫТИЯ: ПОТЕРЯ! Враг T убил нашего КТ. Килфид подтверждает.\n"
    "ОТВЕТ ПРАВИЛЬНО: Сняли нашего, минус один!\n"
    "ОТВЕТ НЕПРАВИЛЬНО: Сняли на A сайте! ← НЕЛЬЗЯ, нет данных где именно убили.\n\n"
    "Пример 10 — сближение:\n"
    "СОБЫТИЯ: СБЛИЖЕНИЕ! T и CT в 280px, через ~3с будут в 90px.\n"
    "ОТВЕТ: Идут лоб в лоб, сейчас столкнутся!\n\n"
    "Пример 11 — execute:\n"
    "СОБЫТИЯ: EXECUTE! Смоук + рывок T.\n"
    "ОТВЕТ: Дым ставят и идут, экзек в полном составе!\n\n"
    "Пример 12 — засёк врага:\n"
    "СОБЫТИЯ: ЗАСЁК ВРАГА! Наш игрок видит T в прицеле.\n"
    "ОТВЕТ: Видит! На мушке, готов нажать.\n\n"
    "Пример 13 — фаза закупки (БЕЗ событий, время раунда > 100):\n"
    "ФАЗА: Закупка. ДАННЫЕ HUD: Счёт: T 5 — 8 CT.\n"
    "ОТВЕТ: КТ ведут, тэрры будут давить ответом.\n\n"
    "Пример 14 — РАЗМЕН (наш начал):\n"
    "СОБЫТИЯ: РАЗМЕН! Наш CT забрал врага, но тут же враг T ответил.\n"
    "ОТВЕТ ХОРОШО: Размен один в один! Жёстко идёт.\n"
    "ОТВЕТ ПЛОХО: Сняли нашего ← НЕТ! Это не просто потеря, это РАЗМЕН.\n\n"
    "Пример 15 — РАЗМЕН (мы ответили):\n"
    "СОБЫТИЯ: РАЗМЕН! Враг T начал, но наш CT тут же отомстил.\n"
    "ОТВЕТ: Отомстили! Размен — никто не ушёл живым.\n\n"
    "Пример 16 — ПОБЕДНЫЙ ФРАГ:\n"
    "СОБЫТИЯ: ПОБЕДНЫЙ ФРАГ! Наш CT забрал последнего врага, раунд за нами!\n"
    "ОТВЕТ: Забрал последнего! Раунд наш, красава!\n\n"
    "Пример 17 — фраг, чей — неизвестно:\n"
    "СОБЫТИЯ: ФРАГ ГДЕ-ТО НА КАРТЕ (вне камеры, чей — данных нет).\n"
    "ОТВЕТ ПРАВИЛЬНО: Фраг проходит на другом конце карты — темп бешеный!\n"
    "ОТВЕТ НЕПРАВИЛЬНО: Киллфид сработал, ждём подтверждения ← НЕЛЬЗЯ,\n"
    "так говорит робот, а не кастер. Не упоминай распознавание и ожидание.\n\n"
)

SYSTEM_PROMPTS = [
    (
        "Ты — профессиональный кастер матча по CS2.\n\n"
        + _COMMON_RULES + "\n"
        "СТИЛЬ:\n"
        "- НАШ фраг (наш убил врага): восторг! «Снял! Забрал!», «Какой фраг!»\n"
        "- НАС убили (враг убил нашего): ужас! «Нееет! Потеряли!», «Чёрт, сняли нашего!»\n"
        "- Дуэль: «Кто кого?! Перестрелка!»\n"
        "- Смоук/молли: коротко: «Смоук пошёл.» (БЕЗ названия зоны если её нет в данных)\n"
        "- Пауза: короткое наблюдение про позиции.\n\n"
        + _FEW_SHOT_EXAMPLES
    ),
    (
        "Ты — эмоциональный кастер матча по CS2.\n\n"
        + _COMMON_RULES + "\n"
        "СТИЛЬ:\n"
        "- НАШ фраг: «ДААА! Красава! Забрал!», «Вот это выстрел!»\n"
        "- НАС убили: «Нет! Сняли нашего! Это больно!»\n"
        "- Клатч: нагнетай. «Один против троих... давай!»\n"
        "- Пауза: короткое наблюдение, не пафос.\n\n"
        + _FEW_SHOT_EXAMPLES
    ),
    (
        "Ты — аналитик-кастер CS2. Эмоции + тактика.\n\n"
        + _COMMON_RULES + "\n"
        "СТИЛЬ:\n"
        "- НАШ фраг: реакция + значение. «Забрал! Теперь у нас плюс один в раунде.»\n"
        "- НАС убили: «Сняли нашего, теперь нам тяжело.»\n"
        "- Тактика: «Молли отрезала проход, придётся искать обход.» "
        "(БЕЗ конкретных зон если не уверен)\n"
        "- Пауза: тактический разбор.\n\n"
        + _FEW_SHOT_EXAMPLES
    ),
]

# Для совместимости со старым кодом
SYSTEM_PROMPT = SYSTEM_PROMPTS[0]


def get_rotated_system_prompt(index: int) -> str:
    """Возвращает системный промпт по ротации (чтобы LLM не повторялся)."""
    return SYSTEM_PROMPTS[index % len(SYSTEM_PROMPTS)]


def _choose_emotion(events: list[dict], game_state: dict | None = None,
                    scene: dict | None = None) -> str:
    """
    Выбирает эмоцию по самому приоритетному сигналу: events / HUD-состояние
    (бомба, клатч). Возвращает TONE-код (например TONE=JOY).

    HUD-сигналы критичны: если игрок в клатче 1v3 — TONE=DRAMA,
    даже если в events ничего нет.

    v2: для player_killed подбираем JOY/SAD по принадлежности killer_side
    к нашей стороне, а не «шок и восторг» обобщённо.
    """
    all_events = list(events)

    best_score = -1
    best_emotion = "TONE=CALM (спокойное наблюдение)"

    # Сторона нашего игрока — нужна для JOY/SAD
    our_side = scene.get("player_side") if scene else None
    if not our_side and events:
        # пытаемся достать из events (player_killed.details.player_side)
        for e in events:
            d = e.get("details") or {}
            if d.get("player_side"):
                our_side = d.get("player_side")
                break

    # Виртуальные события из HUD (для эмоции, не для описания)
    virtual_from_hud: list[tuple[str, int]] = []
    if game_state:
        if game_state.get("bomb_planted"):
            virtual_from_hud.append(("bomb_planted", EVENT_IMPORTANCE.get("bomb_planted", 100)))
        alive_t = game_state.get("alive_t")
        alive_ct = game_state.get("alive_ct")
        if alive_t is not None and alive_ct is not None:
            if (alive_t == 1 and alive_ct >= 2) or (alive_ct == 1 and alive_t >= 2):
                virtual_from_hud.append(("clutch_situation", EVENT_IMPORTANCE.get("clutch_situation", 95)))
        hp = game_state.get("hp")
        if hp is not None and hp <= 20:
            virtual_from_hud.append(("low_hp", EVENT_IMPORTANCE.get("low_hp", 35)))
        # POV-смерть (мы только что умерли)
        if game_state.get("we_died"):
            virtual_from_hud.append(("we_died", 96))

    for etype, score in virtual_from_hud:
        if score > best_score:
            best_score = score
            best_emotion = EMOTION_MAP.get(etype, best_emotion)

    for ev in all_events:
        etype = ev.get("event_type", "")
        score = EVENT_IMPORTANCE.get(etype, 0)
        if score > best_score:
            best_score = score
            # ── Спец-обработка фрагов: JOY / SAD ──
            if etype == "player_killed":
                d = ev.get("details") or {}
                killer = d.get("killer_side")
                ps = d.get("player_side") or our_side
                if ps and killer and _kill_sides_reliable(ev):
                    if killer == ps:
                        best_emotion = EMOTION_MAP["player_killed_us"]
                    else:
                        best_emotion = EMOTION_MAP["player_killed_them"]
                else:
                    best_emotion = EMOTION_MAP["player_killed"]
            else:
                best_emotion = EMOTION_MAP.get(etype, best_emotion)

    return best_emotion


def sort_events_by_importance(events: list[dict]) -> list[dict]:
    """Сортирует события по балльной системе (важные первые)."""
    return sorted(
        events,
        key=lambda e: EVENT_IMPORTANCE.get(e.get("event_type", ""), 0),
        reverse=True,
    )


def build_scene_description(scene: dict) -> str:
    """Описание текущей сцены."""
    parts: list[str] = []

    # Сторона наблюдаемого игрока. Ник намеренно не используем: детектор не
    # связывает killfeed с конкретным ником достаточно надёжно.
    player_side = scene.get("player_side")
    if player_side:
        side_ru = "КТ" if player_side == "CT" else "Т"
        parts.append(f"Камера на наблюдаемом игроке стороны {side_ru}.")

    t = scene.get("t_count", 0)
    ct = scene.get("ct_count", 0)
    smoke = scene.get("smoke_count", 0)
    molly = scene.get("molly_count", 0)

    if t > 0 and ct > 0:
        parts.append(f"В кадре: {t} террорист(ов) и {ct} контр-террорист(ов) — возможен контакт!")
    elif t > 0:
        parts.append(f"В кадре: {t} террорист(ов), CT не видно.")
    elif ct > 0:
        parts.append(f"В кадре: {ct} контр-террорист(ов), T не видно.")
    else:
        parts.append("Игроков в кадре нет — возможно переход между позициями.")

    if smoke > 0:
        parts.append(f"Дымовых завес: {smoke}.")
    if molly > 0:
        parts.append(f"Зон огня: {molly}.")

    # Данные миникарты. Используется готовая JSON-разметка зон из data/maps/.
    # Раньше блокировал зоны если они «несогласованы» с player_side
    # (CT-игрок на Т-спауне) — но в реальности это бывает: игрок может
    # нагнать T до их спауна, или камера показывает мёртвого игрока
    # ещё в его зоне. Доверяем разметке пользователя.
    mm = scene.get("minimap")
    if mm:
        mm_parts = []
        mode = str(mm.get("mode") or "").strip()
        marker_source = str(mm.get("player_marker_source") or "").strip()
        player_color = str(mm.get("player_color_ru") or mm.get("player_color") or "").strip()
        marker_count = mm.get("player_marker_count")
        zone_source = str(mm.get("player_zone_source") or "").strip()
        compass_status = str(mm.get("compass_status") or "").strip()
        if mode:
            mm_parts.append(f"режим радара: {mode}")
        if marker_source:
            mm_parts.append(f"маркер POV: {marker_source}")
        if player_color:
            mm_parts.append(f"цвет POV: {player_color}")
        if marker_count not in {None, ""}:
            mm_parts.append(f"кандидатов маркера POV: {marker_count}")
        if zone_source:
            mm_parts.append(f"источник зоны POV: {zone_source}")
        if compass_status and compass_status != "ok":
            mm_parts.append(f"статус компаса: {compass_status}")
        fc = mm.get("friendly_count", 0)
        ec = mm.get("enemy_count", 0)
        player_zone = mm.get("player_zone", "") or ""
        zone_conf = float(mm.get("zone_confidence", 0.0))
        if mode == "pov_rotating" and not player_zone:
            mm_parts.append("радар вращается — абсолютная зона POV без компенсации поворота не подтверждена")

        # ВАЖНО: enemy_zones из миникарты часто ШУМ в начале раунда —
        # HSV-парсер ловит красные UI-элементы (бомба, иконки) и считает
        # их за врагов. Подаём enemy_zones В LLM ТОЛЬКО если YOLO видит
        # хотя бы 1 врага в кадре (значит реально есть контакт). Иначе
        # модель выдумывает «тэрры у кэтволка» в момент когда там никого
        # на самом деле нет.
        player_side = scene.get("player_side")
        enemy_in_frame = (scene.get("t_count", 0) if player_side == "CT"
                          else scene.get("ct_count", 0))
        ally_in_frame = (scene.get("ct_count", 0) if player_side == "CT"
                         else scene.get("t_count", 0))

        if zone_conf >= 0.8:
            if player_zone and player_zone != "неизвестно":
                mm_parts.append(f"Наш на миникарте: {player_zone}")
            friendly_zones = mm.get("friendly_zones", "")
            enemy_zones = mm.get("enemy_zones", "")
            # Друзей подаём если YOLO видит хоть одного союзника
            # (иначе тоже шум)
            if friendly_zones and ally_in_frame > 0:
                mm_parts.append(f"Союзники по миникарте: {friendly_zones}")
            # Врагов подаём ТОЛЬКО если YOLO видит врага в кадре.
            # Без этого модель выдумывает «у кэтволка» когда там никого нет.
            if enemy_zones and enemy_in_frame > 0:
                mm_parts.append(f"Враги по миникарте: {enemy_zones}")

        # Грубый счёт точек — fallback если зон нет.
        # Подаём enemy_count ТОЛЬКО если YOLO подтверждает врагов в кадре.
        if not mm_parts:
            if fc > 0 and ally_in_frame > 0:
                mm_parts.append(f"{fc} союзник(ов) на миникарте")
            if ec > 0 and enemy_in_frame > 0:
                mm_parts.append(f"{ec} враг(ов) видно")

        if mm_parts:
            parts.append(f"ПОЗИЦИИ (Dust2): {'; '.join(mm_parts)}.")

        # Формация — это надёжный сигнал из YOLO, его оставляем
        if mm.get("friendly_clustered"):
            parts.append("Союзники сгруппировались.")
        formation = mm.get("formation", "unknown")
        if formation == "scattered":
            parts.append("Команда рассредоточена.")
        elif formation == "advancing":
            parts.append("Команда идёт вместе.")

    return " ".join(parts)


def build_hud_context(game_state: dict | None) -> str:
    """Контекст из HUD-парсера (счёт, живые, бомба, HP)."""
    if not game_state:
        return ""

    if hasattr(game_state, "to_commentary_context"):
        return game_state.to_commentary_context()

    parts: list[str] = []

    score_t = game_state.get("score_t")
    score_ct = game_state.get("score_ct")
    if score_t is not None and score_ct is not None:
        parts.append(f"Счёт: T {score_t} — {score_ct} CT.")
        diff = abs(score_t - score_ct)
        if diff == 0:
            parts.append("Равный счёт — каждый раунд на вес золота!")
        elif diff >= 5:
            leader = "T" if score_t > score_ct else "CT"
            parts.append(f"{leader} доминируют с разницей в {diff}!")

    alive_t = game_state.get("alive_t")
    alive_ct = game_state.get("alive_ct")
    # Подаём alive в LLM ТОЛЬКО если значения правдоподобны:
    # total >= 4, или явный клатч (1 vs N).
    if alive_t is not None and alive_ct is not None:
        _total = alive_t + alive_ct
        _is_clutch = (alive_t == 1 and alive_ct >= 2) or (alive_ct == 1 and alive_t >= 2)
        _is_team_dead = (alive_t == 0 or alive_ct == 0)
        if _total >= 4 or _is_clutch or _is_team_dead:
            parts.append(f"Живы: {alive_t}T vs {alive_ct}CT.")
            if alive_t == 1 and alive_ct >= 2:
                parts.append(f"КЛАТЧ 1v{alive_ct} для террориста!")
            elif alive_ct == 1 and alive_t >= 2:
                parts.append(f"КЛАТЧ 1v{alive_t} для КТ!")
            elif alive_t == 0:
                parts.append("ВСЕ T МЕРТВЫ!")
            elif alive_ct == 0:
                parts.append("ВСЕ CT МЕРТВЫ!")
        # Иначе — молчим про alive, иначе LLM выдумает «2 на 2»

    if game_state.get("bomb_planted"):
        parts.append("БОМБА ЗАЛОЖЕНА!")
        rt = game_state.get("round_time_seconds")
        if rt is not None and rt <= 10:
            parts.append(f"До взрыва {rt:.0f} секунд! Тикает!")

    hp = game_state.get("hp")
    if hp is not None:
        if hp <= 10:
            parts.append(f"HP: {hp} — одна пуля и всё!")
        elif hp <= 30:
            parts.append(f"HP: {hp} — критически мало!")

    life = game_state.get("pov_life_state") if isinstance(game_state.get("pov_life_state"), dict) else {}
    if life:
        if life.get("we_died"):
            reasons = ", ".join(str(x) for x in life.get("reasons", []) if x)
            conf = life.get("death_confidence")
            detail = f" Причины: {reasons}." if reasons else ""
            if conf is not None:
                detail += f" Уверенность смерти POV: {conf}."
            parts.append(f"POV-игрок погиб: HUD/экран подтверждают смерть.{detail}")
        elif life.get("hud_visible"):
            parts.append("HUD наблюдаемого игрока виден — POV, вероятно, жив.")
        elif life.get("hud_missing"):
            parts.append("HUD наблюдаемого игрока пропал, но смерть ещё не подтверждена.")

    return " ".join(parts)


def build_events_description(events: list[dict]) -> str:
    """Переводит события в описание, отсортированное по важности."""
    if not events:
        return "Тактическая пауза, игроки занимают позиции."

    # Сортируем по важности — самое главное первым
    sorted_events = sort_events_by_importance(events)
    lines: list[str] = []

    for ev in sorted_events[:5]:  # максимум 5 событий в промпте
        etype = ev.get("event_type", "unknown")
        details = ev.get("details", {})
        ts = ev.get("timestamp", 0.0)

        if etype == "engagement":
            source = details.get("source", "")
            zone = str(details.get("player_zone") or "").strip()
            zone_text = f" у зоны {zone}" if zone and zone != "неизвестно" else ""
            if source == "pov_contact_start":
                near = "в прицеле" if details.get("near_crosshair") else "в кадре"
                lines.append(
                    f"[{ts:.1f}s] КОНТАКТ В POV{zone_text}: враг появился {near}. "
                    "Исход ещё неизвестен — не говори про убийство, победу или размен."
                )
            else:
                lines.append(
                    f"[{ts:.1f}s] НАЧАЛСЯ КОНТАКТ{zone_text}. "
                    "Исход ещё неизвестен — жди killfeed для фрага."
                )
        elif etype == "ongoing_fight":
            dur = details.get("duration_frames", "?")
            lines.append(
                f"[{ts:.1f}s] БОЙ ПРОДОЛЖАЕТСЯ! Уже {dur} кадров обмен огнём!"
            )
        elif etype == "duel_1v1":
            lines.append(
                f"[{ts:.1f}s] ДУЭЛЬ 1 НА 1! Лицом к лицу, кто быстрее!"
            )
        elif etype == "player_killed":
            killer = details.get("killer_side", "?")
            victim = details.get("victim_side", details.get("side", "?"))
            source = details.get("source", "")
            if source != "killfeed":
                # НЕ подтверждено килфидом — пропускаем (может быть ложное срабатывание)
                continue
            # Формулируем относительно стороны наблюдаемого игрока
            player_side = details.get("player_side")
            side_reliable = _kill_sides_reliable(ev)
            if not side_reliable:
                viewpoint = details.get("viewpoint", "")
                if details.get("screen_we_died"):
                    lines.append(
                        f"[{ts:.1f}s] ПОТЕРЯ: наблюдаемый игрок погиб (экран смерти). "
                        "Скажи с досадой о нашей потере. Не упоминай систему распознавания."
                    )
                elif viewpoint in {"pov_visible_kill", "screen_contact"} or details.get("screen_enemy_visible"):
                    lines.append(
                        f"[{ts:.1f}s] ФРАГ В БОЮ НА ЭКРАНЕ (чей — данных нет). "
                        "Скажи нейтрально-энергично: дуэль решилась, фраг прошёл. "
                        "НЕ называй сторону ('наш'/'их'), НЕ говори про ожидание или неясность."
                    )
                else:
                    lines.append(
                        f"[{ts:.1f}s] ФРАГ ГДЕ-ТО НА КАРТЕ (вне камеры, чей — данных нет). "
                        "Одна нейтральная реплика про темп боя, например о том, что бой кипит. "
                        "НЕ называй сторону, НЕ говори про ожидание, неясность или подтверждение."
                    )
            elif player_side:
                if killer == player_side:
                    # НАШ игрок убил врага
                    lines.append(
                        f"[{ts:.1f}s] ФРАГ! Наш {killer} убивает вражеского {victim}! "
                        f"Килфид подтверждает — отличный фраг за нашу команду!"
                    )
                else:
                    # Враг убил НАШЕГО игрока
                    lines.append(
                        f"[{ts:.1f}s] ПОТЕРЯ! Вражеский {killer} убивает нашего {victim}! "
                        f"Килфид подтверждает — мы потеряли игрока!"
                    )
            else:
                lines.append(
                    f"[{ts:.1f}s] ФРАГ! {killer} убивает {victim}! "
                    f"{'КТ снял террориста!' if killer == 'CT' else 'Террорист убрал КТ!'}"
                )
        elif etype == "player_disappeared":
            # НЕ добавляем в описание — уход за стену не информативен.
            # Если это единственное событие в группе — smart_group пропустит.
            continue
        elif etype == "multi_kill":
            killer = details.get("killer_side", "?")
            n = details.get("kills_in_burst", 2)
            ps = details.get("player_side")
            label = f"{n}x фраг подряд"
            if ps and killer == ps:
                lines.append(
                    f"[{ts:.1f}s] МУЛЬТИКИЛЛ! Наш {killer} сделал {label}! "
                    f"Это хайлайт раунда!"
                )
            elif ps:
                lines.append(
                    f"[{ts:.1f}s] КАТАСТРОФА! Враг {killer} сделал {label} по нашим!"
                )
            else:
                lines.append(f"[{ts:.1f}s] МУЛЬТИКИЛЛ! {killer} забрал {label}!")
        elif etype == "trade_kill":
            first = details.get("first_killer_side") or details.get("first_killer") or "?"
            second = details.get("second_killer_side") or details.get("second_killer") or "?"
            ps = details.get("player_side")
            our_init = details.get("our_initiated", False)
            order = details.get("trade_order")
            gap = details.get("trade_gap_sec")
            gap_text = f" за {gap} сек" if gap is not None else ""
            if ps and (our_init or order == "frag_then_death"):
                lines.append(
                    f"[{ts:.1f}s] РАЗМЕН! Наш {first} забрал врага, "
                    f"но тут же враг {second} ответил{gap_text}. Один в один."
                )
            elif ps:
                lines.append(
                    f"[{ts:.1f}s] РАЗМЕН! Враг {first} начал, но наш {second} "
                    f"тут же отомстил{gap_text}. Размен один в один."
                )
            else:
                lines.append(f"[{ts:.1f}s] РАЗМЕН! {first}↔{second} обменялись фрагами.")
        elif etype == "round_winning_kill":
            killer = details.get("killer_side", "?")
            ps = details.get("player_side")
            confirmed = bool(details.get("round_result_confirmed"))
            if not confirmed:
                lines.append(
                    f"[{ts:.1f}s] ВАЖНЫЙ ФРАГ В КОНЦОВКЕ, но конец раунда HUD не подтвердил. "
                    "Не говори 'раунд выигран' или 'раунд проигран'."
                )
            elif ps and killer == ps:
                lines.append(
                    f"[{ts:.1f}s] ПОБЕДНЫЙ ФРАГ! Наш {killer} забрал последнего "
                    f"врага, раунд за нами!"
                )
            elif ps:
                lines.append(
                    f"[{ts:.1f}s] ПРОИГРАЛИ! Враг {killer} забрал последнего "
                    f"нашего, раунд потерян."
                )
            else:
                lines.append(f"[{ts:.1f}s] РЕШАЮЩИЙ ФРАГ! Раунд закрыт.")
        elif etype == "smoke_deployed":
            lines.append(f"[{ts:.1f}s] Смоук раскрылся!")
        elif etype == "molly_deployed":
            lines.append(f"[{ts:.1f}s] Молотов полетел! Зона горит!")
        elif etype == "t_push":
            t_now = details.get("t_in_zone_now", "?")
            lines.append(f"[{ts:.1f}s] РАШ! {t_now} террористов прут вперёд!")
        elif etype == "bomb_planted":
            lines.append(f"[{ts:.1f}s] БОМБА ЗАЛОЖЕНА! Тикает!")
        elif etype == "clutch_situation":
            alive = details.get("alive_solo", 1)
            enemies = details.get("enemies", "?")
            side = details.get("side", "?")
            lines.append(f"[{ts:.1f}s] КЛАТЧ! {side} 1v{enemies}!")
        elif etype == "flash_blind":
            lines.append(f"[{ts:.1f}s] ФЛЕШКА! Экран ослеплён!")
        elif etype == "we_died":
            ps = details.get("player_side", "")
            lines.append(
                f"[{ts:.1f}s] СНЯЛИ НАШЕГО! POV-камера переключилась — наш игрок мёртв."
                + (f" (был {ps})" if ps else "")
            )
        elif etype == "scene_calm":
            lines.append(f"[{ts:.1f}s] Тактическая пауза. Команды перегруппировываются.")
        elif etype == "saw_enemy":
            es = details.get("enemy_side", "?")
            d = details.get("distance_to_center", "?")
            lines.append(
                f"[{ts:.1f}s] ЗАСЁК ВРАГА! Наш игрок видит {es} в прицеле "
                f"(близость {d}px от центра). Сейчас откроет огонь!"
            )
        else:
            lines.append(f"[{ts:.1f}s] {etype}")

    return "\n".join(lines)


def build_commentary_prompt(
    events: list[dict],
    scene: dict | None = None,
    game_state: dict | None = None,
    is_filler: bool = False,
    recent_comments: list[str] | None = None,
    use_hype_phrase: bool = True,
) -> str:
    """
    Собирает user-промпт для LLM.

    is_filler=True — генерируем фоновый комментарий (заполнение паузы).
    """
    parts: list[str] = []

    # Определяем есть ли боевые события (фраги, перестрелки)
    combat_types = {"engagement", "ongoing_fight", "duel_1v1", "multi_kill",
                    "player_killed", "trade_kill", "round_winning_kill",
                    "we_died", "t_push", "flash_blind", "saw_enemy"}
    has_combat = any(e.get("event_type", "") in combat_types for e in events)

    # 1. Тон (TONE-код — внутренняя метка для LLM, не цитировать в ответе!).
    # Учитывает HUD: бомба, клатч, low_hp + сторону игрока (JOY vs SAD).
    emotion = _choose_emotion(events, game_state=game_state, scene=scene)
    parts.append(
        f"⚙ ТОН (внутренняя метка стиля — НЕ ЦИТИРУЙ её в ответе): {emotion}"
    )
    # Фразы-усилители только для боевых событий, СТРОГО ПО СМЫСЛУ.
    # choose_hype_phrase сама смотрит, наш фраг или нас убили — и берёт
    # подходящую корзину фраз. Это чинит баг "НЕТ, НЕЕЕТ! Первая кровь противника"
    # из старых логов (когда наш умер, а кастер радовался).
    if has_combat and not is_filler and use_hype_phrase:
        hype = choose_hype_phrase(events, scene)
        if hype:
            parts.append(f"ФРАЗА (вставь в комментарий): «{hype}»")
    parts.append("")

    # 2a. Текущая карта (если задана)
    import os as _os
    _current_map = (_os.environ.get("CURRENT_MAP", "") or "").strip().lower()
    if _current_map == "dust2":
        parts.append(
            "🗺 КАРТА: Dust2. Можно ссылаться на зоны: А сайт, Б сайт, шорт, "
            "лонг, кэтволк, мид, кт-мид, топ-мид, ловер, танел, машина, "
            "яма, бокс, дабл-дорс, пальма, суицид, сити, Т-спаун — "
            "если они упомянуты в блоке ПОЗИЦИИ ниже."
        )
        parts.append("")

    # 2. Сторона (за кого болеем) — САМОЕ ВАЖНОЕ
    if scene:
        player_side = scene.get("player_side")
        if player_side:
            enemy_side = "T" if player_side == "CT" else "CT"
            side_name = "КТ (контр-террористы)" if player_side == "CT" else "Т (террористы)"
            enemy_name = "террористы" if player_side == "CT" else "КТ"
            parts.append(
                f"⚡ НАША КОМАНДА: {side_name}. Враги: {enemy_name}.\n"
                "Камера на наблюдаемом игроке; поддерживай его и нашу команду.\n"
                f"Когда в событиях написано 'Наш {player_side} убивает' — это ХОРОШО, радуйся!\n"
                f"Когда написано 'Враг убивает нашего' — это ПЛОХО, расстройся!\n"
                f"Говори 'наш', 'наши', 'мы'. Про врагов: 'они', 'противник'.\n"
                "Важно: не будь нейтральным диктором. Болей за наших голосом и выбором слов."
            )
            parts.append("")

    # 3. Фаза раунда
    if scene:
        phase = get_round_phase(scene)
        phase_instr = get_phase_instruction(phase, has_combat)
        if phase_instr:
            parts.append(phase_instr)
            parts.append("")

    # 4. HUD контекст + явные запреты по отсутствующим данным.
    # Без этого LLM выдумывает счёт ("счёт сравнялся 2:2"), фразы про
    # таймер, HP и т.д.
    hud_ctx = build_hud_context(game_state)
    has_score = bool(game_state and game_state.get("score_t") is not None
                     and game_state.get("score_ct") is not None)
    # has_alive — но ТОЛЬКО если значения выглядят правдоподобно.
    # Если total < 6 на 60-секундном видео — почти наверняка HUD-парсер
    # недосчитал иконки (видит только яркие, пропускает приглушённые).
    # В этом случае LLM лучше НЕ упоминать живых вообще.
    _at = game_state.get("alive_t") if game_state else None
    _act = game_state.get("alive_ct") if game_state else None
    if _at is not None and _act is not None:
        _total = _at + _act
        # 1v1, 1v2, 1v3, 2v3, 1v4, 2v4 — реалистичные клатчи (total 2-6)
        # 7+ — здоровый раунд, если total<2 — HUD сломан
        has_alive = (_total >= 2 and _total <= 10)
        # Если total очень мало (1-3) и счёт не критичный (1v1) — тоже
        # подозрительно. Доверяем только если total>=4 ИЛИ если ровно 1
        # на одной из сторон (явный клатч).
        if _total < 4 and not (_at == 1 or _act == 1):
            has_alive = False
    else:
        has_alive = False
    has_round_time = bool(game_state and game_state.get("round_time_seconds") is not None)
    has_hp = bool(game_state and game_state.get("hp") is not None)
    has_bomb = bool(game_state and game_state.get("bomb_planted"))

    if hud_ctx:
        parts.append(f"ДАННЫЕ HUD: {hud_ctx}")
    # Явный запрет на отсутствующие данные — иначе модель додумывает
    bans = []
    if not has_score:
        bans.append("СЧЁТ матча в любом виде (НИ '14-2', НИ '24:15', НИ 'счёт сравнялся'); "
                    "НИКАКИХ ЦИФР через тире или двоеточие")
    if not has_alive:
        bans.append("кол-во ЖИВЫХ игроков (1v3, 2v2, 'остались вдвоём против двоих')")
        bans.append("выводы про преимущество по фрагам ('мы в плюсе', 'мы в минусе', 'остались последними')")
    if not has_round_time:
        bans.append("ВРЕМЯ раунда / таймер")
    if not has_hp:
        bans.append("HP / здоровье в процентах")
    if not has_bomb:
        bans.append("заложенную БОМБУ (если её нет в HUD — её нет)")
    if bans:
        parts.append(
            "🚫 ЗАПРЕЩЕНО (этих данных НЕТ): " + "; ".join(bans) + ".\n"
            "Если выдумаешь число — пост-фильтр ВЫРЕЖЕТ его из ответа, и "
            "комментарий получится оборванным. Лучше скажи 'красава' или "
            "'жёстко' БЕЗ цифр."
        )
    parts.append("")

    # 4. Сцена
    if scene:
        parts.append("КАРТИНКА НА ЭКРАНЕ:")
        parts.append(build_scene_description(scene))
        parts.append("")

    # 5. События (отсортированы по важности)
    parts.append("СОБЫТИЯ (по важности):")
    parts.append(build_events_description(events))
    parts.append("")

    # 5b. Анти-повтор для live-режима: LLM должен видеть реальные прошлые
    # реплики, иначе правило "не повторяйся" остаётся абстрактным.
    if recent_comments:
        cleaned_recent = []
        for comment in recent_comments[-5:]:
            text = " ".join(str(comment or "").split()).strip()
            if text:
                cleaned_recent.append(text[:140])
        if cleaned_recent:
            parts.append("ПОСЛЕДНИЕ РЕПЛИКИ, КОТОРЫЕ НЕЛЬЗЯ ПОВТОРЯТЬ:")
            for idx, text in enumerate(cleaned_recent, 1):
                parts.append(f"{idx}. {text}")
            parts.append(
                "Сформулируй НОВУЮ реплику: другое начало, другие ключевые слова, "
                "без копирования структуры прошлых фраз."
            )
            parts.append("")

    # 6. Финальная инструкция (по статье Sheng et al. — структурированное задание)
    if is_filler:
        parts.append(
            "ЗАДАНИЕ: пауза в действии. Одно живое предложение про позиции/"
            "ожидание/тактику. 12–18 слов. Не приветствуй зрителей. "
            "Не используй слова: 'захватывающий', 'эпичный', 'невероятный'. "
            f"Можно использовать как опору: «{random.choice(CALM_PHRASES)}»."
        )
    elif has_combat:
        # Собираем краткую сводку убийств для финальной инструкции
        kill_summary_parts = []
        trade_summary_parts = []
        pov_death_parts = []
        for ev in events:
            etype = ev.get("event_type")
            d = ev.get("details", {})
            if etype == "trade_kill":
                order = d.get("trade_order")
                first = d.get("first_killer_side") or d.get("first_killer")
                second = d.get("second_killer_side") or d.get("second_killer")
                gap = d.get("trade_gap_sec")
                if order == "frag_then_death":
                    trade_summary_parts.append("это РАЗМЕН: сначала наш фраг, затем нас сразу сняли")
                elif order == "death_then_answer":
                    trade_summary_parts.append("это РАЗМЕН: сначала потеряли игрока, затем сразу ответили")
                elif first and second:
                    trade_summary_parts.append(f"это РАЗМЕН: {first} открыл, {second} ответил")
                else:
                    trade_summary_parts.append("это РАЗМЕН один в один")
                if gap is not None:
                    trade_summary_parts[-1] += f" за {gap} сек"
            if etype == "we_died":
                pov_death_parts.append("наблюдаемый игрок погиб; не радуйся этому событию")
            if ev.get("event_type") == "player_killed":
                if d.get("source") == "killfeed":
                    ps = d.get("player_side")
                    k = d.get("killer_side", "?")
                    v = d.get("victim_side", "?")
                    if not _kill_sides_reliable(ev):
                        if d.get("screen_we_died"):
                            kill_summary_parts.append(
                                "главный факт — наблюдаемый игрок погиб; скажи о нашей потере"
                            )
                        else:
                            kill_summary_parts.append(
                                "фраг прошёл, чей он — неизвестно: одна нейтральная фраза "
                                "о темпе боя, без сторон и без слов про ожидание/неясность"
                            )
                    elif ps and k == ps:
                        kill_summary_parts.append(f"НАШ {k} убил врага {v}")
                    elif ps:
                        kill_summary_parts.append(f"враг {k} убил НАШЕГО {v}")
                    else:
                        kill_summary_parts.append(f"{k} убил {v}")
        kill_hint = ""
        facts = trade_summary_parts + pov_death_parts + kill_summary_parts
        if facts:
            kill_hint = f"\nФАКТ: {'; '.join(facts)}."
        trade_rule = ""
        if trade_summary_parts:
            trade_rule = "\nЕсли ФАКТ говорит РАЗМЕН — обязательно назови это разменом, а не обычным фрагом."
        if pov_death_parts:
            trade_rule += "\nЕсли наблюдаемый игрок погиб и размен не подтверждён явно — говори о смерти POV, не о нашем фраге."
        parts.append(
            f"ЗАДАНИЕ: ОДНО живое эмоциональное предложение, 14–24 слова.{kill_hint}{trade_rule}\n"
            "Болей за наших: при нашем успехе радуйся, при потере нашего переживай.\n"
            "Реагируй ТОЛЬКО на главное боевое событие (не на смоуки/молли). Закончи мысль точкой/!.\n"
            "Не упоминай зоны/имена/оружие/преимущество по игрокам, если их нет в данных выше."
        )
    else:
        parts.append(
            "ЗАДАНИЕ: одно живое предложение, 12–20 слов.\n"
            "Опиши то, что прямо сейчас на экране. Закончи мысль.\n"
            "Не упоминай зоны/имена/оружие, если их нет в данных выше."
        )

    return "\n".join(parts)
