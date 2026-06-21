"""
Модуль синтеза речи (Text-to-Speech) для озвучки комментариев CS2.

Поддерживает три провайдера:
1. Silero TTS (по умолчанию) — локальная модель, работает офлайн, русский язык.
   Модель скачивается при первом запуске (~100 MB) и кешируется.
2. gTTS (Google Text-to-Speech) — облачный, нужен интернет, бесплатный.
3. ElevenLabs — облачный платный сервис с самым высоким качеством и
   латентностью ~75 мс (модель eleven_flash_v2_5). Поддерживает стоковые
   голоса из Voice Library и персональные клоны голоса.

Для новичка:
- TTS (Text-to-Speech) — технология преобразования текста в речь.
- Silero Models — открытые модели от российских разработчиков, специализируются
  на русском языке. Работают через PyTorch, не требуют GPU.
- ElevenLabs — коммерческий сервис, выдаёт MP3 по HTTPS; мы скачиваем MP3,
  при необходимости конвертируем в WAV через pydub и воспроизводим.
- Аудио сохраняется как WAV-файл и может быть воспроизведено через pygame или sounddevice.
- Список доступных голосов у каждого провайдера разный: у Silero и gTTS он
  фиксированный, у ElevenLabs — динамический (запрашивается через /v1/voices).

Использование:
    engine = create_tts_engine("silero")        # или "gtts", или "elevenlabs"
    engine.speak("Какой фраг! Невероятный выстрел через смоук!")
    voices = engine.list_voices()  # [{voice_id, name, labels, preview_url}]

Fallback:
    primary = create_tts_engine("elevenlabs")
    fallback = create_tts_engine("silero")
    safe = FallbackTTSEngine(primary, fallback)
    safe.speak("Раунд за нами!")  # если ElevenLabs упадёт — Silero дотянет
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

logger = logging.getLogger("tts-engine")

_playback_process_lock = threading.Lock()
_playback_process: subprocess.Popen | None = None


class BaseTTSEngine(ABC):
    """Абстрактный базовый класс для TTS-движков."""

    _speak_lock = threading.Lock()

    @abstractmethod
    def synthesize(self, text: str, output_path: Path) -> Path:
        """
        Синтезирует текст в аудиофайл.

        text — текст комментария для озвучки.
        output_path — путь, куда сохранить аудио (.wav).
        Возвращает путь к файлу.
        """
        ...

    @abstractmethod
    def speak(self, text: str, speed: float = 1.0) -> None:
        """Синтезирует текст и сразу воспроизводит его (блокирующий вызов)."""
        ...

    def interrupt(self) -> None:
        """Пытается остановить текущее воспроизведение, если оно уже началось."""
        _stop_playback()

    def speak_async(self, text: str, speed: float = 1.0) -> threading.Thread:
        """
        Неблокирующая озвучка: запускает speak() в отдельном потоке.

        Для реального времени: пока TTS озвучивает один комментарий,
        основной поток продолжает захват экрана и детекцию.
        """
        def _run():
            with self._speak_lock:
                self.speak(text, speed=speed)

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        return t

    def list_voices(self) -> list[dict]:
        """
        Возвращает список доступных голосов в виде словарей с ключами:
            voice_id (str), name (str), labels (dict), preview_url (str | None).

        Для провайдеров с фиксированным набором голосов (Silero, gTTS) возвращается
        статический список. У ElevenLabs выполняется реальный HTTP-запрос к
        /v1/voices с кешированием на несколько минут. Базовая реализация —
        пустой список, чтобы UI мог выбрать "голос по умолчанию".
        """
        return []

    def set_voice(self, voice_id: str) -> None:
        """
        Меняет текущий голос движка по идентификатору, если поддерживается.

        Базовая реализация ничего не делает: провайдеры с фиксированным
        списком голосов (gTTS) безопасно игнорируют вызов; те, где смена
        возможна (Silero, ElevenLabs), переопределяют этот метод.
        """
        return


class SileroTTSEngine(BaseTTSEngine):
    """
    TTS на базе Silero Models (локальный, офлайн, русский язык).

    При первом создании скачивает модель через torch.hub (~100 MB).
    Далее модель кешируется в ~/.cache/torch/hub/.

    Параметры:
    - speaker: голос модели. Для спортивного комментатора используем 'aidar' (мужской,
      энергичный). Доступные: 'aidar', 'baya', 'kseniya', 'xenia', 'eugene'.
    - sample_rate: частота дискретизации (48000 Hz — максимальное качество).
    """

    # Модель v3_1_ru — мультиголосовая русская модель Silero v3.1
    # Поддерживает голоса: aidar, baya, kseniya, xenia, eugene
    SILERO_MODEL = "v3_1_ru"
    VALID_SPEAKERS = {"aidar", "baya", "kseniya", "xenia", "eugene"}

    def __init__(self, speaker: str = "aidar", sample_rate: int = 48000):
        self.speaker = speaker if speaker in self.VALID_SPEAKERS else "baya"
        self.sample_rate = sample_rate
        self._model = None
        self._lock = threading.Lock()

    def _ensure_model(self):
        """Ленивая загрузка модели: скачиваем только когда впервые нужна."""
        if self._model is not None:
            return

        with self._lock:
            if self._model is not None:
                return

            import torch

            logger.info("Загрузка Silero TTS модели (первый раз — скачивание ~100 MB)...")
            # Silero TTS v3.1 — мультиголосовая русская модель
            # speaker в torch.hub.load выбирает МОДЕЛЬ (v3_1_ru),
            # а конкретный голос (baya/aidar/...) передаётся в save_wav()
            cached_repo = Path.home() / ".cache" / "torch" / "hub" / "snakers4_silero-models_master"
            repo_or_dir = str(cached_repo) if cached_repo.exists() else "snakers4/silero-models"
            source = "local" if cached_repo.exists() else "github"
            self._model, _ = torch.hub.load(
                repo_or_dir=repo_or_dir,
                model="silero_tts",
                language="ru",
                speaker=self.SILERO_MODEL,
                source=source,
                trust_repo=True,
                skip_validation=True,
            )
            # Переводим на CPU (GPU не нужен для TTS — генерация быстрая)
            self._model.to(torch.device("cpu"))
            logger.info("Silero TTS модель загружена (model=%s, speaker=%s)",
                        self.SILERO_MODEL, self.speaker)

    def synthesize(self, text: str, output_path: Path,
                    speaker_override: str | None = None,
                    sample_rate_override: int | None = None) -> Path:
        """
        Синтезирует текст в WAV-файл через Silero.

        speaker_override — временная смена голоса для одного вызова.
        sample_rate_override — временная смена частоты (ниже = медленнее/глубже).
        """
        self._ensure_model()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        spk = speaker_override if (speaker_override and speaker_override in self.VALID_SPEAKERS) else self.speaker
        sr = sample_rate_override or self.sample_rate

        # save_wav — метод модели Silero, записывает аудио в файл
        self._model.save_wav(
            text=text,
            speaker=spk,
            sample_rate=sr,
            audio_path=str(output_path),
        )
        logger.info("Аудио сохранено: %s (speaker=%s, sr=%d)", output_path, spk, sr)
        return output_path

    def speak(self, text: str, speed: float = 1.0) -> None:
        """Синтезирует и воспроизводит текст."""
        # Создаём временный WAV и воспроизводим
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            self.synthesize(text, tmp_path)
            _play_wav(tmp_path, speed=speed)
        finally:
            # Удаляем временный файл после воспроизведения
            try:
                tmp_path.unlink()
            except OSError:
                pass

    # Метаданные голосов Silero для UI (название и краткое описание).
    _VOICE_META = {
        "aidar":   {"name": "Aidar",   "labels": {"language": "ru", "gender": "male",   "style": "neutral"}},
        "baya":    {"name": "Baya",    "labels": {"language": "ru", "gender": "female", "style": "neutral"}},
        "kseniya": {"name": "Kseniya", "labels": {"language": "ru", "gender": "female", "style": "soft"}},
        "xenia":   {"name": "Xenia",   "labels": {"language": "ru", "gender": "female", "style": "warm"}},
        "eugene":  {"name": "Eugene",  "labels": {"language": "ru", "gender": "male",   "style": "neutral"}},
    }

    def list_voices(self) -> list[dict]:
        """Возвращает фиксированный список голосов модели v3_1_ru."""
        return [
            {
                "voice_id": spk,
                "name": meta["name"],
                "labels": meta["labels"],
                "preview_url": None,
            }
            for spk, meta in self._VOICE_META.items()
        ]

    def set_voice(self, voice_id: str) -> None:
        """Меняет голос. Если voice_id неизвестен — оставляет прежний."""
        if voice_id and voice_id in self.VALID_SPEAKERS:
            self.speaker = voice_id


class GTTSEngine(BaseTTSEngine):
    """
    TTS через Google Translate (gTTS) — облачный, нужен интернет.

    Простой вариант: отправляет текст в Google Translate TTS,
    получает MP3, конвертирует в WAV для воспроизведения.
    Бесплатный, но зависит от интернета и может быть медленнее Silero.
    """

    def __init__(self, lang: str = "ru"):
        self.lang = lang

    def synthesize(self, text: str, output_path: Path) -> Path:
        """Синтезирует текст через gTTS → MP3 → WAV."""
        from gtts import gTTS

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # gTTS создаёт MP3; для единообразия сохраняем как MP3, а воспроизводим напрямую
        mp3_path = output_path.with_suffix(".mp3")
        tts = gTTS(text=text, lang=self.lang)
        tts.save(str(mp3_path))

        # Если нужен WAV — конвертируем через pydub. Если pydub/ffmpeg недоступны,
        # оставляем настоящий MP3 и возвращаем его путь; macOS afplay умеет MP3.
        try:
            from pydub import AudioSegment
            audio = AudioSegment.from_mp3(str(mp3_path))
            audio.export(str(output_path), format="wav")
            mp3_path.unlink(missing_ok=True)
            result_path = output_path
        except Exception as exc:  # noqa: BLE001
            logger.warning("gTTS MP3→WAV не сработал (%s), оставляю MP3: %s", exc, mp3_path)
            result_path = mp3_path

        logger.info("Аудио сохранено: %s", result_path)
        return result_path

    def speak(self, text: str, speed: float = 1.0) -> None:
        """Синтезирует и воспроизводит текст."""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            audio_path = self.synthesize(text, tmp_path)
            _play_wav(audio_path, speed=speed)
        finally:
            for path in {tmp_path, tmp_path.with_suffix(".mp3")}:
                try:
                    path.unlink()
                except OSError:
                    pass

    def list_voices(self) -> list[dict]:
        """gTTS не предоставляет выбора голоса, возвращаем псевдо-голос для UI."""
        return [
            {
                "voice_id": f"gtts:{self.lang}",
                "name": f"Google ({self.lang})",
                "labels": {"language": self.lang, "gender": "neutral"},
                "preview_url": None,
            }
        ]


class ElevenLabsError(RuntimeError):
    """Базовое исключение для ошибок ElevenLabs (auth, лимиты, сеть, 5xx)."""


class ElevenLabsTTSEngine(BaseTTSEngine):
    """
    TTS через ElevenLabs HTTP API.

    Используется модель eleven_flash_v2_5 — она оптимизирована для real-time
    (~75 мс латентность) и поддерживает 32 языка, включая русский.

    Параметры:
        api_key       — ключ из личного кабинета ElevenLabs (хранится в .env).
        voice_id      — идентификатор голоса по умолчанию. Можно посмотреть
                        в Voice Library → Use → копия URL или через list_voices().
        model_id      — модель синтеза (см. config/settings.py).
        base_url      — обычно "https://api.elevenlabs.io".
        timeout       — таймаут запроса. При истечении срабатывает fallback.

    Все сетевые ошибки оборачиваются в ElevenLabsError, чтобы внешняя
    FallbackTTSEngine могла единообразно их перехватить.
    """

    # Кеш списка голосов: чтобы каждое открытие UI не порождало запросов к API.
    _VOICES_CACHE_TTL_SEC = 300.0

    # Допустимые модели ElevenLabs (используются UI для проверки и подсказок).
    SUPPORTED_MODELS = {
        "eleven_flash_v2_5":      "Flash v2.5 (~75 мс, оптимум для real-time)",
        "eleven_multilingual_v2": "Multilingual v2 (выше качество, выше задержка)",
        "eleven_v3":              "Eleven v3 (макс. выразительность, для записи)",
    }

    # Значения по умолчанию для voice_settings (см. /v1/text-to-speech).
    DEFAULT_VOICE_SETTINGS = {
        "stability": 0.45,
        "similarity_boost": 0.75,
        "style": 0.35,
        "use_speaker_boost": True,
    }

    def __init__(
        self,
        api_key: str,
        voice_id: str = "",
        model_id: str = "eleven_flash_v2_5",
        base_url: str = "https://api.elevenlabs.io",
        timeout: float = 12.0,
        output_format: str = "mp3_44100_128",
        voice_settings: dict | None = None,
        manual_voices: list[dict] | None = None,
    ):
        if not api_key:
            raise ElevenLabsError(
                "ELEVENLABS_API_KEY пуст. Заполните ключ в .env, чтобы включить провайдер."
            )
        self.api_key = api_key
        self.voice_id = voice_id
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.output_format = output_format
        self.voice_settings = self._merge_voice_settings(voice_settings)
        # «Белый список» голосов из .env: показываем их в UI даже если /v1/voices упал.
        self.manual_voices: list[dict] = [
            {
                "voice_id": v.get("voice_id"),
                "name": v.get("name") or v.get("voice_id"),
                "labels": v.get("labels") or {},
                "preview_url": v.get("preview_url"),
                "category": v.get("category") or "manual",
            }
            for v in (manual_voices or [])
            if v.get("voice_id")
        ]
        self._voices_cache: list[dict] | None = None
        self._voices_cache_ts: float = 0.0
        self._cache_lock = threading.Lock()

    def _merge_voice_settings(self, overrides: dict | None) -> dict:
        """Сливает пользовательские overrides с DEFAULT_VOICE_SETTINGS и валидирует диапазоны."""
        merged = dict(self.DEFAULT_VOICE_SETTINGS)
        if overrides:
            for key in ("stability", "similarity_boost", "style"):
                value = overrides.get(key)
                if value is None:
                    continue
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                merged[key] = max(0.0, min(1.0, value))
            if "use_speaker_boost" in overrides:
                merged["use_speaker_boost"] = bool(overrides["use_speaker_boost"])
        return merged

    def update_voice_settings(self, overrides: dict) -> dict:
        """Меняет voice_settings на лету (только перечисленные ключи). Возвращает актуальный набор."""
        if overrides:
            for key in ("stability", "similarity_boost", "style"):
                value = overrides.get(key)
                if value is None:
                    continue
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                self.voice_settings[key] = max(0.0, min(1.0, value))
            if "use_speaker_boost" in overrides:
                self.voice_settings["use_speaker_boost"] = bool(overrides["use_speaker_boost"])
        return dict(self.voice_settings)

    def update_model(self, model_id: str) -> str:
        """Меняет модель синтеза, если она в списке поддерживаемых."""
        if model_id and model_id in self.SUPPORTED_MODELS:
            self.model_id = model_id
        return self.model_id

    # ── HTTP helpers ────────────────────────────────────────────────────────

    def _headers(self, *, accept_audio: bool = False) -> dict:
        h = {"xi-api-key": self.api_key}
        if accept_audio:
            h["Accept"] = "audio/mpeg"
            h["Content-Type"] = "application/json"
        else:
            h["Accept"] = "application/json"
        return h

    def _request_json(self, method: str, path: str, **kwargs):
        """Универсальный HTTP-запрос с превращением любой ошибки в ElevenLabsError.

        ВАЖНО: follow_redirects=True. В мае 2026 ElevenLabs начал возвращать
        302 Found на /v1/text-to-speech и /v1/voices, перенаправляя запросы на
        новые региональные эндпоинты. Без follow_redirects httpx не следует
        за редиректом, status_code остаётся 302 (<400, не считается ошибкой),
        и в файл записывается тело редирект-страницы вместо аудио — поэтому
        браузер потом ругается "The operation is not supported".
        """
        import httpx

        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
                response = client.request(method, url, **kwargs)
            if response.status_code >= 400:
                raise ElevenLabsError(
                    f"ElevenLabs {method} {path} → {response.status_code}: {response.text[:200]}"
                )
            if response.status_code >= 300:
                # Сюда попадаем, только если редирект не отработал по какой-то причине.
                raise ElevenLabsError(
                    f"ElevenLabs {method} {path} → {response.status_code} (redirect not followed)"
                )
            return response
        except httpx.HTTPError as exc:
            raise ElevenLabsError(f"ElevenLabs network error: {exc}") from exc

    # ── Voices API ──────────────────────────────────────────────────────────

    def list_voices(self) -> list[dict]:
        """
        Возвращает голоса для UI. Стратегия:

        1) Тянем /v1/voices у ElevenLabs.
        2) Если запрос успешен — берём API-список как основу и дописываем
           manual_voices, которых нет в ответе (например, голоса из других
           аккаунтов, специально прописанные в .env).
        3) Если запрос упал (например, 401 при отсутствии voices_read) —
           возвращаем manual_voices как fallback, чтобы UI не остался пустым.

        Результат кешируется на _VOICES_CACHE_TTL_SEC секунд.
        """
        with self._cache_lock:
            now = time.time()
            if (
                self._voices_cache is not None
                and (now - self._voices_cache_ts) < self._VOICES_CACHE_TTL_SEC
            ):
                return list(self._voices_cache)

        api_voices: list[dict] = []
        api_error: Exception | None = None
        try:
            response = self._request_json("GET", "/v1/voices", headers=self._headers())
            try:
                payload = response.json()
            except ValueError as exc:
                raise ElevenLabsError(f"ElevenLabs /v1/voices: invalid JSON: {exc}") from exc
            for item in payload.get("voices", []):
                api_voices.append(
                    {
                        "voice_id": item.get("voice_id"),
                        "name": item.get("name") or "Unnamed voice",
                        "labels": item.get("labels") or {},
                        "preview_url": item.get("preview_url"),
                        "category": item.get("category"),  # cloned / premade / generated
                    }
                )
        except ElevenLabsError as exc:
            api_error = exc

        # Сливаем API-список и manual_voices так, чтобы:
        #   • при успехе API: API первичен, manual дополняет неизвестные voice_id.
        #   • при ошибке API: возвращаем manual_voices как есть.
        seen_ids: set[str] = {v["voice_id"] for v in api_voices if v.get("voice_id")}
        merged = list(api_voices)
        for v in self.manual_voices:
            if v["voice_id"] not in seen_ids:
                merged.append(dict(v))
                seen_ids.add(v["voice_id"])

        if not merged and api_error:
            raise api_error

        with self._cache_lock:
            self._voices_cache = merged
            self._voices_cache_ts = now

        return list(merged)

    def set_voice(self, voice_id: str) -> None:
        """Меняет voice_id по умолчанию для последующих synthesize/speak."""
        if voice_id:
            self.voice_id = voice_id

    # ── Synthesis ───────────────────────────────────────────────────────────

    def _resolve_voice(self, override: str | None) -> str:
        voice = (override or self.voice_id or "").strip()
        if not voice:
            raise ElevenLabsError(
                "Не задан voice_id ElevenLabs. Укажите ELEVENLABS_DEFAULT_VOICE "
                "в .env или передайте voice_override в synthesize()."
            )
        return voice

    def synthesize(
        self,
        text: str,
        output_path: Path,
        voice_override: str | None = None,
    ) -> Path:
        """
        Запрашивает у ElevenLabs MP3, при возможности конвертирует в WAV.
        Если pydub недоступен, возвращает MP3 (плеер OS его проигрывает).
        """
        voice = self._resolve_voice(voice_override)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        body = {
            "text": text,
            "model_id": self.model_id,
            "voice_settings": dict(self.voice_settings),
        }
        path = f"/v1/text-to-speech/{voice}?output_format={self.output_format}"
        response = self._request_json(
            "POST",
            path,
            headers=self._headers(accept_audio=True),
            json=body,
        )

        mp3_path = output_path.with_suffix(".mp3")
        with open(mp3_path, "wb") as fp:
            fp.write(response.content)

        # Пытаемся конвертировать в WAV для единообразия с Silero/gTTS.
        try:
            from pydub import AudioSegment

            audio = AudioSegment.from_mp3(str(mp3_path))
            audio.export(str(output_path), format="wav")
            mp3_path.unlink(missing_ok=True)
        except ImportError:
            import shutil

            shutil.move(str(mp3_path), str(output_path))

        logger.info(
            "ElevenLabs аудио сохранено: %s (voice=%s, model=%s)",
            output_path,
            voice,
            self.model_id,
        )
        return output_path

    def speak(self, text: str, speed: float = 1.0) -> None:
        """Синтезирует и воспроизводит текст."""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            self.synthesize(text, tmp_path)
            _play_wav(tmp_path, speed=speed)
        finally:
            try:
                tmp_path.unlink()
            except OSError:
                pass


class FallbackTTSEngine(BaseTTSEngine):
    """
    Обёртка с автоматическим fallback: primary → secondary.

    Используется так:
        primary  = ElevenLabsTTSEngine(...)
        secondary = SileroTTSEngine(...)
        safe = FallbackTTSEngine(primary, secondary)
        safe.speak("Размен пошёл!")

    Если primary бросил ElevenLabsError (или любое исключение), вызов
    повторяется через secondary. Имя последнего сработавшего провайдера
    хранится в last_used и доступно UI через atribute-доступ.

    Метод list_voices возвращает голоса первичного движка; при его недоступности —
    голоса вторичного, чтобы UI не оставался пустым.
    """

    def __init__(self, primary: BaseTTSEngine, secondary: BaseTTSEngine):
        self.primary = primary
        self.secondary = secondary
        self.last_used: str = type(primary).__name__
        self.last_error: str | None = None
        self._secondary_warmed = False

    def _try_primary(self, attr: str, *args, **kwargs):
        try:
            result = getattr(self.primary, attr)(*args, **kwargs)
            self.last_used = type(self.primary).__name__
            self.last_error = None
            return result
        except Exception as exc:  # noqa: BLE001 — нам нужно ловить всё
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "TTS primary (%s) упал на %s: %s. Переключаюсь на fallback (%s).",
                type(self.primary).__name__,
                attr,
                exc,
                type(self.secondary).__name__,
            )
            result = getattr(self.secondary, attr)(*args, **kwargs)
            self.last_used = type(self.secondary).__name__
            return result

    def synthesize(self, text: str, output_path: Path, **kwargs) -> Path:
        return self._try_primary("synthesize", text, output_path, **kwargs)

    def speak(self, text: str, speed: float = 1.0) -> None:
        self._try_primary("speak", text, speed=speed)

    def list_voices(self) -> list[dict]:
        try:
            voices = self.primary.list_voices()
            if voices:
                self.last_error = None
                return voices
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("list_voices у primary упал: %s", exc)
        return self.secondary.list_voices()

    def set_voice(self, voice_id: str) -> None:
        # Передаём в оба, чтобы при fallback голос Silero тоже подменился,
        # если voice_id оказался валидным для него.
        try:
            self.primary.set_voice(voice_id)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.secondary.set_voice(voice_id)
        except Exception:  # noqa: BLE001
            pass

    def update_voice_settings(self, overrides: dict) -> dict:
        """Прокидывает обновление voice_settings в primary, если поддерживается."""
        result: dict = {}
        try:
            method = getattr(self.primary, "update_voice_settings", None)
            if callable(method):
                result = method(overrides) or {}
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("update_voice_settings у primary упал: %s", exc)
        return result


def _play_wav(path: Path, speed: float = 1.0) -> None:
    """
    Воспроизводит аудиофайл (WAV/MP3).

    Пробуем несколько способов в порядке приоритета:
    1. pygame.mixer — кроссплатформенный, надёжный
    2. sounddevice + soundfile — лёгкий, без зависимостей от SDL
    3. subprocess (afplay на macOS, aplay на Linux) — fallback
    """
    speed = max(0.75, min(float(speed or 1.0), 1.6))

    # Способ 1: sounddevice + soundfile. Он позволяет ускорять live-реплики
    # без пересинтеза: воспроизводим тот же WAV с повышенной частотой.
    try:
        import sounddevice as sd
        import soundfile as sf
        data, samplerate = sf.read(str(path))
        play_rate = max(8000, int(round(samplerate * speed)))
        sd.play(data, play_rate)
        sd.wait()
        return
    except (ImportError, Exception):
        pass

    # Способ 2: pygame
    try:
        import pygame
        if not pygame.mixer.get_init():
            pygame.mixer.init()
        pygame.mixer.music.load(str(path))
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.1)
        return
    except (ImportError, Exception):
        pass

    # Способ 3: системная команда (macOS / Linux). Важно: используем Popen,
    # чтобы срочные игровые события могли прервать фоновую реплику.
    import platform

    system = platform.system()
    try:
        if system == "Darwin":
            cmd = ["afplay", str(path)]
        elif system == "Linux":
            cmd = ["aplay", str(path)]
        else:
            logger.warning("Не удалось воспроизвести аудио: нет подходящего плеера")
            return

        global _playback_process
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with _playback_process_lock:
            _playback_process = proc
        proc.wait()
        with _playback_process_lock:
            if _playback_process is proc:
                _playback_process = None
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        logger.warning("Ошибка воспроизведения: %s", e)
    finally:
        with _playback_process_lock:
            proc = _playback_process
            if proc is not None and proc.poll() is not None:
                _playback_process = None


def _stop_playback() -> None:
    """Best-effort остановка текущего аудио для срочных live-комментариев."""
    global _playback_process
    with _playback_process_lock:
        proc = _playback_process
        _playback_process = None
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=0.3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    try:
        import pygame
        if pygame.mixer.get_init():
            pygame.mixer.music.stop()
    except Exception:
        pass

    try:
        import sounddevice as sd
        sd.stop()
    except Exception:
        pass


def create_tts_engine(provider: str = "silero", **kwargs) -> BaseTTSEngine:
    """
    Фабрика: создаёт TTS-движок по имени провайдера.

    provider: "silero", "gtts" или "elevenlabs"
    **kwargs:
        Для silero     — speaker (str), sample_rate (int)
        Для gtts       — lang (str)
        Для elevenlabs — api_key (str), voice_id (str), model_id (str),
                         base_url (str), timeout (float)
    """
    provider = provider.strip().lower()

    if provider == "silero":
        speaker_alias = kwargs.get("voice_id") or kwargs.get("speaker") or "aidar"
        return SileroTTSEngine(
            speaker=speaker_alias,
            sample_rate=kwargs.get("sample_rate", 48000),
        )
    elif provider == "gtts":
        return GTTSEngine(lang=kwargs.get("lang", "ru"))
    elif provider == "elevenlabs":
        # Импорт здесь, чтобы не падать при отсутствии httpx у пользователя,
        # который никогда не использует ElevenLabs.
        from config.settings import (  # локальный импорт — избегаем циклов
            ELEVENLABS_API_KEY,
            ELEVENLABS_BASE_URL,
            ELEVENLABS_DEFAULT_VOICE,
            ELEVENLABS_MODEL,
            ELEVENLABS_TIMEOUT_SEC,
            ELEVENLABS_VOICES,
        )

        return ElevenLabsTTSEngine(
            api_key=kwargs.get("api_key") or ELEVENLABS_API_KEY,
            voice_id=kwargs.get("voice_id") or ELEVENLABS_DEFAULT_VOICE,
            model_id=kwargs.get("model_id") or ELEVENLABS_MODEL,
            base_url=kwargs.get("base_url") or ELEVENLABS_BASE_URL,
            timeout=float(kwargs.get("timeout") or ELEVENLABS_TIMEOUT_SEC),
            voice_settings=kwargs.get("voice_settings"),
            manual_voices=kwargs.get("manual_voices") or ELEVENLABS_VOICES,
        )
    else:
        raise ValueError(
            f"Неизвестный TTS-провайдер: {provider!r}. "
            f"Доступные: 'silero', 'gtts', 'elevenlabs'"
        )


def create_tts_engine_with_fallback(
    provider: str,
    fallback_provider: str = "silero",
    **kwargs,
) -> BaseTTSEngine:
    """
    Создаёт TTS-движок с автоматическим fallback на secondary-провайдера.

    Используется в realtime_lab: если primary == fallback, возвращается
    обычный движок без обёртки (защита от двойного использования).

    Пример:
        engine = create_tts_engine_with_fallback("elevenlabs", "silero")
        engine.speak("...")  # при сбое ElevenLabs незаметно перейдёт на Silero
    """
    primary = create_tts_engine(provider, **kwargs)
    if provider.strip().lower() == fallback_provider.strip().lower():
        return primary
    # Для fallback берём базовые значения по умолчанию (не передаём voice_id
    # primary-провайдера, он там бессмысленен).
    secondary = create_tts_engine(fallback_provider)
    return FallbackTTSEngine(primary, secondary)
