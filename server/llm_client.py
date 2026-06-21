"""
LLM-клиент для DeepSeek API с поддержкой стриминга и кеширования.

DeepSeek API совместим с OpenAI: POST /v1/chat/completions.
TTFT (время до первого токена) ~2-3 сек из-за сетевой задержки.

Компенсация задержки:
1. Стриминг — отдаём первое предложение для TTS, пока LLM дописывает второе.
2. Кеш — повторные одинаковые запросы возвращаются мгновенно.
3. Connection pooling — переиспользуем HTTP-соединение.

Использование:
    client = LLMClient()
    text = client.generate(system_prompt, user_prompt)

    # Стриминг по предложениям (для TTS):
    for sentence in client.stream_sentences(system, user):
        tts.speak_async(sentence)
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from typing import Generator

import httpx

import sys
from pathlib import Path
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.settings import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
)

logger = logging.getLogger("llm-client")


class LLMClient:
    """
    DeepSeek LLM-клиент с кешем, стримингом и connection pooling.

    TTFT ~2-3 сек (сетевая задержка до серверов DeepSeek).
    В Realtime Lab вызов выполняется в отдельном executor-потоке, поэтому
    основной цикл захвата и детекции не блокируется.
    """

    def __init__(
        self,
        max_tokens: int = LLM_MAX_TOKENS,
        temperature: float = LLM_TEMPERATURE,
        cache_size: int = 50,
    ):
        self.base_url = DEEPSEEK_BASE_URL
        self.model = DEEPSEEK_MODEL
        self.api_key = DEEPSEEK_API_KEY
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.provider = "deepseek"

        # LRU-кеш: одинаковые запросы не отправляются повторно
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._cache_size = cache_size
        self._cache_lock = threading.Lock()

        # Persistent HTTP client (connection pooling)
        self._client: httpx.Client | None = None

        logger.info("LLM: model=%s, max_tokens=%d, temperature=%.1f",
                     self.model, self.max_tokens, self.temperature)

    def _ensure_client(self):
        """Ленивая инициализация HTTP-клиента с keep-alive."""
        if self._client is None:
            self._client = httpx.Client(
                timeout=httpx.Timeout(6.0, connect=2.0),
                limits=httpx.Limits(max_keepalive_connections=5),
                follow_redirects=True,
            )

    def _cache_key(self, system: str, user: str) -> str:
        content = f"{system}|||{user}"
        return hashlib.md5(content.encode(), usedforsecurity=False).hexdigest()

    def _check_cache(self, system: str, user: str) -> str | None:
        key = self._cache_key(system, user)
        with self._cache_lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        return None

    def _put_cache(self, system: str, user: str, response: str):
        if self._cache_size <= 0:
            return
        key = self._cache_key(system, user)
        with self._cache_lock:
            self._cache[key] = response
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

    def _make_payload(self, system: str, user: str, stream: bool) -> dict:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": stream,
            # stop=["\n\n"] — DeepSeek любит уходить в новые абзацы и тратить токены
            # на "пояснения". С этим стопом он завершает мысль на первом параграфе.
            "stop": ["\n\n"],
            # frequency_penalty 0.5 — мягко штрафует повтор слов внутри ответа.
            # Помогает против "Тактическая пауза. Тактическая пауза." и подобного.
            "frequency_penalty": 0.5,
            # presence_penalty 0.3 — слегка стимулирует новые слова между запросами.
            "presence_penalty": 0.3,
        }

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def generate(self, system: str, user: str) -> str:
        """
        Генерация без стриминга — ждёт полный ответ.
        Используется для пре-генерации в фоновом потоке.
        """
        cached = self._check_cache(system, user)
        if cached:
            return cached

        self._ensure_client()
        url = f"{self.base_url}/chat/completions"

        t0 = time.monotonic()
        resp = self._client.post(url, json=self._make_payload(system, user, False),
                                  headers=self._headers())
        resp.raise_for_status()
        elapsed = (time.monotonic() - t0) * 1000

        data = resp.json()
        text = data["choices"][0]["message"]["content"].strip()
        logger.info("Ответ (%.0f мс): %s", elapsed, text[:80])

        self._put_cache(system, user, text)
        return text

    def stream_tokens(self, system: str, user: str) -> Generator[str, None, None]:
        """Streaming: yield-ит токены по одному. TTFT — ключевая метрика."""
        self._ensure_client()
        url = f"{self.base_url}/chat/completions"

        t0 = time.monotonic()
        first_token = True

        with self._client.stream("POST", url,
                                  json=self._make_payload(system, user, True),
                                  headers=self._headers()) as resp:
            resp.raise_for_status()

            for line in resp.iter_lines():
                if not line.startswith("data: "):
                    continue

                data_str = line[6:]
                if data_str.strip() == "[DONE]":
                    break

                try:
                    chunk = json.loads(data_str)
                    delta = chunk["choices"][0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        if first_token:
                            ttft = (time.monotonic() - t0) * 1000
                            logger.info("TTFT: %.0f мс", ttft)
                            first_token = False
                        yield content
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue

        total = (time.monotonic() - t0) * 1000
        logger.info("Стриминг завершён: %.0f мс", total)

    def stream_sentences(self, system: str, user: str) -> Generator[str, None, None]:
        """
        Streaming по предложениям — оптимально для TTS.
        Каждое готовое предложение сразу отдаётся на озвучку.
        """
        buffer = ""
        full_text = ""

        for token in self.stream_tokens(system, user):
            buffer += token
            full_text += token

            # Ищем конец предложения
            for ender in ("!", "?", "...", "."):
                idx = buffer.rfind(ender)
                if idx >= 0 and idx < len(buffer) - 1:
                    sentence = buffer[:idx + len(ender)].strip()
                    buffer = buffer[idx + len(ender):]
                    if sentence:
                        yield sentence
                    break

        if buffer.strip():
            yield buffer.strip()

        self._put_cache(system, user, full_text.strip())

    def close(self):
        if self._client:
            self._client.close()
            self._client = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
