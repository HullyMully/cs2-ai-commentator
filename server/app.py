"""
FastAPI-сервер: принимает JSON с игровыми событиями, генерирует комментарий через DeepSeek.

Эндпоинты:
  POST /commentary  — основной: принимает события + сцену → возвращает текст комментария.
  GET  /health      — проверка работоспособности сервера.

Для новичка:
- FastAPI — фреймворк для создания веб-API на Python. Он автоматически генерирует
  документацию (http://localhost:8000/docs) и валидирует входные данные.
- Pydantic-модели (BaseModel) описывают, какой JSON ожидается на вход и на выход.
- httpx.AsyncClient — асинхронный HTTP-клиент для запросов к DeepSeek API.

Запуск:
  uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
или:
  python3 -m server.app
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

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
    SERVER_HOST,
    SERVER_PORT,
)
from server.prompt_builder import SYSTEM_PROMPT, build_commentary_prompt

# ── Логирование ──────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("commentary-server")

# ── FastAPI-приложение ────────────────────────────────────────────────────────
app = FastAPI(
    title="CS2 AI Commentator API",
    description="Принимает игровые события от клиента и возвращает текст комментария, "
    "сгенерированный через DeepSeek LLM.",
    version="1.0.0",
)


# ── Pydantic-модели (описание JSON) ──────────────────────────────────────────

class GameEvent(BaseModel):
    """Одно игровое событие из realtime-детектора."""
    timestamp: float = Field(..., description="Время события в секундах от начала")
    event_type: str = Field(..., description="Тип: engagement, player_disappeared, smoke_deployed и т.д.")
    details: dict = Field(default_factory=dict, description="Подробности события")


class SceneState(BaseModel):
    """Текущее агрегированное состояние сцены."""
    t_count: int = Field(default=0, description="Количество террористов в кадре")
    ct_count: int = Field(default=0, description="Количество контр-террористов")
    smoke_count: int = Field(default=0, description="Количество активных смоуков")
    molly_count: int = Field(default=0, description="Количество активных молотовов")


class CommentaryRequest(BaseModel):
    """Запрос на генерацию комментария."""
    events: list[GameEvent] = Field(..., description="Список новых событий")
    scene: Optional[SceneState] = Field(None, description="Текущее состояние сцены (опционально)")


class CommentaryResponse(BaseModel):
    """Ответ сервера с текстом комментария."""
    commentary: str = Field(..., description="Сгенерированный текст комментария")
    generation_time_ms: float = Field(..., description="Время генерации в миллисекундах")
    model: str = Field(..., description="Использованная модель LLM")


# ── Клиент для DeepSeek API ──────────────────────────────────────────────────

# Переиспользуемый HTTP-клиент с пулом keep-alive соединений и раздельными
# таймаутами. Раньше на КАЖДЫЙ запрос создавался новый клиент с общим таймаутом
# 30 с — при медленной генерации DeepSeek (до ~20 с и больше под нагрузкой) это
# приводило к таймаутам/обрывам и ошибкам «Не удалось подключиться» (502).
_http_client: Optional[httpx.AsyncClient] = None

# Сколько раз повторять запрос при ВРЕМЕННЫХ сбоях (таймаут, обрыв, 429, 5xx).
LLM_MAX_RETRIES = 3

# Статусы, которые имеет смысл повторить (временные). 401/402/403 (ключ/оплата)
# и прочие 4xx НЕ повторяем — это не временные ошибки.
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=90.0, write=10.0, pool=10.0),
            limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
        )
    return _http_client


async def call_llm(system: str, user: str) -> str:
    """
    Отправляет запрос к DeepSeek API и возвращает текст ответа.

    Совместим с OpenAI Chat Completions. Содержит повтор при временных сбоях
    (таймаут/обрыв соединения, 429, 5xx) с экспоненциальной паузой. Ошибки ключа
    (401/402/403) не повторяются и сразу возвращаются.
    """
    if not DEEPSEEK_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="DEEPSEEK_API_KEY не задан. Установите переменную окружения.",
        )

    url = f"{DEEPSEEK_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": LLM_MAX_TOKENS,
        "temperature": LLM_TEMPERATURE,
        "stream": False,
    }

    client = _get_http_client()
    last_err = "unknown"
    for attempt in range(1, LLM_MAX_RETRIES + 1):
        try:
            resp = await client.post(url, json=payload, headers=headers)
            if resp.status_code in _RETRYABLE_STATUS:
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                logger.warning("DeepSeek %s (попытка %d/%d)",
                               resp.status_code, attempt, LLM_MAX_RETRIES)
                if attempt < LLM_MAX_RETRIES:
                    await asyncio.sleep(min(2 ** attempt, 8))
                    continue
                raise HTTPException(status_code=502,
                                    detail=f"DeepSeek временно недоступен: {last_err}")
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except httpx.HTTPStatusError as e:
            # 4xx (кроме 429): ключ/оплата/запрос — повторять бессмысленно.
            code = e.response.status_code
            body = e.response.text[:300]
            logger.error("DeepSeek HTTP %s — %s", code, body)
            hint = " (проверьте ключ/баланс)" if code in (401, 402, 403) else ""
            raise HTTPException(status_code=502,
                                detail=f"DeepSeek вернул {code}{hint}: {body[:160]}")
        except (KeyError, IndexError):
            logger.error("Unexpected DeepSeek response")
            raise HTTPException(status_code=502,
                                detail="Неожиданный формат ответа DeepSeek API")
        except httpx.RequestError as e:
            # Таймаут/обрыв соединения — ВРЕМЕННО, повторяем.
            last_err = f"{type(e).__name__}: {e!r}"
            logger.warning("DeepSeek connect fail (попытка %d/%d): %s",
                           attempt, LLM_MAX_RETRIES, last_err)
            if attempt < LLM_MAX_RETRIES:
                await asyncio.sleep(min(2 ** attempt, 8))
                continue

    raise HTTPException(
        status_code=502,
        detail=f"Не удалось подключиться к DeepSeek API после {LLM_MAX_RETRIES} попыток: {last_err}",
    )


# ── Эндпоинты ────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Проверка: сервер жив, ключ задан?"""
    return {
        "status": "ok",
        "provider": "deepseek",
        "api_key_set": bool(DEEPSEEK_API_KEY),
        "model": DEEPSEEK_MODEL,
    }


@app.post("/commentary", response_model=CommentaryResponse)
async def generate_commentary(req: CommentaryRequest):
    """
    Основной эндпоинт: принимает события и сцену, возвращает текст комментария.

    Realtime-клиент отправляет сюда JSON, когда детектор находит новые события.
    Сервер формирует промпт, обращается к DeepSeek и возвращает готовый текст
    для озвучки через TTS.
    """
    events_dicts = [ev.model_dump() for ev in req.events]
    scene_dict = req.scene.model_dump() if req.scene else None

    user_prompt = build_commentary_prompt(events_dicts, scene_dict)
    logger.info("Промпт для LLM (%d символов)", len(user_prompt))

    t0 = time.monotonic()
    commentary = await call_llm(SYSTEM_PROMPT, user_prompt)
    elapsed_ms = (time.monotonic() - t0) * 1000

    logger.info("Комментарий (%.0f ms): %s", elapsed_ms, commentary[:200])

    return CommentaryResponse(
        commentary=commentary,
        generation_time_ms=round(elapsed_ms, 1),
        model=DEEPSEEK_MODEL,
    )


# ── Запуск напрямую ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "server.app:app",
        host=SERVER_HOST,
        port=SERVER_PORT,
        reload=True,
        log_level="info",
    )
