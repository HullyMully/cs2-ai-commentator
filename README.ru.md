[🇬🇧 English](README.md) | [🇷🇺 Русский](README.ru.md)

# CS2 AI Commentator

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Status](https://img.shields.io/badge/status-prototype-orange)](#ограничения)

Прототип системы автоматического комментирования матчей Counter-Strike 2 в реальном времени. Проект объединяет компьютерное зрение, детекцию игровых событий, FastAPI backend, генерацию коротких комментариев через LLM и TTS-озвучку.

Цель репозитория - честная публичная portfolio-версия проекта. В репозитории есть исходный код, документация и шаблоны конфигурации, но нет приватных видео, API-ключей, датасетов, реальных пользовательских данных и больших весов моделей.

## Постановка Задачи

Киберспортивный комментарий требует быстрого понимания ситуации: нужно вовремя замечать убийства, использование гранат, давление команды, состояние раунда и изменение темпа игры. Этот прототип проверяет, можно ли построить программный pipeline, который получает видеопоток CS2, выделяет ограниченный набор событий, переводит их в структурированный JSON и формирует короткий голосовой комментарий с приемлемой задержкой.

Проект не предназначен для замены профессиональных комментаторов. Его задача - показать инженерный прототип полного цикла: от обработки кадров и событийного слоя до backend API, генерации текста и синтеза речи.

## Возможности

- Анализ CS2 через видеофайл или захват экрана.
- Детекция выбранных игровых сущностей через YOLOv8n.
- Трекинг объектов через ByteTrack для более стабильной истории игроков и объектов.
- Экспериментальное извлечение событий из HUD, миникарты и killfeed.
- Слой структурированных событий в формате JSON.
- FastAPI backend для запросов на генерацию комментариев.
- Demo-safe режим на шаблонах и опциональная генерация через LLM.
- TTS-озвучка через локальный или облачный провайдер.
- Realtime Lab скрипты для локальной демонстрации и анализа сессий.
- Полноценная документация на английском и русском языках.

## Обзор Архитектуры

```text
экран или видео CS2
  -> захват и предварительная обработка кадров
  -> CV-детекция через YOLOv8n
  -> трекинг объектов через ByteTrack
  -> детекция HUD / killfeed / игровых событий
  -> структурированный event JSON
  -> FastAPI сервис комментариев
  -> генерация комментария через шаблоны или LLM
  -> TTS-синтез
  -> голосовой комментарий + логи сессии
```

Подробное описание pipeline находится в [docs/architecture.md](docs/architecture.md).

## Технологический Стек

- Python 3.10+
- FastAPI и Uvicorn
- OpenCV
- Ultralytics YOLOv8n
- ByteTrack
- NumPy
- mss для захвата экрана
- Pydantic
- httpx
- python-dotenv
- Silero TTS / gTTS / опциональный облачный TTS-провайдер
- Опциональный OpenAI-compatible LLM API provider

## Установка

Склонируйте репозиторий:

```bash
git clone https://github.com/HullyMully/cs2-ai-commentator.git
cd cs2-ai-commentator
```

Создайте и активируйте виртуальное окружение:

```bash
python3 -m venv venv
source venv/bin/activate
```

Установите зависимости:

```bash
pip install -r requirements.txt
```

Подготовьте локальные веса модели отдельно:

```text
models/best.pt
```

Веса моделей намеренно не добавляются в репозиторий. Используйте собственные обученные веса YOLOv8n или адаптируйте конфигурацию детектора под публично доступную модель.

## Конфигурация

Скопируйте пример окружения:

```bash
cp .env.example .env
```

Отредактируйте `.env` под локальный запуск. Самые важные переменные:

- `DEEPSEEK_API_KEY` для опциональной генерации комментариев через LLM.
- `DEEPSEEK_BASE_URL` и `DEEPSEEK_MODEL` для OpenAI-compatible chat completions endpoint.
- `TTS_PROVIDER` для выбора `silero`, `gtts` или `elevenlabs`.
- `ELEVENLABS_API_KEY` и настройки голоса, если используется облачный TTS.
- `SERVER_HOST` и `SERVER_PORT` для FastAPI сервиса.
- `CAPTURE_INTERVAL`, `FRAME_BUFFER_SIZE` и `COMMENT_COOLDOWN` для realtime-поведения.

Файл `.env` игнорируется git и должен оставаться только локально.

## Локальный Запуск

Запуск FastAPI backend:

```bash
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
```

Рекомендуемый demo-safe режим Realtime Lab:

```bash
./run_demo_safe.sh
```

Локальный интерфейс:

```text
http://127.0.0.1:7860
```

Менее строгий режим Realtime Lab:

```bash
./run_realtime_lab.sh
```

Demo mode может требовать локальный видеоисточник, права на захват экрана, веса модели и ручную настройку параметров в UI.

## Структура Проекта

```text
client/                 Захват, детекция, трекинг, HUD parsing, TTS
config/                 Настройки проекта через переменные окружения
data/maps/              Публичные примеры зон карт и reference assets
docs/                   Setup, architecture, limitations, roadmap, screenshots notes
server/                 FastAPI backend и построение prompts
tools/                  Realtime Lab, evaluation и локальные test utilities
.env.example            Безопасный шаблон конфигурации
.gitignore              Правила для секретов, generated files, media и weights
requirements.txt        Python-зависимости
run_demo_safe.sh        Рекомендуемый demo-safe launcher
run_realtime_lab.sh     Launcher для Realtime Lab
```

Локальные пути, которые не должны попадать в git: `.env`, `venv/`, generated logs, demo recordings, database files, screenshots и model weights.

## Скриншоты И Демо

Текущие публичные скриншоты показывают интерфейс Realtime Lab, поток оценки событий, evidence-кадр детектора, CV overlays и настройки LLM/TTS.

| Обзор Realtime Lab | Оценка момента |
| --- | --- |
| ![Обзор Realtime Lab](docs/screenshots/01-realtime-lab-overview.png) | ![Оценка момента](docs/screenshots/02-comment-review-moment.png) |

| Evidence-кадр детектора | CV overlay |
| --- | --- |
| ![Evidence-кадр детектора](docs/screenshots/03-detection-evidence-frame.png) | ![CV overlay с killfeed и minimap ROI](docs/screenshots/04-cv-overlay-killfeed.jpg) |

| Настройки LLM и TTS |
| --- |
| ![Настройки LLM и TTS](docs/screenshots/05-llm-tts-settings.png) |

Каталог скриншотов находится в [docs/screenshots/README.md](docs/screenshots/README.md).

Demo video и приватные записи матчей не включены в публичный репозиторий.

## Приватность

В репозитории нет приватных gameplay-видео, реальных пользовательских данных, API-ключей, database dumps и больших весов моделей. Runtime-конфигурация должна задаваться через локальный `.env`.

При включённом LLM-режиме предполагаемый поток данных - компактный структурированный event JSON, а не raw frames. Перед использованием с чувствительными записями проверьте настройки провайдера и логи.

## Ограничения

- Это прототип, а не production broadcast system.
- Качество детекции зависит от качества видео, разрешения, HUD layout и видимости карты.
- Часть HUD и killfeed events остаётся экспериментальной.
- Система не заменяет профессиональных комментаторов.
- Demo mode может требовать ручной настройки.

Подробнее см. [docs/limitations.md](docs/limitations.md).

## Roadmap

- Улучшить качество и покрытие dataset.
- Улучшить confidence scoring для событий.
- Поддержать больше карт и HUD layouts.
- Добавить automated tests.
- Улучшить deployment flow.
- Добавить публичное demo video и screenshots.

Полный roadmap находится в [docs/roadmap.md](docs/roadmap.md).

## Контакт / Автор

Автор: [HullyMully](https://github.com/HullyMully)

Репозиторий: [github.com/HullyMully/cs2-ai-commentator](https://github.com/HullyMully/cs2-ai-commentator)
