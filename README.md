[🇬🇧 English](README.md) | [🇷🇺 Русский](README.ru.md)

# CS2 AI Commentator

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Status](https://img.shields.io/badge/status-prototype-orange)](#limitations)

Real-time Counter-Strike 2 commentary prototype using computer vision, event detection, FastAPI, LLM-based text generation, and text-to-speech output.

The project explores how a local video-analysis pipeline can turn gameplay signals into short spoken commentary. It is designed as a public portfolio release: the repository contains source code, documentation, and configuration templates, but does not include private videos, API keys, datasets, or model weights.

## Problem Statement

Esports broadcasts depend on fast situational awareness: commentators need to notice kills, utility, team pressure, round state, and momentum almost instantly. This prototype investigates whether a software pipeline can detect a limited set of CS2 events from a live screen or video source, convert them into structured JSON, and generate concise commentary with controlled latency.

The focus is not to replace human commentators. The goal is to demonstrate an end-to-end engineering prototype that connects computer vision, event filtering, backend APIs, language generation, and speech synthesis.

## Features

- Video or screen input for CS2 gameplay analysis.
- YOLOv8n-based object detection for selected in-game entities.
- ByteTrack object tracking for more stable player/object continuity.
- HUD, minimap, and killfeed-oriented event extraction experiments.
- Event JSON layer for structured communication between detection and commentary services.
- FastAPI backend for commentary generation requests.
- Template-based demo-safe mode and optional LLM-based generation.
- TTS output through local or cloud providers, depending on configuration.
- Realtime Lab scripts for local demonstrations and evaluation sessions.
- Bilingual public documentation.

## Architecture Overview

```text
screen/video input
  -> frame capture and preprocessing
  -> CV detection with YOLOv8n
  -> object tracking with ByteTrack
  -> HUD / killfeed / event detection
  -> structured event JSON
  -> FastAPI commentary service
  -> template or LLM commentary generation
  -> TTS synthesis
  -> spoken commentary + session logs
```

See [docs/architecture.md](docs/architecture.md) for a more detailed pipeline description.

## Tech Stack

- Python 3.10+
- FastAPI and Uvicorn
- OpenCV
- Ultralytics YOLOv8n
- ByteTrack
- NumPy
- mss for screen capture
- Pydantic
- httpx
- python-dotenv
- Silero TTS / gTTS / optional cloud TTS provider
- Optional OpenAI-compatible LLM API provider

## Installation

Clone the repository:

```bash
git clone https://github.com/HullyMully/cs2-ai-commentator.git
cd cs2-ai-commentator
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Prepare local model weights separately:

```text
models/best.pt
```

Model weights are intentionally not committed to this repository. Use your own trained YOLOv8n weights or adapt the detector configuration to a publicly available model.

## Configuration

Copy the example environment file:

```bash
cp .env.example .env
```

Edit `.env` for your local setup. The most important variables are:

- `DEEPSEEK_API_KEY` for optional LLM commentary generation.
- `DEEPSEEK_BASE_URL` and `DEEPSEEK_MODEL` for an OpenAI-compatible chat completions endpoint.
- `TTS_PROVIDER` to select `silero`, `gtts`, or `elevenlabs`.
- `ELEVENLABS_API_KEY` and voice settings if cloud TTS is used.
- `SERVER_HOST` and `SERVER_PORT` for the FastAPI service.
- `CAPTURE_INTERVAL`, `FRAME_BUFFER_SIZE`, and `COMMENT_COOLDOWN` for realtime behavior.

The `.env` file is ignored by git and must stay local.

## Running Locally

Start the FastAPI backend:

```bash
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
```

Run the recommended demo-safe Realtime Lab mode:

```bash
./run_demo_safe.sh
```

Open the local interface:

```text
http://127.0.0.1:7860
```

For a less restricted local lab mode:

```bash
./run_realtime_lab.sh
```

The demo mode may require local video sources, screen-capture permissions, model weights, and manual UI setup.

## Project Structure

```text
client/                 Realtime capture, detection, tracking, HUD parsing, TTS
config/                 Environment-based project settings
data/maps/              Public map zone examples and map reference assets
docs/                   Setup, architecture, limitations, roadmap, screenshots notes
server/                 FastAPI commentary backend and prompt construction
tools/                  Realtime Lab, evaluation, and local test utilities
.env.example            Safe configuration template
.gitignore              Rules for secrets, generated files, media, and weights
requirements.txt        Python dependencies
run_demo_safe.sh        Recommended local demo-safe launcher
run_realtime_lab.sh     Realtime Lab launcher
```

Ignored local-only paths include `.env`, `venv/`, generated logs, demo recordings, database files, screenshots, and model weights.

## Screenshots And Demo

The current public screenshots show the Realtime Lab interface, event review flow, detector evidence, CV overlays, and LLM/TTS settings.

| Realtime Lab overview | Comment review moment |
| --- | --- |
| ![Realtime Lab overview](docs/screenshots/01-realtime-lab-overview.png) | ![Comment review moment](docs/screenshots/02-comment-review-moment.png) |

| Detection evidence | CV overlay |
| --- | --- |
| ![Detection evidence frame](docs/screenshots/03-detection-evidence-frame.png) | ![CV overlay with killfeed and minimap ROI](docs/screenshots/04-cv-overlay-killfeed.jpg) |

| LLM and TTS settings |
| --- |
| ![LLM and TTS settings](docs/screenshots/05-llm-tts-settings.png) |

See [docs/screenshots/README.md](docs/screenshots/README.md) for the screenshot catalog.

Demo video and private gameplay recordings are not included in this public repository.

## Privacy Note

This repository does not include private gameplay videos, real user data, API keys, database dumps, or large model weights. Runtime configuration must be supplied through a local `.env` file.

When LLM mode is enabled, the intended data flow is to send compact structured event JSON rather than raw frames. Review your provider configuration and logs before running the system with sensitive gameplay footage.

## Limitations

- This is a prototype, not a production broadcast system.
- Detection quality depends on video quality, resolution, HUD layout, and map visibility.
- Some HUD and killfeed events are experimental.
- The system is not a replacement for professional commentators.
- Demo mode may require manual setup.

See [docs/limitations.md](docs/limitations.md) for details.

## Roadmap

- Improve dataset quality and coverage.
- Improve event confidence scoring.
- Support more maps and HUD layouts.
- Add automated tests.
- Improve deployment flow.
- Add public demo video and screenshots.

See [docs/roadmap.md](docs/roadmap.md) for the full roadmap.

## Contact / Author

Author: [HullyMully](https://github.com/HullyMully)

Repository: [github.com/HullyMully/cs2-ai-commentator](https://github.com/HullyMully/cs2-ai-commentator)
