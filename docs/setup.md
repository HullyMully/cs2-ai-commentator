# Setup Guide

[🇬🇧 English](../README.md) | [🇷🇺 Русский](../README.ru.md)

This guide describes a local development setup for the public portfolio version of CS2 AI Commentator.

## Requirements

- Python 3.10 or newer.
- macOS, Linux, or Windows with Python and pip available.
- Local CS2 footage or a running CS2 window for realtime testing.
- Local YOLO weights if you want to run the CV detector.
- Optional API access for LLM commentary generation.
- Optional TTS provider credentials if you use a cloud voice provider.

## Install Dependencies

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the virtual environment with:

```powershell
.\venv\Scripts\activate
```

## Configure Environment

```bash
cp .env.example .env
```

Fill only the values you need. For offline or strict demo-safe runs, leave `DEEPSEEK_API_KEY` empty and use template commentary.

Common settings:

- `TTS_PROVIDER=silero` for local speech synthesis.
- `TTS_PROVIDER=gtts` for Google Translate TTS.
- `TTS_PROVIDER=elevenlabs` for optional cloud TTS.
- `COMMENT_COOLDOWN=5.0` to avoid overly frequent commentary.
- `CAPTURE_INTERVAL=0.5` for a lightweight realtime loop.

## Prepare Model Weights

Create a local `models/` directory and place weights there:

```text
models/best.pt
```

Weights are ignored by git. The public repository does not ship trained weights.

## Run Backend

```bash
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
```

Health check:

```text
http://127.0.0.1:8000/health
```

API docs:

```text
http://127.0.0.1:8000/docs
```

## Run Realtime Lab

Recommended demo-safe mode:

```bash
./run_demo_safe.sh
```

General lab mode:

```bash
./run_realtime_lab.sh
```

Open:

```text
http://127.0.0.1:7860
```

Depending on the operating system, screen capture may require additional permissions.

## Troubleshooting

- If the detector cannot find weights, check that `models/best.pt` exists locally.
- If LLM generation fails, verify `.env`, provider URL, API key, and network access.
- If TTS is silent, switch to `TTS_PROVIDER=silero` or verify the selected provider credentials.
- If screen capture is blank, grant screen-recording permissions and restart the app.
- If event quality is poor, test with higher-resolution footage and a stable HUD layout.
