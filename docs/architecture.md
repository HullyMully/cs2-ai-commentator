# Architecture

[🇬🇧 English](../README.md) | [🇷🇺 Русский](../README.ru.md)

CS2 AI Commentator is built as a realtime pipeline that converts gameplay frames into structured events, then turns those events into short spoken commentary.

## Pipeline

```text
screen/video input
  -> CV detection
  -> object tracking
  -> event detection
  -> event JSON
  -> FastAPI
  -> commentary generation
  -> TTS
```

## Step By Step

1. **Screen or video input**

   The system can process frames from a local video source or from screen capture. The screen-capture path is intended for live CS2 windows, while video mode is useful for controlled demonstrations.

2. **CV detection**

   Frames are passed through a computer-vision detector. The prototype is designed around YOLOv8n weights trained or configured for selected CS2 visual entities such as players and utility.

3. **Object tracking**

   ByteTrack is used to keep object identities more stable across frames. Tracking helps reduce noisy frame-by-frame interpretation and gives the event layer more continuity.

4. **Event detection**

   The event layer combines detector output with experimental HUD, minimap, and killfeed parsing. It attempts to identify gameplay moments such as engagements, kills, utility usage, pressure changes, and round-related signals.

5. **Event JSON**

   Detected events are normalized into compact JSON objects. This creates a clean boundary between visual analysis and commentary generation. The commentary service does not need raw frames for normal operation.

6. **FastAPI backend**

   The backend accepts event JSON, builds a prompt or selects a template path, and returns commentary text. FastAPI also provides health checks and local API documentation.

7. **Commentary generation**

   In demo-safe mode, the system can use conservative templates to avoid unsupported claims. In LLM mode, structured events are sent to an OpenAI-compatible chat completions provider and converted into short broadcast-style lines.

8. **TTS**

   The final text is synthesized through the selected TTS provider. Local TTS is preferred for privacy and predictable demos, while cloud TTS can be configured for higher voice quality.

## Data Boundary

The intended external boundary is structured event JSON, not raw gameplay frames. Local recordings, screenshots, logs, and model weights are ignored by git and should be reviewed before sharing.

## Main Components

- `client/realtime_detector.py` handles realtime frame analysis and event extraction.
- `client/hud_parser.py` contains HUD and minimap parsing logic.
- `client/killfeed_detector.py` contains killfeed-oriented detection experiments.
- `client/incident_aggregator.py` groups low-level signals into stronger incidents.
- `client/demo_safe.py` contains conservative demo-safe commentary policy.
- `client/tts_engine.py` handles speech synthesis.
- `server/app.py` exposes the FastAPI commentary API.
- `server/prompt_builder.py` prepares commentary prompts and event summaries.
- `tools/realtime_lab.py` provides the local Realtime Lab interface.
