# Limitations

[🇬🇧 English](../README.md) | [🇷🇺 Русский](../README.ru.md)

This repository is a public portfolio release of a prototype. It demonstrates an end-to-end idea, but it is not a production-ready esports broadcast system.

## Current Limitations

- **Prototype status.** The system is intended for experimentation, demonstration, and portfolio review.
- **Video quality matters.** Detection quality depends on resolution, compression, frame rate, lighting, HUD scale, and whether key UI elements are visible.
- **HUD layout sensitivity.** HUD, minimap, and killfeed parsing can break when the game layout, language, scaling, spectator mode, or stream overlay changes.
- **Experimental killfeed events.** Some killfeed and HUD-derived events are experimental and may be skipped or misclassified.
- **Model dependency.** The public repository does not include trained model weights. Local detector quality depends on the weights you provide.
- **Manual demo setup.** Demo mode may require manual source selection, local permissions, model placement, and UI tuning.
- **Not a professional commentator replacement.** The system can produce short generated lines, but it does not understand strategy, narrative context, or broadcast pacing like a human commentator.
- **Latency tradeoffs.** Higher quality detection, LLM generation, and cloud TTS can increase delay.
- **Limited map and layout coverage.** Current map-zone examples and HUD assumptions are limited.

## Recommended Usage

Use the prototype for local demos, experimentation, architecture review, and portfolio evaluation. For sensitive footage, review `.env`, logs, generated sessions, and provider settings before running LLM or cloud TTS modes.
