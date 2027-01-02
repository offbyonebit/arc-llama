# Arc Llama documentation

Start with [Using Arc Llama](usage.md) to get running, or jump straight to
[Troubleshooting](troubleshooting.md) when something goes wrong.

## Getting started and troubleshooting

- [Using Arc Llama](usage.md) — quick start, updating `llama.cpp`, thinking models, login startup, long chats, context budgets, download folders, phone access, watchdog, and uninstalling
- [Troubleshooting](troubleshooting.md) — fixes organized by what you see on screen (install refused, no card found, slow, won't load, page won't open, out of space)
- [GPU setup](gpu-setup.md) — Linux `render`/`video` groups, Vulkan drivers, oneAPI 2026.2, SYCL JIT warm-up and AOT builds, ReBAR, and platform requirements
- [Upgrading and rolling back](upgrading.md) — config backups, safe upgrades, rollbacks, and checking older versions
- [Why not just use Ollama / vLLM?](comparison.md) — tradeoffs and when Arc Llama fits best

## Configuration and hardware

- [Configuration reference](configuration.md) — every `config.toml` section, `[models.recipe]` key, managed field, environment variable, update check, and `kv_class` table
- [Per-model runtimes](per-model-runtimes.md) — pinning a `llama-server`, oneAPI `setvars`, or environment override for one model
- [Compatibility contract](compatibility.md) — supported hosts, OpenAI/Ollama/Anthropic Messages APIs, and model capabilities
- [B-Line](b-line.md) — optional Linux Docker engine for 24 GB Battlemage cards, limits, removal, and reporting bugs

## Features and integrations

- [What you get](features.md) — overview of Arc Llama features
- [Frontends and upstreams](frontends-and-upstreams.md) — web UI, terminal UI, Open WebUI, LM Studio, app recipes, and upstream endpoints
- [Benchmark & autotune](benchmarks-and-autotune.md) — measuring speed, depth sweeps, and background tuning
- [Multi-GPU and speculative decoding](multi-gpu-and-speculative.md) — splitting models across cards, draft models, and MTP tuning
- [Container](container.md) — running Arc Llama in Docker
- [Security and remote access](security.md) — API keys, `--lan`, reverse proxies, CORS, and the agent command sandbox
- [Plugins](plugins.md) — extending Arc Llama with local plugins
- [Audio companion integration](integrations/audio-companion.md) — companion integration notes for audio
- [Vision companion integration](integrations/vision-companion.md) — companion integration notes for image generation

## Work (experimental)

- [Work overview](work-overview.md) — local project conversations, agents, undo, and command sandbox
- [Work details](work.md) — architecture and behavior of Work mode
- [Work harnesses](work-harnesses.md) — OpenCode and Hermes Agent integration details
- [Work documents](work-documents.md) — attaching Office and PDF documents in chat and Work

## Development and history

- [Architecture](architecture.md) — module map, browser layout, and refactor boundaries
- [Testing](testing.md) — running Python checks, linters, type checks, and browser tests
- [Release-candidate checklist](release-checklist.md) — automated and hardware validation checklist for releases
- `history/` — archived release plans, validation reports, and incident write-ups (kept out of the PyPI source package)
