# What you get

- **Auto-discovery of GPUs *and models*.** `arc-llama init` finds your Intel
  card and walks the configured scan paths for `.gguf` files, registering
  every one with a sensible recipe, context length sized to your VRAM,
  KV-cache class inferred from GGUF metadata when available, with a filename fallback. You should never need
  `arc-llama add` for a GGUF that's already on disk.
- **Auto-discovery** of every Intel GPU on the host (`Alchemist`, `Battlemage`,
  Lunar Lake iGPU). The PCI table includes Pro B50, B60, B65 and B70 IDs and falls back
  to OpenCL device-name parsing for the rest.
- **Per-arch SYCL profiles** , env vars like `SYCL_CACHE_PERSISTENT=0` are
  applied automatically, and known-bad ones (e.g. `GGML_SYCL_DISABLE_OPT`,
  `SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS`) are stripped from the
  inherited shell environment.
- **Smart defaults** for `-ctx`, `--cache-type-k/v`, and `-ngl` based on the
  detected VRAM and the model's quantized tensor size. Fit is an estimate; runtime
  allocations or other GPU users can still prevent a load.
- **Model registry** in TOML at `$XDG_CONFIG_HOME/arc-llama/config.toml`,
  trivially editable.
- **One process per model**, swapped in/out by an internal router. Default
  policy is single-resident across all GPUs (good for thermals); flip it to
  multi-resident if you have headroom.
- **OpenAI-compatible API** at `http://127.0.0.1:11437/v1/...`. Plug it into
  Open WebUI, OpenCode, anything that speaks OpenAI.
- **Ollama-compatible API** at `http://127.0.0.1:11437/api/...`. Use
  `/api/tags`, `/api/chat`, and `/api/generate` with Ollama-compatible clients;
  see the [compatibility contract](compatibility.md) for the supported
  request and streaming behavior.
- **Plugin extension point** for adding routes and lifecycle integrations
  without modifying the inference core. Plugins are isolated at startup and
  are optional; see `examples/hello-plugin` for a minimal example.
- **A web UI** at `http://127.0.0.1:11437/`, included with the install.
  Chat, model management, Hugging Face discovery, and system status share one
  interface, with experimental Work agents on this branch. Model controls
  include load/stop, **inline ctx + KV-quant editing**, and GPU/VRAM information.
  Pure HTML/JS, no build step.
- **A terminal UI** (`arc-llama tui`) using Textual , same load/stop/edit
  controls, no browser needed. Optional install: `pipx install --force "arc-llama[tui]"`,
  `uv tool install --force "arc-llama[tui]"`, or (inside a venv) `pip install "arc-llama[tui]"`
  (with `pipx` or `uv`, include any other extras you already use, e.g. `arc-llama[tui,documents]`).
- **Background autotune.** Drop in a GGUF, use it once, and `arc-llama serve`
  measures a faster recipe in the next idle window — no manual `tune`. Sweeps
  abort at the next cancellation check if a real request arrives.
- **B-Line as a second engine** on Linux with a 24 GB Battlemage card, for Qwen4 35B and
  Muse Glimmer 1.5 30B, installed from the Discover page. See [B-Line](b-line.md).
- **No magic with your existing stack.** It uses your `llama-server` binary;
  you're never locked into a specific build.
