# Configuration reference

Models can select a [dedicated runtime and environment](per-model-runtimes.md)
from Model settings, TOML, or `arc-llama model-runtime`.

On Linux the config lives at `$XDG_CONFIG_HOME/arc-llama/config.toml` (usually
`~/.config/arc-llama/config.toml`). On Windows it lives at
`%APPDATA%\arc-llama\config.toml`.

```toml
version = 1

[server]
host = "127.0.0.1"
port = 11437
single_resident = true
check_updates = false   # true: check PyPI daily for a newer Arc Llama (see "Update check")
watchdog = true         # idle health checks; set false to disable automatic recovery

[paths]
llama_server = "/usr/local/bin/llama-server"   # Windows: "C:\\...\\llama-server.exe"
models_dir   = "~/.local/share/arc-llama/models" # Windows: "%LOCALAPPDATA%\\arc-llama\\models"
state_dir    = "~/.local/state/arc-llama"        # Windows: "%LOCALAPPDATA%\\arc-llama"

[tune]
auto         = true      # idle-time background sweeps
idle_seconds = 120

[[gpus]]
pci_slot   = "0000:03:00.0"   # use the slot printed by arc-llama gpus on either OS
sycl_index = 0
arch       = "battlemage"
backend    = "sycl"           # or "vulkan" for a Vulkan llama-server build
vram_mb    = 24480
enabled    = true
name       = "Arc Pro B60"

[[models]]
name             = "qwen3-7b"
display_name     = "Qwen 3 7B"
path             = "/home/me/models/qwen3-7b-q4_k_m.gguf"   # Windows: double backslashes or forward slashes
gpu_pci_slot     = "0000:03:00.0"
port             = 18080
kv_class         = "default"
aliases          = ["qwen3-7b-q4_k_m.gguf"]

[models.recipe]
ctx              = 32768
cache_type_k     = "q8_0"
cache_type_v     = "q8_0"
n_gpu_layers     = 999
parallel         = 1
extra_flags      = []

[[upstreams]]
name = "ollama"
url  = "http://127.0.0.1:11434"
```

## Top-level

| Setting | Default | What it does | When to change it |
| --- | --- | --- | --- |
| `version` | `1` | Config file schema version. | Leave at `1`; Arc Llama updates this during schema migrations. |

## `[server]`

| Setting | Default | What it does | When to change it |
| --- | --- | --- | --- |
| `host` | `"127.0.0.1"` | Address the HTTP API and web UI bind to. | Set to `"0.0.0.0"` (or use `arc-llama serve --lan`) when other devices on your network need access. |
| `port` | `11437` | TCP port for the OpenAI/Ollama/Anthropic API and web UI. | Change if another program already uses `11437`. |
| `single_resident` | `true` | Keeps at most one model loaded across all GPUs at a time. | Set to `false` only if you have enough VRAM for multiple concurrent models. |
| `watchdog` | `true` | Runs idle health checks and restarts stuck or exited local model backends. | Set to `false` if you want no background probes or automatic restarts. |
| `work_mode` | `false` | Enables the experimental Work agent UI and routes. | Set to `true` (or turn on in System settings) to opt into Work mode. |
| `admin_token` | auto-generated | Bearer token required for destructive `/admin` routes, `/v1/agent`, and remote saved-chat access. | Set explicitly (or via `ARC_LLAMA_ADMIN_TOKEN`) when running as a service or behind a proxy. |
| `switch_drain_seconds` | `30.0` | Seconds to wait for in-flight requests to finish before switching models (must be positive). | Raise if long generations are frequently rejected during model switches. |
| `switch_interrupt_policy` | `"reject_new"` | Action when `switch_drain_seconds` expires (`"reject_new"`, `"interrupt"`, or `"prefer_new_request"`). | Switch to `"interrupt"` or `"prefer_new_request"` if incoming requests should evict busy models. |
| `model_load_seconds` | `300.0` | Budget for a model to finish loading and answer `/health` (must be positive). | Raise for very large models or slow drives such as USB storage. |
| `inference_first_response_seconds` | `600.0` | Deadline for the first streamed bytes or a full non-streaming reply after loading (`0` = unlimited). | Raise for very long prefills or set to `0` to disable the timeout. |
| `inference_stream_idle_seconds` | `120.0` | Maximum pause between streamed chunks (`0` = unlimited). | Raise for slow generation or set to `0` to disable the timeout. |
| `check_updates` | `false` | Daily PyPI version check while the dashboard is open. | Set to `true` to see update notices (see [Update check](#update-check-off-by-default)). |
| `runtime_self_check` | `true` | Runs two short greedy sanity prompts on the first load after a runtime or backend change. | Set to `false` to skip post-update sanity prompts. |

## `[paths]`

| Setting | Default | What it does | When to change it |
| --- | --- | --- | --- |
| `llama_server` | `"llama-server"` | Path to the default `llama-server` executable (plain name uses `PATH`). | Usually set automatically by `arc-llama install-runtime`; edit to use a custom build. |
| `models_dir` | `~/.local/share/arc-llama/models` (`%LOCALAPPDATA%\arc-llama\models` on Windows) | Primary folder where Arc Llama stores downloaded models and scans for `.gguf` files. | Point to a larger or faster drive if you keep many models. |
| `state_dir` | `~/.local/state/arc-llama` (`%LOCALAPPDATA%\arc-llama` on Windows) | Folder for chats, logs, API keys, installed runtimes, and caches. | Change if you want runtime binaries and app state on another disk. |
| `skills_dir` | `~/.config/arc-llama/skills` (`%APPDATA%\arc-llama\skills` on Windows) | Directory scanned for user skill Python files. | Change if you manage custom skills in another directory. |
| `scan_paths` | `[]` | Extra directories `arc-llama scan` searches for `.gguf` files in addition to `models_dir`. | Add existing model folders so Arc Llama discovers them without moving files. |
| `oneapi_setvars` | `""` | Path to Intel oneAPI `setvars.sh` or `setvars.bat` for SYCL launches (empty = auto-detect). | Set when oneAPI is installed in a non-standard prefix or when pinning a specific version (such as 2026.2). |

## `[tune]`

| Setting | Default | What it does | When to change it |
| --- | --- | --- | --- |
| `auto` | `true` | Runs background auto-tuning sweeps when the router is idle. | Set to `false` if you only want manual `arc-llama tune` runs. |
| `idle_seconds` | `120` | Seconds of inactivity required before a background sweep starts. | Raise if auto-tune starts too soon between chats. |
| `target` | `"balanced"` | Objective for tuning: `"balanced"`, `"generation"`, or `"prompt"`. | Pick `"generation"` for faster typing speed or `"prompt"` for faster long-context prefills. |
| `prompt_tokens` | `1024` | Approximate prompt length measured during tuning sweeps. | Raise if your typical prompts are much longer than 1K tokens. |
| `gen_tokens` | `128` | Number of tokens generated during each tuning measurement. | Change only to match a specific benchmark shape. |
| `min_uses` | `1` | Requests a model must serve before it becomes eligible for auto-tune. | Raise to avoid tuning models you only load briefly once. |
| `retune_on_fingerprint_change` | `true` | Marks models untuned when the GPU, driver, oneAPI, or runtime fingerprint changes. | Set to `false` to keep existing tuned recipes across runtime or driver updates. |

## `[workload]`

Optional usage preferences collected by `arc-llama init` to guide auto-tuning.

| Setting | Default | What it does | When to change it |
| --- | --- | --- | --- |
| `context_length` | `""` | Target context depth: `""`, `"short"`, `"long"`, or `"very_long"`. | Set to match the chat lengths you care about most. |
| `style` | `""` | Usage style: `""`, `"agentic"` (tool loops), or `"conversational"`. | Set if you mainly use coding agents or normal chat. |
| `priority` | `""` | Speed priority: `""`, `"first_token"`, or `"throughput"`. | Set to bias tuning toward lower latency or higher steady-state tok/s. |

## `[agent]`

| Setting | Default | What it does | When to change it |
| --- | --- | --- | --- |
| `root` | `"."` | Default working directory for the built-in agent's file and shell tools. | Set to an absolute project path when running as a service or from another device. |
| `profile` | `null` | Default profile name limiting which `[[mcp_servers]]` are active (`null` = all). | Set when you define multiple `[[profiles]]` and want one active by default. |
| `opencode_bin` | `null` | Path to the OpenCode executable for Work (`null` = `PATH`). | Usually set by `arc-llama install-harness`; override to pin another copy. |
| `hermes_bin` | `null` | Path to the Hermes Agent executable for Work (`null` = `PATH`). | Usually set by `arc-llama install-harness`; override to pin another copy. |

## `[bline]`

| Setting | Default | What it does | When to change it |
| --- | --- | --- | --- |
| `image` | `""` | Installed B-Line container image reference (`name@sha256:...`). | Managed automatically by B-Line install and update; leave empty until B-Line is installed. |

## `[[gpus]]`

Each entry describes one detected Intel GPU. Run `arc-llama gpus` to inspect values.

| Setting | Default | What it does | When to change it |
| --- | --- | --- | --- |
| `pci_slot` | required | PCI bus slot (for example `"0000:03:00.0"`) identifying the card. | Leave as detected by `arc-llama init`. |
| `sycl_index` | required | Device index passed as `ONEAPI_DEVICE_SELECTOR=level_zero:N`. | Change only if Level-Zero ordering differs from detection. |
| `arch` | required | Architecture label (for example `"battlemage"`, `"alchemist"`, `"lunar_lake"`). | Leave as detected unless fixing an unrecognized card. |
| `vram_mb` | `null` | Detected VRAM in MiB (`null` when unknown or integrated graphics). | Override only if VRAM detection reports the wrong value. |
| `enabled` | `true` | Whether Arc Llama may schedule models on this GPU. | Set to `false` to reserve a card for something else. |
| `name` | `""` | Friendly display name for the GPU. | Optional cosmetic label. |
| `backend` | `"sycl"` | Preferred backend for this card (`"sycl"` or `"vulkan"`). | Switch between Vulkan and SYCL if you want a different default backend for this GPU. |
| `vulkan_index` | `null` | Vulkan device index (separate from `sycl_index`; Vulkan counts all GPU vendors). | Set explicitly on multi-vendor or dual-Arc systems if Vulkan picks the wrong index. |
| `device_id` | `null` | PCI device ID (for example `0xE211`) recorded to detect card swaps. | Leave as written by `arc-llama init`. |

## `[[models]]`

| Setting | Default | What it does | When to change it |
| --- | --- | --- | --- |
| `name` | required | Short URL-safe model identifier used by API requests and CLI commands. | Pick a clean alias when registering or renaming a model. |
| `path` | required | Absolute path to the `.gguf` file (first shard for split models) or B-Line model folder. | Update only if you move the model files. |
| `port` | required | Localhost TCP port reserved for this model's backend process. | Change only if it collides with another local service. |
| `gpu_pci_slot` | required | PCI slot of the primary GPU assigned to this model. | Change to move the model to another configured card. |
| `display_name` | `""` | Human-friendly label shown in the web UI. | Customize for easier reading in pickers. |
| `kv_class` | `"default"` | KV-cache sizing profile used by `arc-llama add` (see table below). | Override when adding an architecture whose KV usage differs from the default estimate. |
| `recipe` | `{}` | Table of `llama-server` launch flags (`[models.recipe]`). | Edit keys in the `[models.recipe]` section below. |
| `aliases` | `[]` | Extra strings accepted in the OpenAI `model` field. | Add client-expected names (such as a filename or hosted model alias). |
| `llama_server` | `""` | Model-only `llama-server` binary override (empty = inherit `paths.llama_server`). | Pin one model to a specific llama.cpp build (see [Per-model runtimes](per-model-runtimes.md)). |
| `env` | `{}` | Model-only environment variables applied after automatic GPU defaults. | Set targeted backend workarounds (for example `GGML_VK_KEEPALIVE=0`) for one model. |
| `oneapi_setvars` | `""` | Model-only oneAPI `setvars` script sourced first for this model (empty = inherit global). | Use when a model-specific SYCL binary targets another oneAPI version. |
| `idle_unload_minutes` | `0` | Unloads the model after this many idle minutes (`0` = stay loaded; max `10080`). | Set a positive number to free VRAM automatically between sessions. |
| `engine` | `"llama_cpp"` | Inference backend for this model: `"llama_cpp"` or `"bline"`. | Set to `"bline"` when registering a B-Line model (handled automatically by `add --engine bline`). |
| `drafter_path` | `""` | Local directory for a B-Line DBlaze speculative drafter (`engine = "bline"`). | Set if you supply your own drafter folder via `--drafter`. |
| `bline_preset` | `""` | B-Line preset name (for example `"qwen4-35b-a3b-24gb"` or `"qwen4-35b-a3b-24gb-vision"`). | Switch between default text-only and vision presets (or use **Enable pictures** in Chat settings). |

## `[models.recipe]`

Controls the flags passed to `llama-server` for one model.

| Setting | Default | What it does | When to change it |
| --- | --- | --- | --- |
| `n_gpu_layers` | `999` | Layers offloaded to GPU (`-ngl`); `999` means all layers. | Lower only when forcing partial CPU offload or troubleshooting VRAM limits. |
| `ctx` | `8192` | Total context length (`-c`), auto-sized at registration time. | Raise for longer chats/documents or lower to fit in VRAM. |
| `parallel` | `1` | Parallel request slots (`--parallel`). Each slot shares `ctx`. | Raise only when serving concurrent clients and you have spare KV memory. |
| `reasoning_budget` | `null` | Maximum reasoning tokens (`--reasoning-budget`); ignored for embedding/rerank models. | Set to cap thinking length on reasoning models. |
| `cache_type_k` | `"f16"` | KV cache K quantization (`--cache-type-k`: `f32`, `f16`, `q8_0`, `q5_1`, `q5_0`, `q4_1`, `q4_0`). | Switch to `q8_0` or `q4_0` to save VRAM for longer context. |
| `cache_type_v` | `"f16"` | KV cache V quantization (`--cache-type-v`). | Usually matches `cache_type_k`; check quality before dropping below `q8_0`. |
| `rope_scaling` | `null` | Context-extension method (`"yarn"` when enabled). | Set to `"yarn"` with `rope_scale` and `yarn_orig_ctx` to extend beyond trained context. |
| `rope_scale` | `null` | YaRN scaling factor (`--rope-scale`, finite number > 1). | Set together with `rope_scaling = "yarn"`. |
| `yarn_orig_ctx` | `null` | Original trained context size for YaRN (`--yarn-orig-ctx`, positive integer). | Set together with `rope_scaling = "yarn"`. |
| `threads` | `null` | CPU thread count (`-t`; `null` = llama.cpp default). | Set when using CPU or hybrid MoE offload if defaults underperform. |
| `temp` | `null` | Default server sampling temperature (`--temp`). | Leave unset to let clients choose; set to enforce a model default. |
| `top_p` | `null` | Default server top-p sampling cutoff (`--top-p`). | Leave unset to let clients choose. |
| `top_k` | `null` | Default server top-k sampling cutoff (`--top-k`). | Leave unset to let clients choose. |
| `spec_type` | `null` | Speculative decoding mode (for example `"draft-mtp"`, `"draft-simple"`, `"ngram-simple"`). | Set (or let `arc-llama add` / `speculative` configure it) to enable speculative decoding. |
| `spec_draft_name` | `null` | Registered name of the sidecar draft model paired with `spec_type = "draft-simple"`. | Written by `arc-llama speculative`; edit only if changing the draft pairing manually. |
| `spec_draft_n_max` | `null` | Maximum draft tokens per step (`--spec-draft-n-max`). | Tune on your card (1–4 is typically best for MTP on Arc). |
| `spec_draft_p_min` | `null` | Minimum confidence cutoff for draft tokens (`--spec-draft-p-min`). | Adjust only when benchmarking speculative acceptance rate. |
| `spec_draft_model` | `null` | Path to a sidecar draft GGUF (`--spec-draft-model`). | Set when using a separate draft or MTP file not auto-detected beside the model. |
| `spec_draft_ngl` | `null` | GPU layers for the draft model (`--spec-draft-ngl`). | Lower if the draft model pushes VRAM slightly over the card limit. |
| `ubatch_size` | `null` | Micro-batch size for prompt processing (`-ub`). | Adjust via tuning or by hand if prompt processing hits memory limits or slows down. |
| `batch_size` | `null` | Logical batch size (`-b`; must be >= `ubatch_size` when both are set). | Raise or lower together with `ubatch_size` when tuning prompt throughput. |
| `flash_attn` | `null` | Flash Attention: `"on"`, `"off"`, `"auto"`, or `null` (binary default). | Turn `"on"`/`"off"` when benchmarking or working around a backend bug. |
| `no_mmap` | `false` | Disables memory mapping (`--no-mmap` or `--load-mode none`). | Try `true` if mmap causes page-cache thrashing during hybrid CPU/GPU offload. |
| `mlock` | `false` | Locks host-side model weights in RAM (`--mlock`, `--load-mode mmap+mlock`, or `--load-mode mlock` with `no_mmap = true`). | Try `true` on systems with plenty of RAM to prevent swapping. |
| `n_cpu_moe` | `null` | Number of MoE layers whose routed experts stay in system RAM (`--n-cpu-moe`). | Set (or let auto-sizing set it) when an MoE model is larger than VRAM. |
| `extra_flags` | `[]` | Extra raw command-line arguments appended verbatim to `llama-server`. | Escape hatch for flags not modeled directly above. |
| `mmproj` | `null` | Path to a multimodal vision projector GGUF (`--mmproj`). | Set manually only if auto-detection misses your projector file. |
| `mmproj_offload` | `true` | Keeps the vision projector in VRAM (`false` passes `--no-mmproj-offload`). | Set to `false` to save VRAM at the cost of slower image encoding. |
| `reranking` | `false` | Starts the model as a `/v1/rerank` server (`--reranking`). | Set to `true` for reranker models. |
| `embedding` | `false` | Starts the model as a `/v1/embeddings` server (`--embeddings`). | Set to `true` for embedding models. |
| `tensor_split` | `null` | Proportions for splitting a model across multiple GPUs (`--tensor-split`, e.g. `[1, 1]`). | Set together with `split_gpus` for multi-GPU loading. |
| `split_gpus` | `null` | List of enabled GPU PCI slots sharing the model (including its primary GPU). | Set together with `tensor_split` for multi-GPU loading. |
| `split_mode` | `null` | Multi-GPU split mode (`"layer"` or `"row"`, `--split-mode`). | Try `"row"` only when benchmarking a multi-GPU setup. |
| `override_tensor` | `null` | List of regex patterns passed as `--override-tensor <pattern>=CPU` (supersedes `n_cpu_moe`). | Advanced fine-grained expert offloading when `n_cpu_moe` is too coarse. |

## `[[upstreams]]`

OpenAI-compatible remote endpoints merged into the model list and proxied transparently.

| Setting | Default | What it does | When to change it |
| --- | --- | --- | --- |
| `url` | required | Base URL of the upstream server (for example `"http://127.0.0.1:11434"`). | Update if the upstream host or port changes. |
| `name` | `""` | Short label shown in the UI (defaults to `url` when empty). | Set when distinguishing multiple upstreams or for a shorter display label. |
| `api_key` | `""` | Optional Bearer token sent to the upstream server. | Set if the upstream requires authentication. |

## `[[mcp_servers]]`

Stdio MCP tool servers made available to the experimental Work agent.

| Setting | Default | What it does | When to change it |
| --- | --- | --- | --- |
| `name` | `""` | Unique name for the MCP server (referenced by `[[profiles]]`). | Pick a short identifier when adding a server. |
| `command` | `""` | Executable launched for the stdio MCP server. | Point to the server binary or launcher (for example `"npx"` or `"uvx"`). |
| `args` | `[]` | Command-line argument list passed to `command`. | Pass the MCP server package and flags. |
| `env` | `{}` | Extra environment variables supplied to the MCP subprocess. | Pass server-specific configuration or API keys. |

## `[[profiles]]`

Named allowlists limiting which MCP servers a Work session loads.

| Setting | Default | What it does | When to change it |
| --- | --- | --- | --- |
| `name` | `""` | Profile name selected by `agent.profile`, `--profile`, or a request. | Name each workflow (for example `"docs"` or `"coding"`). |
| `mcp_servers` | `[]` | Names of `[[mcp_servers]]` entries enabled under this profile. | Restrict tool servers to only what a workflow needs. |

## Managed by Arc Llama (leave these alone)

Arc Llama writes and maintains these fields automatically. Edit them only if you
are repairing a config or debugging state.

| Setting | Section | Default | What it stores |
| --- | --- | --- | --- |
| `tune_state` | `[[models]]` | `"untuned"` | Auto-tune status (`untuned`, `tuned`, `failed`, or `skipped`). |
| `tuned_at` | `[[models]]` | `null` | Unix timestamp of the last completed tuning sweep. |
| `tune_fingerprint` | `[[models]]` | `""` | Hardware/driver/runtime fingerprint recorded with the tune result. |
| `tune_error` | `[[models]]` | `""` | Last tuning failure summary, if any. |
| `import_source` | `[[models]]` | `""` | Provenance recorded by `arc-llama import` (`ollama` or `lmstudio`) so original files are protected. |
| `import_link_path` | `[[models]]` | `""` | Hardlink path created by Arc Llama on Windows during import (eligible for library deletion). |
| `speculation_result` | `[models.recipe]` | unset | Verification status written by `arc-llama speculative` (or `"disabled by user"`). |

## Environment variables

| Variable | Default | What it does | When to change it |
| --- | --- | --- | --- |
| `ARC_LLAMA_ADMIN_TOKEN` | unset | Overrides `server.admin_token` for this run without writing it to `config.toml`. | Use in containers or systemd services so secrets stay out of config files. |
| `ARC_LLAMA_CHECK_UPDATES` | unset | One-run override set by `arc-llama serve --check-updates` / `--no-check-updates`. | Prefer the CLI flags or `[server] check_updates` instead of setting directly. |
| `ARC_LLAMA_COMMAND_SANDBOX` | `"landlock"` | Controls the Linux Work agent command sandbox (`"off"` disables Landlock). | Leave enabled unless debugging a kernel compatibility issue. |
| `ARC_LLAMA_CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Comma-separated allowlist replacing the default browser origins for CORS (and `/v1/` + `/api/` foreign-website checks). Set to `""` to disable cross-origin browser access. | Set when a trusted web app on another origin needs browser access, or clear it to allow none. |
| `ARC_LLAMA_EXPERIMENTAL_AGENT` | unset | Set to `1`, `true`, or `yes` to force-enable experimental Work mode even when `server.work_mode = false`. | Use for temporary opt-in without editing `config.toml`. |
| `ARC_LLAMA_HERMES_BIN` | unset | Fallback path to the Hermes Agent executable when `agent.hermes_bin` is unset. | Set if Hermes is installed outside `PATH`. |
| `ARC_LLAMA_HOST` | unset | Overrides `server.host` for `serve` and local CLI client commands. | Use for one-off bind address changes or matching a running server. |
| `ARC_LLAMA_LOG_JSON` | unset | Non-empty emits structured JSON logs to stderr. | Enable when collecting logs in a log aggregator or container runtime. |
| `ARC_LLAMA_MAX_CTX` | unset | Caps the context length auto-suggested by `arc-llama add` (clamped to `4096`–`131072`). | Set on tight-VRAM machines or repeatable test runs. |
| `ARC_LLAMA_OPENCODE_BIN` | unset | Fallback path to the OpenCode executable when `agent.opencode_bin` is unset. | Set if OpenCode is installed outside `PATH`. |
| `ARC_LLAMA_PLUGINS` | unset | Comma-separated allowlist of installed plugin names to load (unset or `""` = load all discovered). | Use to disable or isolate specific plugins without uninstalling them. |
| `ARC_LLAMA_PORT` | unset | Overrides `server.port` for `serve` and local CLI client commands. | Use for one-off port changes or pointing CLI commands at another port. |
| `ARC_LLAMA_RECIPES_PATH` | `$XDG_STATE_HOME/arc-llama/recipes.json` (fallback `~/.local/state/arc-llama/recipes.json`) | Overrides the user community recipe registry path (ignores `paths.state_dir` and `%LOCALAPPDATA%`; falls back to bundled `data/recipes.json` if absent). | Change in tests or portable deployments. |
| `ARC_LLAMA_SERVER` | unset | Fallback `llama-server` executable path checked by `arc-llama init` (after `--llama-server`, before `PATH`). Does not override `serve` launches. | Set when initializing a new config against a custom `llama-server` binary. |
| `ARC_LLAMA_STARTER_CATALOG` | `"on"` | Set to `"off"` to skip the live Hugging Face starter catalog and always use the pinned fallback starter model. | Use for offline or repeatable clean-install runs. |
| `ARC_LLAMA_STOP_GRACE` | `60.0` | Seconds to wait after SIGTERM/Ctrl+C before force-killing a stuck `llama-server`. | Raise only if a driver needs longer to release VRAM (default is generous to avoid wedging Arc GPUs). |

## Update check (off by default)

Arc Llama can tell you when a newer version is out. It is off unless you turn it on.

**What it does.** Once a day, while the dashboard is open, Arc Llama asks PyPI
for the latest arc-llama version number. If it is newer than yours, the
dashboard shows a small notice with the upgrade command
(`pipx upgrade arc-llama`, `uv tool upgrade arc-llama`, or `pip install -U arc-llama`
inside a venv), and `arc-llama doctor` shows it too. You can
dismiss the notice. Nothing is downloaded or installed for you.

**What it sends.** One normal web request to PyPI
(`https://pypi.org/pypi/arc-llama/json`), the public page that lists arc-llama's
versions. No usage data and nothing about your models, chats, files or hardware. If the request fails, Arc Llama says nothing and tries again
the next day.

**Turn it on.** Add this to `config.toml` under `[server]`, then restart Arc Llama:

```toml
[server]
check_updates = true
```

Or turn it on for one run only, without changing the config:

```bash
arc-llama serve --check-updates
```

**Turn it off again.** Set `check_updates = false` (or delete the line) and
restart. For one run only, use `arc-llama serve --no-check-updates`. When it is
off, Arc Llama never contacts PyPI.

> [!NOTE]
> The optional agent/coding-assistant mode is experimental. Enable it in System,
> with `[server] work_mode = true`, or with `ARC_LLAMA_EXPERIMENTAL_AGENT=1`.
> The environment variable still enables Work when the saved setting is off.

## `kv_class` values

`kv_class` controls the KV-cache size estimate that `arc-llama add` uses to
pick a context length. Currently:

| value                 | per-token f16 KV | typical for                                  |
|-----------------------|------------------|----------------------------------------------|
| `default`             | ~70 KiB          | most ≤30B dense models, conservative ceiling |
| `qwen3_dense`         | ~67 KiB          | Qwen 3 0.6B–32B dense (incl. Coder, Instruct)|
| `qwen3_27b_dense`     | ~67 KiB          | kept for backwards compatibility             |
| `qwen2_5`             | ~70 KiB          | Qwen 2.5 / Qwen 2.5-Coder dense              |
| `moe_a3b`             | ~20 KiB          | Qwen 3 30B/35B-A3B-class MoE                 |
| `gemma_swa`           | ~16 KiB          | Gemma 2/3/4 (interleaved sliding-window attn)|
| `phi4`                | ~72 KiB          | Phi-4 / Phi-4-reasoning 14.7B dense          |
| `llama3`              | ~75 KiB          | Llama 3.x / 4 dense & small MoE distills     |
| `deepseek_r1_distill` | ~70 KiB          | R1 distill on Llama/Qwen                     |

`arc-llama add` sizes the context length to the detected GPU's VRAM and the
model's file size. You can cap the auto-suggested value with the environment
variable `ARC_LLAMA_MAX_CTX` (e.g. `ARC_LLAMA_MAX_CTX=8192`), or override per
model with `--ctx N`. Use `--ubatch-size N` and `--batch-size N` to override
the prompt-processing batch defaults on cards where the auto-selected values
do not fit your workload.
