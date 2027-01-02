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
check_updates = false  # true: check PyPI daily for a newer Arc Llama (see "Update check")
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
backend    = "sycl"          # or "vulkan" for a Vulkan llama-server build
vram_mb    = 24480
enabled    = true
name       = "Arc Pro B60"

[[models]]
name             = "qwen3-7b"
display_name     = "Qwen 3 7B"
path             = "/home/me/models/qwen3-7b-q4_k_m.gguf"   # Windows: use double backslashes or forward slashes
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
