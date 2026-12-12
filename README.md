# Arc Llama

[![Arc Llama 1.3 trailer: the chat model picker lists your models, model settings show whether a change fits in memory before you load, thinking turns on or off per chat, a follow-up message queues while a reply streams, Word, Excel and PowerPoint files drop into chat, a QR code opens Chat on your phone, and setup recipes cover Continue, Cline, Zed, SillyTavern, AnythingLLM and Jan](https://raw.githubusercontent.com/offbyonebit/arc-llama/322978a18b54d95a4820525c251121abd8e2007b/docs/media/trailer-1.3.webp)](https://github.com/offbyonebit/arc-llama/blob/322978a18b54d95a4820525c251121abd8e2007b/docs/media/trailer-1.3.mp4)

<sub>Click for the version with sound. Music: "Dear Mr Super Computer" by HoliznaCC0, via [Free Music Archive](https://freemusicarchive.org/music/holiznacc0/power-pop/dear-mr-super-computer/), [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).</sub>

> Run local LLMs on your Intel Arc GPU with one command.

Arc Llama detects your Arc card, installs a verified portable `llama.cpp`
runtime (Vulkan by default, SYCL when you ask for it), downloads a model that
fits your VRAM, and serves it with a web UI and OpenAI and Ollama compatible
APIs. It handles the Arc specific gotchas so you don't have to find them the
hard way.

```bash
pip install arc-llama
arc-llama start
```

That opens a browser page that walks you from "card detected" to your first
answer. Prefer the terminal? `arc-llama run unsloth/Qwen3-8B-GGUF:Q4_K_M`
does the same in one line. See [Quick start](#quick-start) for more.

**Works with:** Arc B-series (Battlemage), A-series (Alchemist) and Lunar Lake,
on Linux and Windows 11, Python 3.10 or newer. Validated hardware is listed in
[Tested hardware](#tested-hardware). Integrated GPUs without a known VRAM
budget get no guided starter; choose a model manually in Discover.

**Something broke?** Click **Report a problem** on the System page, or run
`arc-llama report`. It opens a GitHub issue with your version, GPU, backend and
log tail already filled in, and nothing is sent until you submit it yourself.

## See it in action

[![Arc Llama interface tour: models, discovery, runtime checks, chat, system status, and Work](https://raw.githubusercontent.com/offbyonebit/arc-llama/v1.1.0/docs/showcase/cover.png)](docs/showcase/01-models.md)

**[Click through the screenshot tour](docs/showcase/01-models.md)** ·
[All screenshots and interactive gallery](docs/showcase/README.md)

Release notes for every version are in the [changelog](CHANGELOG.md) and on the
[releases page](https://github.com/offbyonebit/arc-llama/releases).

> ⭐ If this saved you a few hours, a star on this repo keeps me building.

## What you get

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
  see the [compatibility contract](docs/compatibility.md) for the supported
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
  controls, no browser needed. Optional install: `pip install 'arc-llama[tui]'`.
- **Background autotune.** Drop in a GGUF, use it once, and `arc-llama serve`
  measures a faster recipe in the next idle window — no manual `tune`. Sweeps
  abort at the next cancellation check if a real request arrives.
- **No magic with your existing stack.** It uses your `llama-server` binary;
  you're never locked into a specific build.

## Quick start

The guided launcher has been available since 1.1. Open the guided browser setup:

```bash
pip install arc-llama
arc-llama start
```

Keep the terminal open while you use it. The browser shows your detected GPU,
searches the current public Hugging Face catalog for a chat model with known
GGUF file sizes and estimated memory fit,
and offers **Download and start**. It prepares a missing portable runtime,
downloads and verifies the model, shows real setup stages, and loads it before
opening Chat. Suggestions fill the message box; nothing is sent until you
press Send. **Choose another model** opens Discover.

If the catalog can't be read or finds nothing, setup falls back to one pinned
model (Qwen2.5 0.5B Instruct at a fixed commit), checked the same way. Set
`ARC_LLAMA_STARTER_CATALOG=off` to always get that model, for repeatable runs.
Discovery considers up to 32
popular public, ungated text-generation repositories, filters for chat/instruction
metadata and complete standard 4–8-bit GGUF files, and checks a bounded model
header. It shows the publisher’s license and pins the accepted repository commit.
The runtime must recognize its architecture before downloading weights; this
does not guarantee GPU execution or answer quality. Recommendations cache for
five minutes; if neither the catalog nor the pinned fallback yields a suitable
model, setup offers retry and manual discovery. Catalog popularity orders candidates; it is not a benchmark.

**Pause after this step** lets the current download or load finish safely;
continue later without repeating completed steps. Refreshing the browser
preserves an active setup. Interrupted server sessions can retry using completed
files; partial-download reuse depends on the download cache. Memory fit remains
an estimate, and driver or runtime failures show a retryable setup error.

Later launches open Chat when models are already registered. Use
`arc-llama start --no-open` on a machine without a browser, or `--port 11438`
if the default port is occupied. The launcher binds to this machine only.

If you already know which model you want, `run` still accepts a registered
model name, local GGUF, or explicit Hugging Face GGUF/quant specification:

```bash
pip install arc-llama
arc-llama run /path/to/Qwen3-8B-Q4_K_M.gguf

# Also valid after registration, or for a Hugging Face download:
arc-llama run qwen3-8b-q4_k_m
arc-llama run unsloth/Qwen3-8B-GGUF:Q4_K_M
```

On a fresh machine, `run` detects the Arc GPU, installs and verifies the
portable Vulkan llama-server, registers the model with a VRAM-sized recipe,
prints the fit estimate and endpoints, then serves. An existing recognised
SYCL runtime is preserved. Use `--setup-only` to prepare and inspect the launch
plan without starting the service, or `--backend sycl` to request SYCL.

To reuse weights already downloaded by another app, inspect then import them:

```bash
arc-llama import --from ollama --dry-run
arc-llama import --from ollama
arc-llama import --from lmstudio --dry-run
arc-llama import --from lmstudio
```

Ollama manifests map model names/tags to local GGUF blobs under
`OLLAMA_MODELS` or `~/.ollama/models`. LM Studio uses `~/.lmstudio/models` and
`~/.cache/lm-studio/models`; Windows defaults use `USERPROFILE`. Override either
source with `--root PATH`, and optionally choose a configured GPU with `--gpu`.
Initialize Arc Llama's GPU config before a real import; dry-run only lists files
and does not create config. Multi-part, auxiliary and non-GGUF models are skipped
with reasons. Newer Ollama manifest lists select an installed single-file GGUF
variant, preferring the llama.cpp runner. No model bytes are downloaded or copied.

Linux registers the original path. Windows prefers an ordinary hardlink in the
Arc models directory on the same volume and falls back to the original path
when linking is unavailable, including across volumes; no symlinks are created.
Imported source files are protected. Library deletion can remove only a hardlink
Arc created under its `models/imports` directory; it never deletes the other
app's original file or projector. Moving/removing the source can break a
referenced model; a hardlinked model keeps its own directory entry until deleted.

The individual steps remain available when you want explicit control:

```bash
# 1. Install
pip install arc-llama

# Or install in editable mode for development:
# git clone https://github.com/offbyonebit/arc-llama
# cd arc-llama
# pip install -e .

# 2. Detect GPUs and write a starter config (no llama-server needed yet)
arc-llama init

# 3. Download a portable Vulkan llama-server and wire it into the config.
#    No oneAPI, no building llama.cpp. (Use --backend sycl for the SYCL build.)
arc-llama install-runtime

# 4. Look at what was found
arc-llama doctor
# Optional redacted JSON for bug reports (same exit code):
# arc-llama doctor --json > doctor.json
arc-llama gpus

# 5. Auto-register every GGUF found under your scan paths.
#    `init` ran this once; rerun any time you drop new files in.
arc-llama scan
# (or for one-offs: arc-llama add /path/to/some.gguf,
#  or HF: arc-llama add unsloth/gemma-4-31B-it-GGUF:Q4_K_M --from-hf)

# 6. Run the OpenAI-compatible server (also serves the web UI at /)
arc-llama serve

# 7. Drop a GGUF and use it once — auto-tune fires after the idle window,
#    or tune manually now:
arc-llama benchmark <model>
arc-llama benchmark <model> --depths default   # decode speed at 0/4k/16k/32k context
arc-llama tune <model>
arc-llama tune --status            # print per-model tune state, no sweep
arc-llama serve --no-auto-tune     # disable the background sweeps

# 8. (Optional) Open the terminal UI in another window
arc-llama tui

# 9. (Optional) Install a systemd --user unit
arc-llama systemd --write
systemctl --user daemon-reload
systemctl --user enable --now arc-llama.service
```

Then point any OpenAI-compatible client at `http://127.0.0.1:11437/v1`:

```bash
curl http://127.0.0.1:11437/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-4-31b-q4_k_m",
    "messages": [{"role": "user", "content": "hi"}]
  }'
```

### Updating llama.cpp safely

New portable installs default to llama.cpp **b12395**. If you stay on oneAPI 2026.1 for SYCL, use `--runtime-version b12243`.
Linux SYCL needs the oneAPI 2026.2 runtime: install the versioned 2026.2 packages beside 2026.1, then point `paths.oneapi_setvars` at its `setvars.sh` if your shell already sources 2026.1.
Windows needs nothing extra; update the Arc driver to 32.0.101.8826 or newer if SYCL shows no device.
`arc-llama runtime update` installs the newest llama.cpp release beside your
current one and switches only after it passes two checks: its flags cover
every recipe you have registered, and a canary launch of your smallest model
answers a short prompt. Otherwise your current runtime stays selected and the
command explains why.

```bash
arc-llama runtime update                 # check, canary, switch
arc-llama runtime update --dry-run       # check and canary, keep current
arc-llama runtime rollback               # undo the last switch
```

**System → Runtime** lists the current runtime and earlier files still on disk.
Dates come from recorded update history or a labeled install-marker timestamp;
unrecorded dates remain unknown. **Roll back to …** asks for confirmation, then
stops and restarts loaded models with the previous runtime. Loading, downloads,
setup, active requests and tuning must finish first. A successful switch with a
model reload failure is reported separately, so retrying does not accidentally
roll back another build. The admin endpoints require the configured admin token.

Stop `arc-llama serve` first if it has a model loaded; the canary respects the
single-resident GPU lock.

### Thinking models

The **Think** checkbox beside the chat composer remembers its choice per chat.
It defaults on, preserving the model's configured behavior. Off asks compatible
thinking templates for a direct answer using `enable_thinking: false`; templates
that do not support this setting can ignore it. Work mode and model recipes are
unaffected.

After a runtime update, rollback or a model's runtime/backend change, its next
load runs two short greedy correctness prompts for chat models. Embedding and
reranking models are excluded. An existing installation first
records an observed baseline; an ordinary reload does not repeat the check.
Failures leave the model running and show a warning with the build on its card
and in `arc-llama doctor`, with `arc-llama runtime rollback` as a recovery option.
The check never rolls back automatically. Set `runtime_self_check = false` in
`[server]` to disable these prompts (default `true`). Results are saved in the
state directory; these simple checks are not a general model-quality test.

### Starting at Windows login

Use the current Python environment and config to register login startup:

```bash
arc-llama autostart enable
arc-llama autostart status
arc-llama autostart disable
```

The task starts `serve` at your next login for your user, with no elevated run
level or password. `--config PATH` before `autostart` selects another config;
each user/config pair has its own task. Status shows the registered command.
Disable removes only this command's task; a server already running continues
until stopped. Task Scheduler keeps the startup command inspectable without a
Startup-folder shortcut.

Startup prefers the current environment's `pythonw.exe`. If it is absent,
Windows PowerShell starts the same Python with a hidden window and waits for
the server. Output goes to the log path printed by enable, under the state
directory's `autostart` folder. Relative paths use the config folder when it
exists. On Linux these commands print the `arc-llama systemd` alternative.

### Keeping long chats usable

In the bundled chat, use **Compact chat** or `/compact` (optionally
`/compact <focus>`) when a conversation grows long. It summarizes older turns
and keeps the two newest exchanges, or the latest exchange in a short chat.
The full transcript stays visible, saved, and included in exports. **Undo
compaction** or `/uncompact` restores full context, including later messages.
Summaries can omit details, so undo when exact earlier wording matters.
Compaction runs through the selected model and may take several requests
for oversized histories. Cancel stops summarizing; a failed summary or save
leaves the chat unchanged. Token reductions are estimates. Image files stay in
the transcript, but their contents are not read during text summarization.
If the recent turns alone exceed the context estimate, use more context or
start a new chat.

### Context budgets and interrupted answers

The chat meter includes the reply token limit (1024 by default). Change it in
**Settings → Chat preset → Reply token limit**. For a resident local text model,
Arc Llama applies its chat template and tokenizer and reads its actual per-slot
context, including parallel inference limits. An exact over-budget request offers
compaction or settings changes before generation. The saved transcript stays intact.
Upstream models, images, unloaded models, and runtimes without counting endpoints
show an explicitly approximate budget; image token costs depend on the projector.
Counting never loads a model or sends chat text to an external upstream.

Stopped and interrupted answers retain their partial text and reasoning, with a
status label that survives reopening and exporting the chat. A disconnected or
unfinished stream is marked interrupted; it is not presented as a completed answer.

Local streaming requests have separate deadlines after model loading completes:

```toml
[server]
inference_first_response_seconds = 600.0  # headers and first streamed bytes
inference_stream_idle_seconds = 120.0     # gap between subsequent chunks
```

Set either value to `0` for an intentional unlimited deadline. Long prefills use
the first-response allowance; active streams can run longer than either deadline.
A timeout closes the backend request and releases its request/resource counters,
so a later request can proceed. Connection establishment has a separate 10-second
limit. Non-streaming requests retain their existing 600-second network timeout.

### Choosing a model download disk

Hugging Face model choices include a **Download folder on this server** field
and available disk space. Use an absolute path on the machine running Arc Llama;
leave it blank for `paths.models_dir`. The choice is remembered in this browser,
and retries keep the original destination. A missing folder is created by the
download. Permissions and advertised download size are checked before queuing;
known-size jobs check free space again when they start. This is a preflight check,
not a disk reservation, and other writes can still exhaust free space.

Models downloaded elsewhere are registered normally. File deletion remains
restricted to `paths.models_dir`; removing an external model registration leaves
its files in place.

## Work: local project conversations

Enable **Work (experimental)** in **System → Agents for Work**. The switch saves
`work_mode = true` in the `[server]` section of your config (default `false`).
Reload the page to update navigation; the server needs no restart. New CLI
invocations read the same setting, including a config selected with `--config`.
Changing the switch uses the same admin authentication as other settings.
Work lets an agent read files, make edits and run commands in a project folder.

You can also enable Work when starting the server:

```bash
ARC_LLAMA_EXPERIMENTAL_AGENT=1 arc-llama serve
```

For a service installation, set the variable in the service environment and
restart the service. Open **Work** in the sidebar (or `/work`), choose a model
and a project folder on the server, select an **Agent**, and send a task.
Follow-ups retain earlier conversation context. The activity display shows
startup, thinking, writing, tool execution, and pending approvals as reported
by the agent. Use **Stop** to cancel the active task.

### Supported agents

Work integrates each harness through an adapter; support is specific to the
agents below. Install external agents from the Agent menu or System page,
or make an existing installation available to the process running Arc Llama.

| Agent | Integration | Available controls |
| --- | --- | --- |
| Built-in | Included with Arc Llama | File/command tools, approvals, and optional auto-approve |
| OpenCode | Installed `opencode` executable | Streamed replies, approvals, tool profiles, and native slash commands |
| Hermes Agent | Installed `hermes` with ACP support | Streamed replies and thought activity, file-edit and flagged-command approvals; no auto-approve |

Arc Llama uses `agent.opencode_bin` first, then `ARC_LLAMA_OPENCODE_BIN` or PATH.
The Agent menu offers managed copies beside external OpenCode or Hermes installations. OpenCode
uses its existing project/user tool setup. Named tool profiles let you choose
which MCP servers, skills, web tools, and other tools a task can use.
Type `/` in the composer to see available commands, including Work's `/compact`.

For Hermes, `hermes acp --check` should succeed. Arc Llama discovers the binary
through `agent.hermes_bin`, then `ARC_LLAMA_HERMES_BIN` or PATH. Each task uses an isolated
Hermes home; global Hermes credentials, MCP configuration, skills, and memory
are not imported. Primary and auxiliary model requests use Arc Llama's selected
local model, with cloud fallback disabled. Hermes uses its native approval
policy: file edits and flagged commands ask, while routine commands can run
under that policy. OpenCode profiles and native slash commands are unavailable
for Hermes. See [Work harness details](docs/work-harnesses.md).

### Resume, context, and file changes

Open **Sessions** in Work to reopen a saved conversation with its project,
model, agent selection, and earlier tasks, then send a follow-up. This restores
the conversation; it does not restart an interrupted process. Chat has a
separate **History** control for saved chats.

The Work context meter shows token usage against the model's context limit and
flags partial or approximate counts. Before an external agent's first request,
its instructions and tools are not yet counted. Once inference starts, the
meter counts the full model request; exactness depends on the local runtime's
counting support. Use **Compact session** or `/compact <focus>` after a task
finishes to summarize earlier context. The full session stays saved, but a
summary can omit details.

Conversational Work operates in the selected project folder. Review the file
changes after a task and use **Undo** while the run's backup is available.
Undo refuses to overwrite later independent edits and may be unavailable for
large projects or files. Reopened sessions retain change history, but cannot
restore the original run's Undo backup. On Linux, the built-in agent's shell
commands run under Landlock (kernel 5.19+; `arc-llama doctor` shows whether it
is on, and each command's output says so when it isn't): they can only create, change or
delete files inside the project folder, temp folders and your cache folder
(`~/.cache`, which Go, uv and pip need), and get "Permission denied" elsewhere. They can still read anything you can read, use the network
and change file permissions, so this limits accidents, not a determined attacker.
On Linux 6.7 and newer they also can't connect to Arc Llama's own API port. On older
kernels they can, so a command could use the local admin API to start another run;
there, leave auto-approve off for Work runs that may run commands.
Set `ARC_LLAMA_COMMAND_SANDBOX=off` to turn it off. OpenCode and Hermes run
commands under their own policies, and Windows has no command sandbox.
Connected tools may access external services according to the harness setup.

### Copy-based project jobs

The earlier project-job interface remains at `/workbench`. Register a project
folder, choose a local model, and save project instructions and permissions.
New jobs use an independent copy of the current regular files, including
uncommitted edits. Your original project stays unchanged until you review and
explicitly apply a job's changes. Undo restores the original file contents and
refuses to overwrite later independent edits.

Jobs run independently of the browser. Progress, tool results, approvals, and
conversation state are saved after each step. Pause takes effect between steps.
A server restart pauses interrupted work; uncertain tool operations require your
review before resume and are never automatically repeated. Commands need a
separate approval for each exact call. File-edit permission applies only to the
job copy, and saved project-setting changes apply to future jobs.

Work supports file-only jobs across platforms. Optional commands require Linux,
Bubblewrap, prlimit, and a working systemd user session. The command sandbox has
no host-home, network, or GPU access; only its project copy is writable, along
with a temporary directory. It uses aggregate memory/process limits, a CPU quota,
and time/output/file-size limits. There is no fallback to an unrestricted shell.

Copies exclude Git metadata, environments, dependencies, build outputs, `.env`
files, and symbolic links. Limits: 4000 files, 16 MiB per file, 128 MiB per copy,
20 retained copies, and 30 model turns per job. Project virtual environments and
MCP/user-skill tools are not exposed in these copy-based jobs. Commands use
installed OS tools. A finished agent run still needs review; a completed job is
not a claim that its code passed tests. See [Work details](docs/work.md).

## Tested hardware

The recorded native validations below used the candidates, models and recipes in
the linked reports (Linux: 0.9.0rc2; Windows: the 1.0 development branch). They do
not establish validation for every driver, model, or later release.

| GPU | Platform | Backend | Recorded validation |
| --- | --- | --- | --- |
| Arc Pro B60 (24 GiB) | Linux | Vulkan and SYCL | [Native release validation](docs/release-validation-linux-2026-10-03.md) |
| Alchemist (A-series) | Linux / Windows | Vulkan / SYCL | Hardware reports [requested](https://github.com/offbyonebit/arc-llama/issues/71) |
| Lunar Lake | Linux / Windows | Vulkan / SYCL | Hardware reports [requested](https://github.com/offbyonebit/arc-llama/issues/71) |
| Arc Pro B60 (24 GiB) | Windows 11 | Vulkan | [Native Windows validation](docs/release-validation-windows-2026-10-22.md) |

Alchemist and Lunar Lake are detected and use the same runtimes, so they are
expected to work, but they stay outside the [compatibility
contract](docs/compatibility.md) until a native result is recorded.

Have one of these devices? [Submit a hardware validation report](https://github.com/offbyonebit/arc-llama/issues/new?template=hardware-validation.yml)
with your environment, configuration, and observed results. Reports can include
checks you have not run; mark them as “not run” so the remaining coverage is clear.

## Requirements

### Linux

- Kernel **6.14+ recommended** for Battlemage (`xe` driver; 6.8 is the minimum
  where `xe` exists, but 6.14+ is stable for BMG) or 5.17+ for Alchemist
  (`i915`). This matches the threshold `arc-llama doctor` warns on.
- User in the `render` and `video` groups (`arc-llama doctor` will tell you;
  see [GPU setup](docs/gpu-setup.md) for the fix).

### Windows

- Windows 10/11 with Intel Arc graphics drivers installed.
- For SYCL: runtime libraries compatible with the selected llama-server build.
  Building it yourself also requires the oneAPI compiler/toolkit.
- `arc-llama doctor` will report which tools and runtime libraries it finds.
- The `systemd` command is not available on Windows; use Task Scheduler or run
  `arc-llama serve` manually.

### Both platforms

- ReBAR enabled in BIOS; without it llama.cpp falls back to slow paths on Arc.
- A `llama-server` built with the SYCL or Vulkan backend.

For a SYCL build on Linux, the supported path is:
```bash
source /opt/intel/oneapi/setvars.sh
cmake -B build -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx
cmake --build build --config Release -j
```

If you installed oneAPI to a non-standard prefix (tarball install, relocated
`/opt/intel`, etc.), arc-llama detects `setvars.sh` (Linux) or `setvars.bat`
(Windows) from `$ONEAPI_ROOT`, `$CMPLR_ROOT`, and common prefixes, and sources
it automatically when the runtime libraries are not visible to the system
loader. You can also pin the path in `config.toml`:

```toml
[paths]
oneapi_setvars = "/your/prefix/oneapi/setvars.sh"   # Linux
# oneapi_setvars = "C:\\Program Files (x86)\\Intel\\oneAPI\\setvars.bat"  # Windows
```

## Benchmark & autotune

Static defaults can't know whether *your* card/model/llama.cpp build prefers
f16 or q8_0 KV cache, a 512 or 2048 ubatch, or flash attention on/off — the
SYCL backend's answer genuinely differs per SKU and per revision. So measure:

```bash
# Short standard bench on the running service, then a plain hardware report:
arc-llama bench qwen3-7b
arc-llama report --text

# One-shot measurement (prompt-eval + generation tok/s, VRAM)
arc-llama benchmark qwen3-7b

# Sweep context lengths × KV types
arc-llama benchmark qwen3-7b --sweep-ctx 8192,32768 --kv f16 --kv q8_0

# Staged greedy sweep: KV type → ubatch → flash attention. Winner is written
# into the model's recipe and persisted. ~6–9 configs, ~10 min on Battlemage.
arc-llama tune qwen3-7b
arc-llama tune qwen3-7b --target generation   # optimise chat latency only
arc-llama tune qwen3-7b --dry-run             # look, don't touch
arc-llama tune --status                       # print state, no sweep

# Reuse a community result safely. The default path checks confidence and
# llama-server provenance, benchmarks current vs shared, and rolls back unless
# the shared recipe improves the configured workload score.
arc-llama recipes lookup qwen3-7b
arc-llama recipes apply qwen3-7b
```

Manual `tune` needs a running `arc-llama serve` so measurements inherit the
exact SYCL env and router policy your real requests get. When enabled, the
background autotuner runs the same `tune_model` path over loopback HTTP. Set
`[tune] auto = false` or pass `--no-auto-tune` to disable. Candidates that fail
to start (e.g. compute-buffer OOM from a bigger ubatch) simply lose the round
— the tuner always leaves the model in a working config.

arc-llama also probes your `llama-server --help` once per binary to emit the
right flag dialect (`-fa on|off|auto` on current builds vs boolean `-fa` on
pre-b6300 ones), so hand-built and prebuilt binaries both work. For runtimes
with the relevant flags, host prompt cache is capped at a quarter of RAM up to
8 GiB (4 GiB if RAM is unknown), with eight context checkpoints. Explicit model
flags or `LLAMA_ARG_CACHE_RAM` / `LLAMA_ARG_CTX_CHECKPOINTS` take precedence.

## Multi-GPU

## Speculative decoding

Arc Llama supports llama.cpp's native speculative-decoding modes when the
installed `llama-server` advertises them. Existing MTP GGUFs continue to be
auto-configured. For ordinary models, register a smaller model from the same
family and let Arc Llama choose it conservatively:

```bash
arc-llama speculative qwen3-30b --dry-run
arc-llama speculative qwen3-30b --auto   # target-only vs draft A/B; keeps only a win
# or: arc-llama speculative qwen3-30b --draft qwen3-4b
arc-llama speculative qwen3-30b --ngram
```

Drafts are stored by registered model name and resolved only when the target
starts. They must use a tokenizer compatible with the target. Arc Llama hashes
the tokenizer-defining GGUF metadata and rejects a known mismatch; older GGUFs
without enough tokenizer metadata remain explicitly unverified. By default the
command then benchmarks target-only inference against the proposed speculation
recipe and restores the original unless generation improves by at least 2%.
Pass `--no-verify` only when you intentionally want to save an unmeasured
configuration. Arc Llama checks the llama.cpp help surface and falls back to normal
target-only inference if the requested flags are unavailable. Same-GPU drafts
can be slower or consume too much VRAM, which is why the measured gate remains
authoritative. Cross-vendor or cross-GPU draft/target pipelines are not
implemented; verification remains inside one llama-server process.

`arc-llama init` registers every Intel GPU it finds. Each model in the config
is bound to a specific PCI slot. Vulkan uses `--device` for a configured index,
a unique name/memory match, or the only listed device. Without a resolved index,
llama.cpp chooses its default; ambiguous multi-device lists produce a warning.
SYCL probes Level Zero devices by
name before setting `ONEAPI_DEVICE_SELECTOR=level_zero:N`; if no unique match
is found, it keeps the configured SYCL index. Explicit model selectors win. Add your second card,
re-run `arc-llama init --force` to refresh `[[gpus]]`, then add models against
either GPU.

The default swap policy is **single-resident across all GPUs**: pick a model,
and the router stops its other managed models first. Flip
`server.single_resident = false` in the config if you want different-GPU models
to coexist.

On Linux, a separate `llama-server` holding DRM allocations on the target GPU
blocks a new load with its PID and service name. Stop that server and disable
its automatic startup if Arc Llama should own the GPU. This check includes
buffers moved into system memory; it does not stop external services for you.
Processes hidden by permissions and servers started after the check cannot be
reserved by this admission check. If forced shutdown times out, Arc retains
the child handle and ownership until exit is confirmed, and rejects a replacement
load. This shutdown protection also applies on Windows.

For Qwen3.6 35B with a vision projector on a 24 GiB B60, the text model,
128k KV context, and MTP can leave little room for GPU vision buffers. Adding
`--no-mmproj-offload` to that model's existing `recipe.extra_flags` moves its
vision projector to CPU while retaining image support and the text settings.
This configuration passed live generation, streaming, vision, and model swaps
under hard host-memory limits; see the [incident follow-up](docs/incidents/2026-10-01-host-ram-oom-verified-investigation.md).
It also passed a fresh 130429-token prompt in the configured 131072 context,
followed by cached generation and image recognition. Larger images may encode
more slowly on CPU. These results do not establish safety for the previous
all-GPU projector recipe.

## Upstreams

arc-llama can merge models from other OpenAI-compatible endpoints (e.g. Ollama,
vLLM, or another arc-llama instance) into its own model list and proxy requests
to them transparently:

```bash
# Add an upstream
arc-llama upstream add ollama http://127.0.0.1:11434

# List upstreams
arc-llama upstream list

# Remove
arc-llama upstream remove ollama
```

Upstream models appear in `/v1/models` with `owned_by: "upstream:NAME"` and are
routed directly to the upstream endpoint — no local llama-server is started.
The model list is cached for 30 seconds and refreshed on demand.

## Configuration reference

Models can select a [dedicated runtime and environment](docs/per-model-runtimes.md)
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

### Update check (off by default)

Arc Llama can tell you when a newer version is out. It is off unless you turn it on.

**What it does.** Once a day, while the dashboard is open, Arc Llama asks PyPI
for the latest arc-llama version number. If it is newer than yours, the
dashboard shows a small notice with the upgrade command
(`pip install -U arc-llama`), and `arc-llama doctor` shows it too. You can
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

| value             | per-token f16 KV | typical for                                  |
|-------------------|------------------|----------------------------------------------|
| `default`         | ~80 KiB          | most ≤30B dense models, conservative ceiling |
| `qwen3_27b_dense` | ~70 KiB          | Qwen 3 27B dense                             |
| `moe_a3b`         | ~24 KiB          | Qwen 3 30B/35B-A3B MoE                       |
| `gemma_swa`       | ~16 KiB          | Gemma 3/4 (interleaved sliding-window attn)  |

`arc-llama add` sizes the context length to the detected GPU's VRAM and the
model's file size. You can cap the auto-suggested value with the environment
variable `ARC_LLAMA_MAX_CTX` (e.g. `ARC_LLAMA_MAX_CTX=8192`), or override per
model with `--ctx N`. Use `--ubatch-size N` and `--batch-size N` to override
the prompt-processing batch defaults on cards where the auto-selected values
do not fit your workload.

## Architecture

```
┌──────────────────────┐
│  OpenAI client       │  Open WebUI, OpenCode, curl, ...
│  (port 11437)        │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  arc-llama serve     │  FastAPI, /v1/chat/completions etc.
│   (router + state)   │
└──────────┬───────────┘
           │ ensure_active(model)
           ▼
┌──────────────────────┐
│  Router              │  swaps llama-server subprocesses per request
│  (single/multi-res)  │  applies arch SYCL env, picks safe ctx/KV
└──────────┬───────────┘
           │ subprocess.Popen
           ▼
┌──────────────────────┐
│  llama-server (SYCL) │  one per registered model, on demand
│  bound to GPU N      │
└──────────────────────┘
```

The router serialises swaps with an `asyncio.Lock`, so concurrent requests for
the same model fan out to one warm backend. Health is polled at
`{backend_url}/health`; cold-start budget is 300 s by default to absorb the
SYCL JIT recompile that plain `llama.cpp` pays on each fresh launch (see
[GPU setup](docs/gpu-setup.md) to remove it with an AOT build).

## Why not just use Ollama / vLLM?

- **Ollama:** now runs on Arc through its Vulkan backend, which its
  [GPU docs](https://docs.ollama.com/gpu) say is on by default. On Windows that
  is one installer next to the Arc driver; Linux also needs the Vulkan driver
  packages. For the fewest install steps, use Ollama: Arc Llama still needs
  Python 3.10+ and `pip`. Arc Llama is built only for Arc. It picks a first
  model that fits your VRAM, tunes and benchmarks launch settings on your card,
  can run llama.cpp's SYCL build as well as Vulkan for each model, and has
  experimental Work agents with MCP tools. Ollama clients can use it through
  its [Ollama-compatible API](docs/compatibility.md).
- **IPEX-LLM's Ollama and llama.cpp builds:** Intel archived IPEX-LLM in
  January 2026 and no longer maintains it. Arc Llama runs current
  `llama-server` builds instead.
- **vLLM-XPU:** still maturing on Arc; weaker quant support. Worth trying for
  dense >30B if you want throughput, but not yet a one-command experience.
- **Plain `llama-server` + scripts:** what most Arc owners do today. arc-llama
  is the formalisation of those scripts, with the gotchas baked in.

## UIs

Two front-ends are bundled and both talk to the same admin endpoints
(`/admin/status`, `/admin/load/{name}`, `/admin/stop/{name}`, `/admin/stop-all`):

- **Web UI** at `http://<host>:<port>/` (default `127.0.0.1:11437`). The Paper
  sidebar links Chat (`/chat`), experimental Work (`/work`), Models (`/`),
  Discover (`/#discover`), and System (`/#system`). Includes saved conversations,
  context meters, model Load/Stop controls, GPU status, and a "Stop all" button.
  Static HTML/CSS/JavaScript with bundled assets and no build step.
- **Terminal UI** via `arc-llama tui` , Textual-based. Bindings: `r` refresh,
  `l` load selected model, `s` stop selected, `S` stop all, `q` quit. Run it
  alongside `arc-llama serve` (or against a remote one with `--server`).

The web UI supports light and dark themes and adapts to desktop and mobile.

## Connect a frontend

The dashboard has a **Connect a frontend** button that opens a guided
integration panel for three choices — Open WebUI, Ollama, and any
OpenAI-compatible client. The panel is copy-only: it shows the exact values
to paste (derived from your configured host/port) with copy buttons, checks
whether Ollama is reachable locally, and lists your already-registered
upstreams. It never sends credentials anywhere and never signs in to or
modifies an external Open WebUI account.

- **Open WebUI** — Shows the exact Base URL (`http://127.0.0.1:11437/v1` by
  default) with a copy button, plus API-key guidance (any non-empty string
  works for loopback calls; remote clients need a valid key once client keys are configured). If the server binds all interfaces, the panel also notes which
  address to substitute when connecting from another machine.
- **Ollama** — Explains the existing `arc-llama upstream add` flow and
  provides a copyable command; registered upstreams are never overwritten.
- **OpenAI-compatible client** — Shows the OpenAI base URL and a copyable
  `curl` example (POSIX and Windows variants) that exercises
  `/v1/chat/completions`.

The data comes from a read-only `GET /admin/integration` endpoint (admin
token-gated like the other admin reads). Everything works offline: the
panel uses no external assets and only probes the local Ollama default
address.

## Container

A Dockerfile is included that builds llama-server with the SYCL backend
(FP16 math path on by default) and installs arc-llama in a single image:

```bash
# Build (generic: JIT-compiled device code, works on any Intel GPU)
docker build -t arc-llama:latest .

# Build with AOT device code for your GPU generation — kills the ~20s SYCL
# JIT recompile every cold start pays (Battlemage can't use the JIT cache):
docker build --build-arg GGML_SYCL_DEVICE_ARCH=bmg-g21 -t arc-llama:bmg .  # B-series
docker build --build-arg GGML_SYCL_DEVICE_ARCH=acm-g10 -t arc-llama:acm .  # A770/750/580

# Run (GPU access required)
docker run --rm -it \
  --device /dev/dri:/dev/dri \
  --group-add video --group-add render \
  -p 127.0.0.1:11437:11437 \
  -v $HOME/models:/models:ro \
  arc-llama:latest
```

The entrypoint auto-runs `arc-llama init` on first launch if no config exists,
then starts `arc-llama serve`. Mount your own `config.toml` for full control:

```bash
docker run ... \
  -v $PWD/config.toml:/root/.config/arc-llama/config.toml:ro \
  arc-llama:latest
```

## Open WebUI

[Open WebUI](https://github.com/open-webui/open-webui) is a self-hosted ChatGPT-style interface. arc-llama speaks the OpenAI API, so they wire together directly.

### One command with docker compose

```bash
# GGUF models from $HOME/models; Open WebUI at http://localhost:3000
docker compose up

# Or point at a different model directory
MODELS_DIR=/mnt/data/models docker compose up
```

The first time you open `http://localhost:3000` you'll create a local admin account. arc-llama's models appear automatically in the model picker.

### Manual (bare-metal `arc-llama serve`)

1. Run `arc-llama serve` (listening on `127.0.0.1:11437` by default)
2. In Open WebUI → **Settings → Admin Panel → Connections**, add an OpenAI connection:
   - **Base URL:** `http://127.0.0.1:11437/v1`
   - **API Key:** any non-empty string for loopback access; remote clients need a valid client key or admin token once client keys are configured
3. Models appear immediately in the chat model picker.

If Open WebUI and arc-llama are on different machines, replace `127.0.0.1` with the host IP and run `arc-llama serve --host 0.0.0.0` (or set `ARC_LLAMA_HOST=0.0.0.0`).

## LMStudio

LMStudio's local server (port 1234 by default) exposes an OpenAI-compatible API. Add it as an arc-llama upstream and its models appear alongside your local Arc models in a single endpoint — useful for running a second model on a CPU or a different GPU while your Arc card handles local GGUF inference.

```bash
# LMStudio running on the same machine
arc-llama upstream add lmstudio http://127.0.0.1:1234

# LMStudio on the host from inside a Docker container
docker compose exec arc-llama arc-llama upstream add lmstudio http://host.docker.internal:1234
```

LMStudio models appear in `/v1/models` with `owned_by: "upstream:lmstudio"` and requests are proxied transparently — no local llama-server is started for them.

To point Open WebUI (or any other client) at arc-llama only, and let it discover both local Arc models and LMStudio models through the same `/v1` endpoint, no extra configuration is needed — the model list is already merged.

## Path to 1.0

The core inference path is in place. The remaining work is focused on making
the first-run experience predictable, expanding real-hardware validation, and
defining the compatibility promises that begin with 1.0.

- [x] Hugging Face GGUF download and local model registration.
- [x] Streaming OpenAI-compatible responses.
- [x] Portable Vulkan runtime installation and optional SYCL support.
- [x] Model benchmarking and measured recipe autotuning.
- [x] Background autotuning that yields to real requests.
- [x] Container and Open WebUI integration.
- [ ] Polish the one-command first-run experience for Intel Arc.
- [ ] Validate clean installation and inference on consumer Arc GPUs.
- [x] Define the supported OpenAI API and configuration compatibility contract.
- [x] Harden remote-access defaults and security documentation.
- [x] Clarify experimental and optional features before 1.0.
- [ ] Improve diagnostics for model-startup and GPU-runtime failures.
- [x] Complete a repeatable release-candidate validation checklist.
- [x] Record native Linux and Windows validation on Arc B-series and release 1.0.

The unchecked items will be linked to public tracking issues as they are
opened. Multi-GPU support remains available for testing but is not a blocker
for the initial single-GPU 1.0 release.

See the [compatibility contract](docs/compatibility.md), [GPU setup
guide](docs/gpu-setup.md), [remote-access and
security guidance](docs/security.md), [upgrading and rolling
back](docs/upgrading.md), and [release-candidate
checklist](docs/release-checklist.md) for the concrete promises and validation
matrix. The detailed implementation sequence and release gates are in the
[1.0 release plan](docs/1.0-plan.md).

## Contributing

PRs and issues welcome. The most useful contributions today are:

1. Confirming or fixing PCI device-ID → arch mappings for your card. If
   `arc-llama gpus` shows `unknown` for a working Arc card, please open an
   issue with `lspci -nn` output.
2. Reporting architectures where the default SYCL env profile crashes or
   underperforms.
3. Trying the smoke tests on hardware other than the maintainer's Battlemage
   B60 development box.

## Support

This project is free and I don't ask for anything. If it's useful to you,
a star on the repo is appreciated, and if you want to follow along with
other things I'm building, you can find them under
[@offbyonebit](https://github.com/offbyonebit).

If something fails, run `arc-llama report` or click **Report a problem** on
the System page. Questions and setup stories are welcome in
[Discussions](https://github.com/offbyonebit/arc-llama/discussions).

Follow [@OffByOneBit01](https://x.com/OffByOneBit01) on X (Twitter) for
development updates. Share feedback there, including how Arc Llama works on
your hardware.

If you'd like to support development, you can [sponsor me on GitHub](https://github.com/sponsors/offbyonebit).

## License

MIT , see [LICENSE](LICENSE).


### Tune MTP speculation on your hardware

This improvement was inspired by [DeepSeek's DeepInfer](https://github.com/deepseek-ai/DeepInfer)
and its confidence-scheduled speculative decoding. Arc Llama applies that tuning
principle through llama.cpp's native MTP controls. Credit for the inspiration
belongs to the DeepSeek team. Any credited performance gain must be supported
by local measurements on the stated hardware and workload.

For a registered model with embedded MTP heads or a configured MTP sidecar:

```bash
arc-llama speculative MODEL --tune-mtp --dry-run
arc-llama speculative MODEL --tune-mtp
# Use a representative local prompt; save measurements as JSON:
arc-llama speculative MODEL --tune-mtp --prompt-file task.txt --json > mtp-results.json
```

Run this while the GPU is idle. This opt-in sweep uses the running Arc Llama
server and may take several minutes, restarting the model between recipes.
It tests draft lengths 1–4, then confidence thresholds at the fastest length.
Each recipe gets five uncached repeated requests after warmup, using greedy
sampling and seed 42 to hold the generated workload constant; output hashes
must match before a speedup is accepted. The report
includes median decode speed, complete request time, prompt processing time
(when supplied), and token-weighted draft acceptance (unknown when omitted by
the engine). The default prompt is a Python coding task; use `--prompt-file`
to measure your workload. Prompt processing time is not a streamed TTFT measurement.

A winner must improve both decode and request throughput by at least 5% against
the original recipe and target-only inference, then pass fresh confirmation.
Target-only may win when speculation costs more than it saves. Otherwise the
original settings are restored, including confidence flags and sidecar settings.
MTP tuning trials temporarily persist recipes; interruption and
errors trigger rollback. Do not edit recipes or run another tuner during a sweep.
This does not run in background autotuning and does not guarantee a speedup on
other prompts. `--repeats` increases sampling; `--gen-tokens` changes response length.
Use `--min-speedup` to raise the threshold above 0.05.


Local validation on 2026-10-20 (Arc Pro B60, Qwen3.8-27B UD-Q4_K_XL): the
sweep exercised real MTP, confidence thresholds, acceptance telemetry and
rollback. Some candidates measured faster, but an exploratory winner failed
fresh confirmation. A subsequent greedy, fixed-seed run produced different
output hashes even across identical requests on this SYCL runtime, so the
strict comparison guard rejected the candidates. The original draft length 3
and effective confidence 0.75 were restored. No additional verified speedup
is claimed for this validation; DeepSeek is credited for the tuning approach.

The model watchdog checks ready local llama-server processes every 60 seconds,
using a 2-second HTTP timeout. It skips active inference (including benchmark
requests), model loads, tuning and GPU resource leases, and checks again after a
probe before stopping anything. Three consecutive failed health checks, or an
exited process, triggers a restart with the existing launch plan. A successful
health check resets the failure count. `/health` cannot detect an empty reply
when the runtime still reports healthy; this is process/health recovery, not
validation of generated answers.

Recovery attempts back off for 60, 120 and 240 seconds. After three attempts in
one hour, further automatic recovery pauses until you explicitly stop and load
the model (or restart Arc Llama). Recovery failures and the pause reason appear
on the model card. Set `[server] watchdog = false` in config and restart Arc
Llama to disable all watchdog probes and restarts. Recovery history is local to
the running router, not persisted across restarts. Long-running B60 soak tests
on Linux and Windows are still required before shipping this feature.

### Chat from a phone

Run `arc-llama serve --lan` and open **System → Use Chat from your phone** on
this computer. The panel shows addresses for the actual bind interface and a QR
code for each address. It includes a Tailscale adapter when one is present.
Once API keys are on (`--lan` creates one), each code also carries a key named
`qr` after the `#`, which the browser never sends to the server. Scanning opens
Chat signed in; the phone keeps the key and clears it from the address bar.
Anyone who can see the code can sign in too, so treat it like the key itself.
`arc-llama keys revoke` on the `qr` key signs those phones out, and the next
code gets a fresh key. The admin token is never in the code. Connect the phone
to the same LAN or Tailscale network. Virtual adapters for WSL, Hyper-V and
Docker are left out because a phone cannot reach them.

Address discovery reads local adapter configuration (Linux interface ioctl and
`/proc/net/if_inet6`, or Windows `Get-NetIPAddress`); it does not send probes or
perform DNS lookups. The CLI uses the same discovery. A specific bind IP shows
only that address; wildcard IPv4 and IPv6 binds show addresses in that family.
No QR appears for a loopback-only bind. Addresses describe configuration, not a
measured phone-to-server connectivity test.

Chat includes a manifest and 192/512-pixel icons for a standalone home-screen
window. Use **Share → Add to Home Screen** on iPhone, or **Install app / Add to
Home screen** in the Android browser. Promoted PWA installation requires HTTPS
(or localhost on the same device); an HTTP LAN address still opens Chat but
may only offer a shortcut. To install over the network, open your trusted HTTPS
reverse-proxy/Tailscale Serve address. The panel does not configure TLS or guess
a proxy hostname. No service worker or offline API cache is added.

Install behavior references: [MDN PWA installability](https://developer.mozilla.org/en-US/docs/Web/Progressive_web_apps/Guides/Making_PWAs_installable)
and [Tailscale Serve HTTPS proxy](https://tailscale.com/docs/reference/tailscale-cli/serve),
accessed 2026-11-16. QR rendering uses the locally vendored MIT-licensed
qrcode-generator 1.4.4; its original header and license are in `static/vendor`.

The System page's **Connect a frontend → App recipes** tab includes Continue,
Cline, Zed, SillyTavern, AnythingLLM and Jan. Examples use the current loaded
chat model, falling back to a configured chat model (or a labeled placeholder).
Refresh details after switching models. All six use the OpenAI-compatible API;
Continue has YAML, Zed has a settings block when its context is known (otherwise
form values), with its API key entered separately in the provider UI. Apps
configured through forms have copyable field values
rather than an invented import format. Each recipe links its current official
setup docs. Replace the key placeholder using the localhost/LAN guidance in the
panel; no actual key is included in a recipe. Custom frontend capabilities still
depend on the chosen model.
