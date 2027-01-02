# Using Arc Llama

## Quick start

The guided launcher has been available since 1.1. Open the guided browser setup:

```bash
# Linux — pipx (Ubuntu/Mint/Debian: sudo apt install pipx; Fedora: sudo dnf install pipx; Arch: sudo pacman -S python-pipx)
pipx install arc-llama

# Or uv (curl -LsSf https://astral.sh/uv/install.sh | sh && source "$HOME/.local/bin/env")
uv tool install arc-llama

# Or pip inside a virtual environment (Linux)
python3 -m venv .venv && .venv/bin/pip install arc-llama
# Windows (PowerShell):
# py -m venv .venv; .\.venv\Scripts\pip install arc-llama

arc-llama start
```

If your shell says `arc-llama: command not found`, run `pipx ensurepath` (or
`uv tool update-shell`) and open a new terminal. `python -m arc_llama` only
works inside the virtual environment from the third option.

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
pipx install arc-llama   # or: uv tool install arc-llama (or pip inside a venv)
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
# 1. Install (Linux: pipx or uv; or pip inside a virtual environment)
pipx install arc-llama
# Or: uv tool install arc-llama
# Or: python3 -m venv .venv && .venv/bin/pip install arc-llama
# Windows (PowerShell):
# py -m venv .venv; .\.venv\Scripts\pip install arc-llama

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

## Updating llama.cpp safely

New portable installs default to llama.cpp **b12986**. If you stay on oneAPI 2026.1 for SYCL, use `--runtime-version b12243`.
Linux SYCL needs the oneAPI 2026.2 runtime: install the versioned 2026.2 packages beside 2026.1, then point `paths.oneapi_setvars` at its `setvars.sh` if your shell already sources 2026.1.
Windows needs nothing extra beyond a current Arc driver: 32.0.101.8860 or newer (Arc Pro driver: 32.0.101.8976 or newer). Older drivers often still work, but update first if SYCL shows no device.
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

### Builds Arc Llama won't install

Arc Llama carries a short list of llama.cpp builds that are known to break on
Arc. It won't download one, and `arc-llama doctor` warns if you already run one.
Right now the list is:

- **Windows SYCL b13039 and newer.** MoE models such as Ornith and Qwen 35B-A3B
  crash while they warm up ([llama.cpp #34214](https://github.com/ggml-org/llama.cpp/issues/34214),
  reported on an Arc B580, no fix yet). Arc Llama blocks these builds on every
  Arc card to be safe. Until it's fixed, `arc-llama runtime update` and
  `--runtime-version latest` on Windows SYCL stop with an error instead of
  installing one, and your current runtime stays as it is. The pinned default
  build, Vulkan and Linux aren't affected.
- **Windows SYCL b12244 to b12299.** These ran on the CPU without saying so.

To try a blocked build anyway, add `--allow-known-bad` to `runtime update`:

```bash
arc-llama runtime update --backend sycl --allow-known-bad
```

It still has to pass the flag check and the canary before it switches, and
`arc-llama runtime rollback` undoes it. The canary uses your smallest model, so
a pass doesn't prove MoE models load. `install-runtime` has no override.

The list ships inside Arc Llama and is never fetched online. Once llama.cpp
fixes the crash, a later Arc Llama release lifts the block: upgrade with
`pipx upgrade arc-llama`, `uv tool upgrade arc-llama`, or (inside a venv)
`pip install -U arc-llama`, then run `arc-llama runtime update`.

## Thinking models

The **Think** checkbox beside the chat composer adapts to the selected model's
chat template and remembers its choice per chat. It defaults on, preserving the
model's configured behavior:

- Templates with `enable_thinking`: **Think** unchecked sends both
  `enable_thinking: false` and `reasoning_effort: "none"`.
- Templates with `reasoning_effort` or `reasoning_strength` that support
  `"none"`: **Think** unchecked sends `reasoning_effort: "none"`.
- Templates with `reasoning_effort` or `reasoning_strength` without `"none"`
  (such as gpt-oss and Muse Glimmer): the switch is labeled **Think less**
  (unchecked by default); checking it sends `reasoning_effort: "low"`.
- Models without thinking controls in their template hide the switch.

Ollama `/api/chat` and `/api/generate` requests also translate `think`
(`true`, `false`, or an effort level such as `"low"` or `"none"`) the same
way. Work mode and model recipes are unaffected.

After a runtime update, rollback or a model's runtime/backend change, its next
load runs two short greedy correctness prompts for chat models. Embedding and
reranking models are excluded. An existing installation first
records an observed baseline; an ordinary reload does not repeat the check.
Failures leave the model running and show a warning with the build on its card
and in `arc-llama doctor`, with `arc-llama runtime rollback` as a recovery option.
The check never rolls back automatically. Set `runtime_self_check = false` in
`[server]` to disable these prompts (default `true`). Results are saved in the
state directory; these simple checks are not a general model-quality test.

<a name="starting-at-windows-login"></a>
## Starting at login

Use the current Python environment and config to register login startup (Task
Scheduler on Windows, `systemd --user` on Linux):

```bash
arc-llama autostart enable
arc-llama autostart status
arc-llama autostart disable
```

On Windows, the task starts `serve` at your next login for your user, with no
elevated run level or password. `--config PATH` before `autostart` selects
another config; each user/config pair has its own task. Status shows the
registered command. Disable removes only this command's task; a server already
running continues until stopped. Task Scheduler keeps the startup command
inspectable without a Startup-folder shortcut.

Windows startup prefers the current environment's `pythonw.exe`. If it is absent,
Windows PowerShell starts the same Python with a hidden window and waits for
the server. Output goes to the log path printed by enable, under the state
directory's `autostart` folder. Relative paths use the config folder when it
exists.

On Linux, `autostart` writes and manages `~/.config/systemd/user/arc-llama.service`
(or the active `XDG_CONFIG_HOME` systemd user unit path). Use `arc-llama systemd`
to print or write a unit file with a custom service name or description.

## Keeping long chats usable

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

## Context budgets and interrupted answers

The chat meter includes the reply token limit (1024 by default). Change it in
**Settings → Chat preset → Reply token limit**. For a resident local text model
(llama.cpp via `/props`, `/apply-template` and `/tokenize`; B-Line via
`/v1/models` and `/v1/messages/count_tokens`), Arc Llama reads its actual
per-slot context, including parallel inference limits.
An exact over-budget request offers compaction or settings changes before
generation. The saved transcript stays intact.
Upstream models, images, unloaded models, and runtimes without counting endpoints
show an explicitly approximate budget; image token costs depend on the projector.
Counting never loads a model or sends chat text to an external upstream.

Stopped and interrupted answers retain their partial text and reasoning, with a
status label that survives reopening and exporting the chat. A disconnected or
unfinished stream is marked interrupted; it is not presented as a completed answer.

Local requests have deadlines after model loading completes:

```toml
[server]
inference_first_response_seconds = 600.0  # first streamed bytes, or a whole answer without streaming
inference_stream_idle_seconds = 120.0     # gap between subsequent chunks
```

Set either value to `0` for an intentional unlimited deadline. Long prefills use
the first-response allowance; active streams can run longer than either deadline.
A timeout closes the backend request and releases its request/resource counters,
so a later request can proceed. Connection establishment has a separate 10-second
limit. A request without streaming has to finish within the first-response allowance.

With streaming on, a request that's quiet for 15 seconds (a model load, a long prompt, a
turn in the queue) gets a comment line every 15 seconds, so coding tools don't take the
silence for a lost connection. An error after that arrives inside the stream as
`data: {"error": ...}`, and Claude apps get Anthropic's `ping` and `error` events instead.
Ollama's `/api` paths have no such line and stay quiet.

When an app hangs up, its request is dropped and the model stops writing. A model that
was loading for it keeps loading, so the next try is quick.

Loading a model has its own budget: reading the weights and, on the first load
after a runtime install or update, compiling GPU kernels. It's 300 seconds by
default. A big model on a slow drive (a USB disk) can need more:

```toml
[server]
model_load_seconds = 600.0  # also the canary's budget in `runtime update`
```

## Choosing a model download disk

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

## Chat from a phone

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

The phone keeps its chats in its own browser. They are not saved on the
computer, and the computer's saved chats don't show on the phone. Browsers give a
site about 5 MB. When that fills up, the biggest photos are dropped from the
phone's saved chats, and once text alone fills it, the page says that new
messages are not being saved. See
[Security](security.md#api-keys-and-lan-mode) for sharing one history with a
device you trust.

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

## Model watchdog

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
the running router, not persisted across restarts. Watchdog recovery is covered
by automated tests; long-running B60 soak results are not yet recorded.

## Uninstalling

1. Stop any running `arc-llama` server and disable login startup if you turned it on:
   - **Windows:** `arc-llama autostart disable`
   - **Linux:** `arc-llama autostart disable` (or `systemctl --user disable --now arc-llama.service`, then remove `~/.config/systemd/user/arc-llama.service` and run `systemctl --user daemon-reload`)
2. Remove the package:
   - **pipx:** `pipx uninstall arc-llama`
   - **uv:** `uv tool uninstall arc-llama`
   - **pip / virtualenv:** `pip uninstall arc-llama` (or delete the `.venv` folder)
3. *(Optional)* Delete leftover configuration, data, runtimes and downloaded models:
   - **Config:** `~/.config/arc-llama` on Linux (`$XDG_CONFIG_HOME/arc-llama`), or `%APPDATA%\arc-llama` on Windows.
   - **State (chats, Work jobs, harnesses, installed runtimes, caches):** `~/.local/state/arc-llama` on Linux (`$XDG_STATE_HOME/arc-llama`), or `%LOCALAPPDATA%\arc-llama` on Windows.
   - **Models:** the folder configured as `paths.models_dir` (defaults: `~/.local/share/arc-llama/models` on Linux, `%LOCALAPPDATA%\arc-llama\models` on Windows). Keep this folder if you want to reuse your `.gguf` files later. On Windows, the default `models` folder sits **inside** `%LOCALAPPDATA%\arc-llama`, so move or spare `models` before deleting the state folder.

Uninstalling the package leaves these folders intact so upgrading or reinstalling keeps your settings and chats.
