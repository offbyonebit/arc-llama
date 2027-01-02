# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and package versions follow [PEP 440](https://peps.python.org/pep-0440/).

## [Unreleased]

### Changed
- License switched from MIT to Apache-2.0 starting in 1.4. Releases 1.3.2 and older stay under MIT.
- When a chat interrupts auto-tune, the model is loaded again with its old settings right away, so
  the next message doesn't wait for it. Auto-tune then leaves that model alone for 30 minutes, then
  2 hours, then 12 hours. "Tune now" doesn't wait.
- On laptops with only integrated Intel graphics (Lunar Lake, Panther Lake, Arrow Lake, etc.),
  Windows and Linux detection now reports them with VRAM left empty (ignoring shared-memory
  sizes reported by the registry or `clinfo`) instead of saying no Intel GPU was found or
  listing shared RAM as dedicated VRAM. `init`, `run`, `doctor`, and the setup page explain
  that integrated GPUs aren't tuned for yet and how to pick a small model manually.

### Added
- B-Line warns on Linux kernel 7.0 (`doctor` and install plan) about Battlemage
  `UR_RESULT_ERROR_DEVICE_LOST` resets, explains that crash when seen in B-Line's log, and stops
  automatic restarts after the second consecutive `DEVICE_LOST` crash.
- Arc Pro B65 and B70 detection with the `bmg-g31` build target and 32 GB VRAM size.
- Panther Lake and Wildcat Lake integrated GPU detection with conservative defaults.
- Muse Glimmer 1.5 30B as a second model for [B-Line](https://github.com/nxtlvlyt/b-line) by nxtlvltech, next to
  Qwen4 35B on the Discover page, or with `arc-llama add muse-glimmer-1.5-30b-24gb --engine bline`. It needs a 24 GB
  Battlemage card, 16 GB of memory and about 43 GB of disk space on Linux with Docker. See `docs/b-line.md`.
- **Update B-Line** and **Remove B-Line** on the Discover page, also as `arc-llama install-runtime --engine bline` and
  `arc-llama runtime remove bline`. Only versions that were tried with Arc Llama are offered or started, from a signed
  list that can grow without a new Arc Llama.
- Hardening for B-Line: model files that changed are checked again before a start, tool and answer formats are read more
  strictly, and the question before an install says more.
- `arc-llama runtime remove TAG`, `arc-llama runtime clean`, runtime sizes, and a System page Remove
  button with confirmation. Keeps the current, rollback, model-pinned, and running-server runtimes,
  only deletes managed folders inside the `runtime` directory, and leaves files intact on Windows lock errors.
- Added `POST /v1/messages/count_tokens` (with `x-api-key` support and estimate fallback without loading unloaded models),
  `GET /v1/models/{id}` (supporting slash-containing model IDs), and `POST /v1/responses` streaming pass-through.

### Fixed
- Auto-tune now re-measures close wins (within 20%) with forced reloads of both settings, compares medians against a
  5% minimum real gain, and reports `"no real difference, kept yours"` instead of adopting run-to-run noise.
- On Windows, model servers now run inside a kill-on-close Job Object so force-closing Arc Llama does not leave the
  engine holding GPU memory, and port-in-use errors detect unmanaged leftover `llama-server`/B-Line processes by PID
  with an admin endpoint to stop them.
- Cancelling or timing out a helper install, stopping Arc Llama during an install, or hitting a LibreOffice/document
  conversion timeout now terminates the entire child process group so no background processes remain running.
- Model server logs now rotate in place while running (keeping at most 3 backups instead of 4, copying to `.log.1` and
  truncating through the open handle with no zero-byte gap), the Windows login log rotates on startup, and log tails
  read only the end of the file with bounded memory.
- `/v1/messages` now ignores harmless unknown client extras (while still rejecting `thread`, `mcp_servers`, and `container`),
  passes assistant `thinking` blocks as `reasoning_content`, drops `redacted_thinking`, folds mid-history `system` messages
  into user turns, returns thinking blocks in both non-streaming and streaming replies without doubling `reasoning_content`
  and `reasoning`, and extracts text from inline text or base64 PDF `document` blocks (including inside `tool_result`).
- In Work, each tool approval now has its own ID so a failed Allow/Don't Allow click comes back with the error for retry,
  an expired approval says the agent stopped waiting with a Close button, a late duplicate click cannot approve a later
  command, and deleting a saved Work session asks for confirmation and reports failures (including `deleted: false`).
- Applying model settings that reload the model now finishes with `"Loaded with the new settings."` or shows the
  reload failure reason with a `"Go back to the old settings"` button that restores the last running settings and reloads.
- Links in answers now open in a new tab (keeping `#` anchors and `mailto:` links in place), and code copy buttons
  in Chat and Work use the same fallback when the Clipboard API is unavailable or blocked and show `"Copy failed"` if copying fails.
- Long thinking and long answers no longer slow down the chat page while streaming: thinking and answer text are
  tracked incrementally and painted once per frame, with a synchronous final render on completion, Stop, or error.
- Apps now show the real reason when a request fails, such as "Unknown model" or "too big", instead of a blank or
  "undefined": `/v1` errors have OpenAI's `error.message`, `type` and `code` (`detail` stays where it was),
  `/v1/messages` errors have Anthropic's shape, and Ollama's `/api` errors are plain text.
- Coding tools and other apps with streaming on no longer sit in silence while a model loads, a request waits its turn
  or a long prompt is read: after 15 quiet seconds Arc Llama starts the answer and sends a small "still working" line
  every 15 seconds (Anthropic's `ping` for Claude Code, also during a long tool call). An error after that point comes
  inside the stream, because the 200 is already out. Ollama's stream has no such line, so nothing changes there.
- When an app hangs up or gives up on an answer, the model stops writing at once, also without streaming and before
  the first word, so the next request doesn't wait behind an answer nobody reads. A model that was loading for it
  keeps loading.
- An answer without streaming that takes too long, or an engine that stops halfway, now gives a clear 504 or 502
  instead of a bare 500. The limit is now `inference_first_response_seconds` (600 by default, 0 means no limit), so if
  you lowered that setting, raise it again when long answers without streaming get cut off.
- Importing from Ollama on Linux now checks standard system model folders (`/usr/share/ollama/.ollama/models`,
  `/var/lib/ollama/.ollama/models`, `/var/lib/ollama/models`, `/var/lib/ollama`, `/var/snap/ollama/common/models`),
  handles locked folders without crashing, and gives group-appropriate permission hints or `--root` guidance.
- `arc-llama systemd` and Linux `arc-llama autostart enable|status|disable` now pass and quote `--config`,
  check `systemctl --user show -p UnitPath` before using `$XDG_CONFIG_HOME`, mention `loginctl enable-linger`,
  and only modify or remove Arc Llama-managed unit files.
- When no Intel Arc GPU is detected inside WSL, `init`, `run`, `doctor`, and the setup page now hint to install
  Arc Llama on Windows and explain how to reach it (`networkingMode=mirrored` or `serve --lan`).
- Four dashboard message bugs: redraw model cards when `correctness_check` changes, report delete failures and
  leftover files in Disk usage, show clean chat imports as a system note instead of an error, and show `SYCL device`
  only for SYCL cards (otherwise `Backend: Vulkan`, omitted for custom `llama_server`).
- Chat image attachments are now resized in the browser to at most 2048 px (JPEG, or PNG when transparent,
  converting WebP as well), and token budget requests send empty `image_url` placeholders while staying estimated.
- Odd inputs (non-finite/huge numbers such as `Infinity` and `10**400`, non-ASCII tokens, invalid UTF-8 JSON bodies,
  and stray or malformed session files) now return clear 4xx responses (or skip/log the bad session file) instead of 500s.
- Broken, slow, or missing-package MCP servers no longer block or crash Arc Llama startup: each starts in a
  background owner task and appears on the System page with its error and a Retry button.
- The weekly published-wheel smoke workflow now covers Windows and Python 3.10/3.14 (removing the 3.11+
  `hashlib.file_digest` call), and CI checks all browser and static JS/MJS scripts with a glob loop.
- Saving settings no longer undoes changes made to `config.toml` while Arc Llama was running: edits
  by hand, a runtime update, a model added from another terminal, or a finished `arc-llama tune`.
  Options given to `serve` or `start` for one run are no longer saved either.
- An upstream that is switched off no longer adds 5 seconds to every message. Only the first try after
  start is waited for. A model that is new on an upstream is found right away.
- Two upstreams without a name keep their own addresses and models when the config is saved.
- In LAN mode on Windows, auto-tune, the built-in agent and `arc-llama agent` reach Arc Llama again.
- A model you add gets a context that passes Arc Llama's own memory check, counting its vision file,
  a draft model and the SYCL buffer. If the vision file leaves no room on the card, it stays in
  normal RAM (images are slower). A refused load now names the largest context that would fit.
- Context memory sizing for Muse Glimmer and Flint now accounts for their sliding-window layers.
- Unknown GPU `arch` values in `config.toml` now fall back to `unknown` instead of stopping the app,
  while keeping the original value when saved.
- Changing one model setting in the web panel now keeps `parallel`, `idle_unload_minutes`, and any
  other untouched settings instead of resetting them to defaults. Clicking Apply with no changes
  now says "Nothing to change." without sending a request.
- Split GGUF models now count every shard across sizes, draft pairing (including split drafters),
  missing-model pruning, and auto-tune fingerprints.
- VRAM checks now count standalone DFlash drafter weights and KV cache, MTP tuning prompt files
  accept UTF-8 BOMs and report invalid UTF-8 clearly (and fdinfo reads tolerate non-UTF-8 bytes),
  and the serve banner no longer guesses `bmg-g21` for unknown Battlemage GPUs.
- On Windows with Vulkan, Arc Llama now defaults `GGML_VK_KEEPALIVE=30` (unless already set) to
  help prevent the Intel driver from evicting idle models off the GPU when no display is attached.
- `restore_checkpoint` now restores file by file instead of deleting top-level folders, keeping
  nested skipped folders (`build`, `node_modules`, `.git`), files listed in the manifest but not
  copied, and Arc Llama's own state folder intact, and reports which folders were left untouched.
- Agent checkpoints now copy symlinks without following them, skip files over 50 MB (reporting
  them and keeping them intact on restore), enforce a 500 MB global cap without deleting the copy
  just made, clean up old snapshots across all runs at startup, remove partial copies on failure,
  create snapshots off the main event loop, and ignore non-numeric entries when listing a run.
- First-run setup, `arc-llama setup`, and `arc-llama run` now check that the runtime can see an
  Intel GPU before downloading model weights, and point to the right Vulkan driver package
  (Ubuntu/Debian, Fedora, Arch, Windows) or Linux `/dev/dri/renderD*` permissions when missing.
  Probe crashes, timeouts, or unrecognized output do not block setup.
- `arc-llama serve`, and the service that runs it, now start on a PC that only has B-Line models.
  They used to stop with "llama-server binary not found".
- When multiple Intel Arc GPUs are detected during initial setup, Arc Llama now enables the
  Battlemage or Alchemist card with the most VRAM (ties go to the first slot). Existing configs
  are unchanged.
- Requests to Arc Llama, local model servers, Ollama, and OpenCode on this computer now bypass
  system proxy settings (and OpenCode receives loopback hosts in `NO_PROXY` alongside any
  existing entries), while keeping proxies for internet downloads and remote hosts.
- Stopping a Work task, losing its connection, or reopening a session no longer discards the
  change list and Undo backup: the server sends the run ID as the first stream event, closes the
  runner and saves the change summary on stop or disconnect, exposes `GET /v1/agent/{run_id}/changes`,
  refreshes Undo availability when reopening a session, and warns before closing the page while a
  task is running.
- On a remote browser's first visit without a saved API key, concurrent requests that receive `401`
  now wait for the same key prompt and retry once each, so the model list loads without needing a
  page reload.
- In Work, a failed Undo request no longer hides the Undo button permanently; it shows the error
  alongside Undo so you can retry (including after a reload). Reloading right after a successful Undo
  now reports that files were restored instead of claiming the backup is gone.
- System readiness now displays the enabled GPU instead of always showing the first detected card
  when that card is turned off.
- The built-in agent now runs synchronous tools and shell commands off the event loop, decodes
  command output as UTF-8 with replacement, kills the entire command process group on timeout,
  Stop, or Ctrl+C, and lets in-flight file edits finish on Stop so Undo captures them.
- The runtime update canary now adds extra load time based on total model size (all split GGUF
  shards at 50 MiB/s) on top of `server.model_load_seconds` when no explicit timeout is given.
- Non-llama.cpp engines that send token counts now show an estimated `~` decode speed (timed from
  first token, kept separate from exact `timings` measurements, and omitted when a reply arrives
  all at once). Engines without token counts show no speed, and estimated context counts show `~`.
- When a model loads on the CPU or the wrong GPU, `/admin/status`, the model card, model details,
  and Chat (once per load) now show the warning with a next step (`System` or `arc-llama doctor`).
  Models explicitly configured with `n_gpu_layers = 0` are not warned, and the warning clears on
  the next clean load.
- Linux install docs now lead with `pipx install arc-llama` and `uv tool install arc-llama` (with
  distro install commands for `pipx`/`uv`, PATH help, and extras/upgrade commands), keeping `pip`
  inside a venv as the third option.

## [1.3.2] - 2026-12-28

Security fixes, and B-Line as a second engine on Linux. **Update if other devices can reach
Arc Llama**: LAN mode, Docker, or any `server.host` other than this machine. The browser fixes
matter on any PC. 1.3.1 and older are affected. If people you don't fully trust could reach it,
also change the admin token after updating: remove `admin_token` from `config.toml` (or change
`ARC_LLAMA_ADMIN_TOKEN`) and restart.

### Added
- [B-Line](https://github.com/nxtlvlyt/b-line) by nxtlvltech as an engine next to llama.cpp, for
  Battlemage cards with 24 GB on Linux with Docker. The Discover page offers Qwen4 35B on it:
  it shows the size and your free space, asks, then downloads with progress and a cancel button.
  Or use `arc-llama add qwen4-35b-a3b-24gb --engine bline`. The version is pinned and every model
  file is verified. `docs/b-line.md` has what it needs, its limits and how to remove it.

### Security
- The built-in agent (`POST /v1/agent`) now always needs the admin token, like the rest of the
  agent API. API keys are for chat and inference only.
- Saved chats (`/v1/chats`) need the admin token too, unless the request comes from the computer
  running Arc Llama. Saved agent chats hold the file contents the agent read.
- Requests from other websites open in a browser on this computer are refused, so they can't use the
  loaded model that way. Reading saved chats and getting the admin token are closed to websites
  too. If you use a web app from another address straight from the browser, add that address to
  `ARC_LLAMA_CORS_ORIGINS`.
- A damaged or unreadable `api-keys.json` no longer opens the server to remote callers, and is no
  longer overwritten. Restore it, or delete it and create new keys.
- Keys revoked with `arc-llama keys revoke` stay revoked when a running server stops.
- The API key check no longer depends on request headers.
- PDF and Office uploads are only taken in after the login is checked, up to 50 MB.
- `arc-llama support-bundle` hides credentials everywhere in the config, not only in a few fields,
  and leaves out a config it can't parse.
- The agent's file search stays inside the project folder.

### Changed
- Scripts that call `POST /v1/agent` must send `Authorization: Bearer <admin token>`, also from
  the same machine. Scripts on other devices that use `/v1/chats` must send it too. The bundled
  web page and the `arc-llama` commands need no change.
- Chat on a phone or another device keeps its history in that browser. It no longer lists the chats
  saved on the server and no longer saves there. Nothing already saved is deleted. The same goes
  for Docker's published port, and for this computer's own browser under any address other than
  `127.0.0.1` or `localhost`. Chats that browser had already opened stay in it. To give a device
  you fully trust the shared history, sign it in with the admin token: `docs/security.md` has the
  steps, which start with exporting its own chats.
- Requests to models on this computer no longer go through a proxy set in the environment.

## [1.3.1] - 2026-12-22

### Added
- `server.model_load_seconds` sets how long a model may take to load (default 300 s). A timed-out
  load now says how long it waited and which step it was on.
- `arc-llama model-runtime NAME --oneapi-setvars PATH` gives one model its own oneAPI setvars,
  for a runtime built against another oneAPI release. Other models keep the global one.

### Changed
- The runtime update canary gets the full load budget, asks with thinking off and needs a final
  "OK" answer.

### Fixed
- `arc-llama stop`, stop-all, shutdown and Ctrl+C on `serve` now end a model that is still
  loading instead of waiting for the load to finish.
- On Windows, llama.cpp's Battlemage VRAM check is off by default, so models load instead of
  failing with "0 MiB free". A value you set yourself still wins.
- Sourcing oneAPI no longer brings back GPU settings Arc Llama strips on purpose.

## [1.3.0] - 2026-12-14

### Added
- Model settings preview the memory fit of unsaved changes, and the selected model card shows how
  much VRAM headroom is left.
- Chat: a Think toggle per chat, follow-up messages queued while a reply streams (sent in order),
  .docx, .xlsx and .pptx attachments, pasted images, history search, rename, copy reply, Markdown
  export and read-aloud with on-device browser voices.
- Chat from a phone on your network: the dashboard shows local addresses with a QR code, and
  once API keys are on, one scan signs the phone in so nobody types the key.
- Qwen4 GGUFs such as Qwen4-35B-A3B load on the new pinned llama.cpp b12986.
- The daily update check is off unless you turn it on.
- `arc-llama import --from ollama|lmstudio` registers existing GGUFs without copying them.
- A wider Ollama API (`/api/chat`, `/api/generate`, `/api/tags`) and a Messages API at `/v1/messages`.
- Copy-paste setup recipes for Continue, Cline, Zed, SillyTavern, AnythingLLM and Jan.
- `arc-llama context <model>` shows a read-only context report with an expert-offload preview, and
  recipes can opt in to YaRN context settings.
- Runtime history with a guarded rollback on the System page. Known-bad llama.cpp builds are
  blocked unless overridden, and a short answer check runs once after a runtime or backend change.
- An opt-in idle unload, a watchdog that restarts an unhealthy idle server, download cancel and
  `doctor --json`. `doctor` also warns about slow PCIe links and old Windows Arc drivers.
- Windows: `arc-llama autostart` starts Arc Llama at login with no console windows.
- `arc-llama stop` unloads every model from the running server so the GPU is free, and
  `arc-llama stop NAME` unloads one. The server keeps running, `--force` stops a model that is
  still answering, and no running server is not an error.

### Changed
- New portable installs default to llama.cpp b12986. On Linux its SYCL build needs the oneAPI
  2026.2 runtime packages, which can sit beside 2026.1; `--runtime-version b12243` stays on 2026.1.
  Windows needs no extra runtime. The update nudge now suggests `arc-llama runtime update`, which
  keeps the current runtime if the new one fails its check.
- `arc-llama init --force` asks no questions. It keeps the llama-server your existing config points
  at, such as the one `install-runtime` just saved, and your workload answers, unless flags say
  otherwise.
- Windows SYCL llama.cpp b13039 and later are on the known-bad list, because MoE models crash
  while warming up on them (llama.cpp issue #34214). On Windows SYCL, `runtime update` and
  `--runtime-version latest` now stop with an error instead of installing one, and
  `runtime update --allow-known-bad` overrides. The block comes off in a later Arc Llama release
  once llama.cpp fixes it.
- VRAM estimates now count MTP drafts and their sidecar weights, SYCL staging, mixed and
  sliding-window KV caches and Qwen recurrent state, with a larger safety margin on Windows.
- Cold loads get 300 seconds before timing out (was 120).
- A long first load says it is compiling GPU kernels, in the terminal, the dashboard and first-run setup.
- Work gives OpenCode a real context limit and room for long replies: a quarter of the context,
  up to 32000 tokens.
- Config saves keep your TOML comments.

### Fixed
- Linux: `arc-llama runtime update` from b12243 to b12986 no longer refuses the new build with
  "--help did not run". Its flag check, and the one at serve start, now use `paths.oneapi_setvars`.
- `/chat?model=` preselects the model, and the LAN QR code no longer offers WSL, Hyper-V or
  Docker addresses.
- A bad YaRN setting in one model's recipe skips that setting instead of stopping the app.
- The context warning no longer fires falsely with more than one parallel slot.
- A `%` in the install path no longer breaks the systemd unit.
- Windows: stopping, unloading or switching a model sends llama-server the Ctrl+C it listens for
  instead of Ctrl+Break, which it ignored. It now shuts down cleanly instead of hanging for about a
  minute before being force-killed, and the next load in the same server is no longer about twice as
  slow. A stuck shutdown is force-killed after 15 seconds instead of 60.
- Missing model files are flagged and hidden from pickers, and unknown model names suggest real ones.
- Models added from the command line load without a restart.
- The runtime check after a change allows for the slow first SYCL answer, so a good update no
  longer suggests a rollback.
- Plain `arc-llama init` works right after `install-runtime` on a fresh machine instead of asking
  for `--force`, and keeps the runtime it saved.
- `stop`, `list`, `benchmark`, `tune` and `tui` find a server started on another port: they honor
  `ARC_LLAMA_HOST` and `ARC_LLAMA_PORT` like `serve` does, reach a `0.0.0.0` server through
  loopback, and `stop` and `list` take `--server`.
- A `config.toml` saved with a UTF-8 byte-order mark, as Notepad and PowerShell do, loads. A broken
  or non-UTF-8 config prints one line saying how to fix it instead of a traceback.
- Loading a model from the terminal UI waits out the 300 second cold-load budget instead of giving
  up at 180 seconds.
- Qwen4 35B-A3B VRAM estimates treat it like the other Qwen hybrids and count its indexer cache,
  so 1.3 no longer refuses a config that 1.2 runs.
- Install, doctor, bench and the library compatibility probes use the oneAPI `setvars` script set
  in your config, like launch does, and a SYCL runtime mismatch shows the oneAPI 2026.2 fix instead
  of "Compatibility unknown".

## [1.2.0] - 2026-11-19

### Added
- When the installed llama.cpp runtime is older than the tested b12243, `start`, `serve` and
  `doctor` say so and give the `arc-llama install-runtime` command. Nothing is downloaded or switched
  until you run it.
- Model settings have a Thinking budget box for each model: -1 is unlimited, 0 turns thinking off
  and empty clears the override. Newly registered thinking models start at 256 tokens so a reply is
  not used up by thinking. Models with thinking off, such as the first-run starter, get no budget,
  existing models keep what they had, and a `--reasoning-budget` in a model's `extra_flags` wins.
- `arc-llama bench` runs a short standard benchmark through the running server and prints model,
  GPU, backend, runtime and settings alongside prefill and decode rates. It checks short and 16K
  prompt depths when they fit the model's context, using non-repeating input followed by prose.
- `arc-llama report --text` prints a hardware report to paste into a problem report. Reports now
  include RAM, Mesa, driver-stack information and the device llama.cpp would select.
- Work offers to install Arc Llama's tested OpenCode copy even when another OpenCode is already
  available on PATH. The Hermes installer no longer labels its validated Windows support untested.

### Changed
- The portable llama.cpp runtime installed by `install-runtime`, `run`, `setup` and guided setup is
  now pinned to b12243 for Vulkan and SYCL on Linux and Windows. `--runtime-version` still lets you
  choose another build.
- New Lunar Lake models on Vulkan start with an f16 KV cache and flash attention off, matching the
  Battlemage defaults. Saved recipes and the SYCL backend keep their existing settings.
- Newly registered dense hybrid models with embedded MTP heads on SYCL start with `draft-mtp,ngram-mod`,
  a maximum draft length of 3 and a draft confidence threshold of 0.75. Hybrid MoE models and hybrid
  models on Vulkan do not get this preset automatically.
- Models with their own llama-server override use the backend that runtime provides when it does
  not support the GPU's configured backend. Device selection, oneAPI setup and `bench` follow that
  choice. Changing a model's runtime through the CLI turns flash attention on when switching an
  FA-off recipe to SYCL.
- Prompt-cache RAM defaults to a quarter of system RAM, up to 8 GiB, and context checkpoints default
  to 8 when the runtime supports these controls. Explicit model flags and environment settings win.
- Linux Vulkan users on Mesa older than 26.1 see a warning and upgrade guidance at startup and in
  `doctor`, so an older graphics stack is easier to spot before comparing performance.
- Token-budget polling no longer fills the INFO log with internal requests. Auto-tune logs when a
  sweep finishes or fails, and Work relay cancellation no longer prints an error traceback.
- `arc-llama add --backend sycl|vulkan` now sets the runtime for that one model and leaves the GPU's
  backend and every other model alone. It stops with the install command when that runtime isn't
  installed yet.

### Fixed
- Vulkan models select their configured GPU with llama.cpp's `--device` names instead of using a
  different device-numbering scheme. SYCL matches GPU names to Level Zero devices instead of relying
  only on PCI order, helping avoid selecting an integrated GPU or another vendor's card.
- Model startup logs show the device and offloaded layers reported by llama.cpp, and warn when the
  available log lines indicate CPU execution or the wrong GPU. Logs without device information are
  treated as unknown rather than reported as CPU fallback.
- GPU detection recognises Arc Pro B50, B65 and B70 IDs, with the B50's fallback VRAM size set to
  16 GiB. OpenCL measurements can replace a device-table VRAM guess, including on an 8 GiB A770.
- `serve` detects GPUs when the configuration has none, as `start` already does. Guided setup now
  explains when a detected integrated GPU has no supported starter instead of only saying its
  memory capacity is unavailable.
- Applying settings in Chat or the terminal UI restarts a model that was already loaded, so the
  new settings take effect without another manual load.
- Auto-tune trial edits stay in memory instead of saving each trial through the edit endpoint;
  the final recipe is saved at the end. A chat request arriving during the baseline now aborts the
  sweep even if the request finishes before the measurement does.
- A saved flash-attention-off preference is preserved for later use with an f16 cache, while launch
  policy handles a quantized V cache's flash-attention requirement. Combined speculative strategies
  are accepted by the model edit API, and draft length and confidence flags are omitted when
  speculation is disabled.
- Work remembers a folder as it is typed, before a task is sent, keeps it when the input is cleared,
  and falls back to the home folder when the remembered folder no longer exists on the server.
- Work stops the detached Hermes gateway after Linux runs too. OpenCode's side requests, such as
  title generation, no longer replace the agent prompt's token count.
- A newly downloaded GGUF has its metadata parsed in a worker thread before registration, keeping
  that parsing work off the server's event loop.
- The HTTP port opens while service startup is still in progress. `/health` returns HTTP 503 with
  `starting` until startup completes, and HTTP 200 with `loading` while a model launches or reloads.
  A model being stopped is not reported as loading. Failed service startup and a missing required
  global runtime make `serve` exit with code 3 so service managers can retry.
- Source distributions no longer include the screenshot tour and demo media or the scripts used
  to record them.
- Hand-edited thinking budgets that aren't whole numbers from -1 to 131072 are dropped with a warning
  before launch, instead of stopping llama-server from starting.
- Draft-model flags are checked even after unsupported n-gram speculation is removed, so runtimes
  that can't take them fall back to plain decoding instead of failing to launch.
- KV cache estimates count q8_0 block scales, so fit estimates are no longer optimistic.
- Auto-tune trial settings no longer leak into unrelated config saves.
- Device discovery and llama-server help or version output with non-UTF-8 bytes no longer break
  detection on Windows.
- Remote depth benchmarks send the admin token.
- `add --backend` and `runtime use` pick `llama-server.exe` on Windows instead of the
  `llama-server-impl.dll` that ships next to it in llama.cpp's Windows zips, which failed to launch.

## [1.1.1] - 2026-11-10

### Changed
- New Battlemage (Xe2) models on the Vulkan backend start with an f16 KV cache and flash attention
  off, instead of a q8_0 KV cache with flash attention forced on. Xe2 drivers report only an 8x16x16
  cooperative-matrix shape, so llama.cpp's Vulkan flash attention runs a scalar path (llama.cpp
  issues 30503 and 27638). Measured on an Arc Pro B60 with Ornith 1.5 9B Q4_K_M and llama.cpp b12193:
  prompt processing at 16K tokens 532 to 820 tok/s (+54%), generation at 16K depth 13.6 to 19.1 tok/s
  (+40%). Discover and guided setup size models for the f16 cache on these GPUs. Saved recipes,
  other GPUs and the SYCL backend are unchanged. To be revisited once llama.cpp PR 30351 ships.
- Stability: the llama.cpp runtime that `install-runtime`, `run`, `setup` and guided setup install is
  now a fixed, tested build (b12193) for Vulkan and SYCL on Linux and Windows, instead of whichever
  build ggml-org published most recently. `--runtime-version latest` (or any tag) still chooses
  another build, the download is still checked against its SHA-256, and a missing pinned download
  now says so plainly.
- Auto-tune no longer tries a q8_0 KV cache or other flash attention modes for Battlemage models on
  Vulkan, so the f16 KV, flash attention off default above stays put.

### Fixed
- First-run setup no longer picks a starter model that can't chat. The starter search checked fit,
  quantization and architecture but not whether the model chats, so on Nov 9 it offered a typed decision model on 24 GB cards
  (llama.cpp refuses chat with it) and a speculative-decoding draft file on smaller ones. Repos,
  tags and files that mark decision models, classifiers, rerankers or draft models are now skipped
  before anything downloads. `ARC_LLAMA_STARTER_CATALOG=off` remains the fully repeatable choice.
- The first-run starter download stays under 10 GiB, so a large card gets a quick first answer
  instead of a 16 GB download. Discover still offers the larger models.
- First-run setup gives the starter up to a 64K context (stepping down to 32K or 16K when the card
  can't hold it) instead of 4,096 tokens, so OpenCode and Hermes can run a Work task on it. Hermes
  needs at least 64K.
- The first-run starter launches with thinking off (`--reasoning off`), so a reasoning starter
  like Ornith-1.0-9B answers an ordinary prompt inside Chat's 1,024-token default reply instead of
  spending it all on thinking and showing an empty answer or drafting in the reply. Runtimes without
  `--reasoning` launch without it. Remove it from the model's `extra_flags` in config.toml to turn
  thinking back on. The starter also gets the sampling its model card recommends (temperature 0.6,
  top-p 0.95, top-k 20) instead of llama-server's defaults.
- Installing OpenCode or Hermes from the Work page failed with "Admin token required". The Work page
  now sends the same credentials as System > Agents for Work.
- A model with a q8_0 KV cache on Vulkan launched with both `-fa off` and `--flash-attn on`
  (llama.cpp used the last one). Each launch now carries one flash attention flag.
- The demo at the top of the README no longer links to the MP4, which GitHub downloads instead of
  playing.

## [1.1.0] - 2026-11-07

Arc Llama 1.1: install OpenCode or Hermes for Work from inside the app, a Linux command sandbox,
guided first-run setup and OpenCode 2 support. Validated natively on Linux and Windows 11
(Arc Pro B60).

### Added
- Report a problem: a System page button and `arc-llama report` open a
  GitHub issue (or a Q&A discussion with `--discussion`) prefilled with the
  version, OS, Python, GPU, backend, and a redacted log tail. Nothing is sent
  until the user submits it on GitHub; no token is stored or embedded.
- Bug report issue form matching the prefilled fields.
- Guided first-answer setup: `arc-llama start` opens the local browser after
  listening, detects hardware, and discovers a starter from the current public
  model catalog with estimated fit. If the catalog can't be read or finds
  nothing, setup falls back to one pinned model (Qwen2.5 0.5B Instruct at a fixed
  commit); `ARC_LLAMA_STARTER_CATALOG=off` always uses it, for repeatable runs.
  Accepted downloads pin the discovered commit, show the publisher’s license,
  and check runtime architecture recognition before downloading weights.
  An explicit action prepares a missing runtime, downloads/verifies/registers
  the model, and loads it before Chat. Setup shows stages and byte progress,
  supports safe pause/retry, and preserves existing installs and running models.
  Optional starter prompts fill the composer without sending automatically.
- Work runs OpenCode 2 as well as 1.x. OpenCode 2 replaced the server API, event stream and question
  prompts; Work asks each OpenCode which one it speaks. Permissions, questions (as OpenCode 2 forms),
  slash commands, skills, tool profiles and native history work with both. While OpenCode waits to
  retry a failed model request, Work now says so instead of looking frozen.
- The managed OpenCode install is now v2.2.5 (verified; OpenCode 1.19.5 also verified).
- Install OpenCode or Hermes for Work from inside Arc Llama: Work's Agent menu, System → Agents for Work, or
  `arc-llama install-harness`. Arc Llama installs the tested versions by default, verifies each download by SHA-256,
  and keeps each harness in its own folder under the state directory without touching your own installation.
- Synthetic runtime replacement fault tests, native Linux launcher lifecycle
  stress tests, and generated configuration migration/preservation checks.
- Discover opens on shelves of hand-picked models sized for your GPU, with publisher cards. One click
  downloads the largest 4-bit file that fits with room for a long chat, and fit is shown as a figure
  ("Needs about 17 GB of 24 GB").
- Work: the model can ask you a question with clickable choices (OpenCode's question tool and a new
  built-in `ask_user` tool). Time spent waiting on you no longer counts against an OpenCode run.
- Work warns at the start of a run when an "Always allow" saved in OpenCode 2 would skip Work's
  approval prompt.

### Security

- A website can no longer read the admin token through DNS rebinding: `/admin/session-token` now
  checks the Host header as well as the peer address.
- On Linux 6.7 and newer (Landlock ABI 4), the built-in agent's sandboxed commands can't connect to
  Arc Llama's own API port. On older kernels they still can; see `docs/security.md`.
- OpenCode 2 runs as `serve --stdio`, so its server password no longer reaches the shell commands the
  model runs. OpenCode 1.x falls back to plain `serve`.

### Fixed

- Windows: GPU detection no longer counts a card's PCIe switch ports and audio function as extra
  GPUs, and reads the real PCI slot.
- Windows: Hermes starts in Work, and its detached helper is shut down with the run instead of
  lingering for ten minutes and turning cleanup into an error.
- Windows: removing or reinstalling an agent whose files are in use now says so (HTTP 409 and a CLI
  message) instead of failing with a 500. Cancelling an install ends its whole process tree.
- Model downloads resume after a dropped connection, and Retry setup keeps the shards already
  fetched. Downloads also work when the models folder is behind a symlink.
- Ctrl+C or a service stop no longer waits for the whole setup download to finish.
- `arc-llama start` and `serve` no longer save their command-line overrides (host, port,
  `--admin-token` and others) when the startup scan registers new models, so a saved LAN host stays.
- The command sandbox lets commands write `~/.cache` (Go, uv and pip need it), says when it is
  unavailable, and requires Landlock ABI 2 (Linux 5.19+), since ABI 1 broke renames between folders.
- A lone surrogate character in a tool argument no longer crashes an agent run or drops its Undo
  backup.
- Failed tunes are retried after a driver or oneAPI change, and stale tunes are found with
  auto-tune off (#85).
- `arc-llama tune` no longer picks a ubatch above 1024 on Linux Vulkan, which can lose the device on
  long prompts.
- `arc-llama add` on a later shard of a split model registers the first shard.
- An OpenCode answer whose final text drops trailing whitespace is no longer reported as an error.
- MCP image results are no longer sent to text-only models, which ended the run.
- Work explains a run that your own OpenCode config blocks from the local model (`enabled_providers`).
- Work finds MCP servers in every config file OpenCode reads (`.jsonc`, parent folders, `.opencode`,
  `XDG_CONFIG_HOME`, `OPENCODE_CONFIG_DIR` and the system folder), and declines an MCP server's request
  for input instead of waiting for it.
- The Arc Llama Runtime installer explains a 404: the release isn't published or the repository isn't
  public.
- First run: no "No models found" flash before the guided card, `arc-llama start` with no models points
  to setup in the browser, and Chat with no models says so instead of ignoring Enter.
- Status polls no longer rebuild what you're using: Work keeps focus on Allow and your scroll
  position, Models keeps focus, and Chat keeps the open settings panel.
- A rejected or unsaved model edit no longer leaves its KV class changed in memory, and
  `PUT /admin/ui/layout` returns 400 for invalid JSON.
- UI: the first visit follows the system's light or dark setting. Highlighted code is readable in the
  light theme, keyboard focus is visible in Chat and Work, primary buttons stay blue on hover, blue
  text on tints passes contrast, and screen readers hear a waiting permission, active downloads and
  the current first-run step.
- Type checking passes on Linux for the Windows detection code, and the bare-wheel CI check accepts
  routes the server generates, such as `/ui-flags.js`.
- Work tool profiles now keep left-out MCP servers from starting under OpenCode 2, which ignores the
  1.x way of switching a server off.
- Under OpenCode 2, Work denies the Code Mode `execute` tool so MCP and plugin tools reach the model
  directly, where tool profiles and approvals apply to them as they do with 1.x.
- Paused guided setup stays visible after reload when the downloaded model has already been registered, so Continue remains available.
- Work Undo backups are reclaimed only after their owning process releases its OS lock; an old but still-live run keeps its backups. Legacy folders without ownership evidence are retained.
- Work disconnects observers for discarded step views. Streaming harness answers avoid duplicate completed text and report inconsistent final text as an error.
- The development lockfile now matches the tested MCP dependency, and the command sandbox uses an explicit ctypes layout on Python 3.14.

- Both built-in agents validate model replies before approvals or tool execution, including planning. Malformed
  choices/messages/call lists produce a controlled error; refusals and incomplete replies cannot report success.
  Tool arguments reject duplicate keys and non-finite values, and generated call ids stay consistent in history.

- Built-in code search excludes file symlinks and rechecks all indexed content for equal-size, same-timestamp edits; invalid embeddings are rejected before publication.
- Model-hub downloads pin all shards and projectors to one commit and verify LFS SHA-256 or git blob hashes in private staging before publishing new files.
- The built-in agent no longer runs a tool call cut off by the token limit (`finish_reason: length`) or one whose
  arguments are not a JSON object. It used to run the tool with `{}`; the model is now told to send the call again.
- An MCP tool's plain return value is no longer sent to the model twice (FastMCP's `{"result": ...}` structured copy
  of a text result is recognised).
- `docs/upgrading.md` now describes a backup that also covers chats and Work jobs (config folder plus state
  directory), and the 1.0 and 1.1 compatibility of configuration versus chat and job data.
- The sdist no longer picks up local-only notes hidden through `.git/info/exclude` (`CLAUDE.md`,
  `LOCAL_REPO_BOUNDARIES.md`) or the Windows validation screenshots folder.
- MCP structured values survive text summaries; changed tool catalogs are refreshed with old proxies invalidated. The optional MCP extra now requires the tested 1.30 API or later in the 1.x series.

- Chat accepts fragmented UTF-8, CR/LF SSE line endings, multiline data events,
  and completion markers with no space after the colon. Malformed or oversized
  events interrupt the response while preserving partial text and reasoning.
  Completed streams close promptly even when the backend keeps the body open.
- An `install-runtime` replacement killed between moving the old runtime aside
  and publishing the new one no longer leaves the configured runtime missing:
  the next install, even offline, restores the previous install and removes
  leftover backups.
- A corrupt or hostile `.gguf` whose header claims more data than the file holds is now rejected in milliseconds.
  Before, a 69-byte file could make a model scan take 17 s and 3.6 GB of RAM.
- Built-in agent code search (`semantic_search`) finds files added after indexing, never cites text from a file that
  changed with the same size and timestamp, and survives an indexing run killed partway. The index is now one file
  replaced atomically, and it is rebuilt automatically from the older three-file layout.
- On Linux, the built-in agent's shell commands can no longer create, change or delete files outside the project
  folder, temp folders and `~/.cache` (Landlock ABI 2, kernel 5.19+). Reads, the network and permission changes are not restricted.
  `ARC_LLAMA_COMMAND_SANDBOX=off` turns it off.
- MCP servers for the built-in agent: every page of a server's tools is registered (repeated cursors stop the walk),
  tool errors stay errors, images are passed as images and audio or binary resources are summarised instead of
  dumped as text, startup/discovery and tool calls time out instead of hanging, and duplicate or empty tool names are
  skipped. OpenCode and Hermes use their own MCP clients and are unaffected.
- `ARC_LLAMA_ADMIN_TOKEN` is no longer written into `config.toml` when Arc Llama saves the config (for example after
  `install-runtime`). The environment token overrides the file's token as documented, and the file keeps its own.

## [1.0.0] - 2026-10-23

Arc Llama 1.0: the stable single-GPU release. Validated natively on Linux and Windows 11
(Arc Pro B60).

### Added

- Settings Arc Llama does not recognise, such as those written by a newer version,
  are kept when it saves the config instead of being dropped, so rolling back to
  this version no longer loses them. Upgrade and rollback are tested against
  configs written by the published 0.8.0, 0.9.0 and 0.9.1.2 packages, and
  `scripts/check_config_versions.py` repeats the round trips against PyPI
  releases. See [Upgrading and rolling back](docs/upgrading.md).

- Per-model llama-server executable and environment overrides in Model settings,
  TOML and `model-runtime`. Launch flags, tuning and compatibility follow that
  model's runtime; global defaults and other models remain independent.

- A Work tokens-per-second counter shows the latest backend-measured generation
  rate for built-in, OpenCode, and Hermes runs, retains it in saved sessions,
  and excludes loading, prompt processing, tool execution, and approval time.

- Work Sessions and `/sessions` include native OpenCode and Hermes text history,
  with project folders and continuation into a Work copy using the selected
  local model. History reads do not start harnesses or change their databases;
  original sessions remain protected from Work deletion.

- Work tab with project-scoped instructions and permissions, a persistent serial
  job queue, activity history, pause/resume, restart recovery, and exact per-command
  approvals. Job execution continues independently of its browser connection.
- Work acceptance criteria, code checks and model review, up to two repair
  passes per attempt, and one to five sequential attempts on fresh copies with
  an admission budget and reviewed selection of the best result.
- Independent project copies with diff review, revision-checked apply, conflict-aware
  undo, and discard. Original project files are not changed by agent tools.
- Optional Linux command sandbox using Bubblewrap and a systemd user scope with
  bounded resources, no host home/network/GPU, and no unrestricted-shell fallback.

- Reversible chat compaction: a Compact chat button and `/compact [focus]`
  summarize older turns while keeping the newest exchanges and full saved
  transcript. Undo compaction or `/uncompact` restores full context, including
  subsequent messages. Oversized histories use bounded summary requests.

- Resident-model context budgets using the runtime's tokenizer, chat template,
  and actual per-slot context. Chat reserves a configurable reply limit and
  offers compaction or settings changes before an exact over-budget request.
  Unsupported runtimes, unloaded/upstream models, and images remain explicitly
  approximate; counting does not load models or contact external upstreams.
- Per-browser model download destinations, folder permission/free-space checks,
  destination-preserving retries, and queued-job space rechecks.
- Scheduled and release-triggered smoke validation of the published wheel with
  checksum-pinned CPU runtime/model assets, real JSON/SSE inference, and installed
  frontend asset checks.

### Fixed

- SYCL runtimes no longer fail to start with "libsvml.so: cannot open shared object file" when
  Arc Llama runs without oneAPI sourced: the oneAPI check now requires the compiler runtime on the
  loader path, and no longer accepts the driver's Level Zero loader alone.
- The llama-server capability probe also sources oneAPI when a SYCL runtime cannot load its
  libraries, so flag detection reads the real capabilities instead of falling back to guesses.

- Work Sessions represent generated harness sessions through their saved Work
  conversation, rather than listing each turn again. Older repeated titles
  collapse into expandable groups without deleting history, and new OpenCode
  sessions use the task title instead of a generic context heading.

- Tool profiles keep saved choices available during discovery failures, offer Retry,
  and prevent edits with an incomplete tool list. A single Save and use action
  applies a profile; failed saves and deletes preserve the current selection.

- Accept bare JSON arrays of Work acceptance criteria from local models instead
  of silently dropping their checks.
- Keep Work command approval identifiers distinct across attempts and prevent
  source actions in the UI while verification is running. Journal attempt-copy
  replacements for restart recovery and retain pause requests during planning.
- Keep partial text and reasoning after generation errors, abrupt stream endings,
  or Stop. Persist completed/stopped/interrupted status through chat reload and export.
- Bound stalled local streams with separate configurable first-response and idle
  deadlines. Return a useful HTTP/SSE failure and settle connections, request
  counts, and resource leases before subsequent work.
- Explain UD-prefixed and MXFP4 quantizations in the model picker.

## [0.9.1.2] - 2026-10-10

### Added

- Versioned plugin API (`arc_llama.plugin_api`, 1.0): admin auth, GPU leases,
  model and GPU status, and model lifecycle events. Plugins declare
  `requires_api`; incompatible ones are reported instead of loaded. Plugin
  pages on the dashboard, `arc-llama plugin new` and `plugin list`, and plugin
  health in `doctor` and the support bundle.
- Vision-language models: projectors (`mmproj`) are paired during discovery
  and Hugging Face downloads, launched with `--mmproj`, and counted in the VRAM
  fit. Image requests to text-only models fail with HTTP 400 before loading.
- Split GGUFs register as one model, size and fit across every shard,
  download completely, and fail fast when a shard is missing.
- `POST /v1/rerank` for models with `reranking = true`; `/v1/models` reports
  each model's capabilities and context size.
- `arc-llama runtime update` installs a llama.cpp release beside the current
  one, checks its flags against your recipes, runs a canary prompt, and only
  then switches. `arc-llama runtime rollback` undoes it.
- API keys for remote clients (`arc-llama keys`, `/admin/api-keys`) and
  `arc-llama serve --lan`.
- Chat: stop keeps the partial answer, regenerate and edit the latest turn,
  a context estimate while typing, per-model system prompt and temperature
  presets, and image attachments for vision models.
- `arc-llama benchmark --depths` measures decode speed after real prefill
  sizes.
- `arc-llama speculative --auto` measures every fitting draft and n-gram and
  keeps the fastest.
- Experimental multi-GPU tensor split via `tensor_split` and `split_gpus`.
- Hourly performance history at `/admin/metrics/history` with a dashboard
  trend line.
- Model library on the dashboard: Hugging Face search with fit badges,
  background downloads, disk usage, and removal.

- Model setup and recovery guidance, a review step before chat, and clearer
  context and runtime settings. Hugging Face discovery stays beside local models.
- Publisher avatars in Hugging Face search and explicit runtime architecture
  checks before downloading. Runtime recognition is shown separately from memory
  fit and does not guarantee full model compatibility.
- A six-screen screenshot walkthrough and an offline gallery with keyboard and
  mobile swipe navigation.

### Fixed

- Compatibility checks now have bounded network reads, overall deadlines, and
  limited concurrency. Disconnects, runtime changes, and shutdown cancel pending
  work, close streams, and reap loader subprocesses; stale results cannot replace
  newer checks. Failed checks remain retryable with actionable messages.
- Light-theme settings fields remain readable.
- Close native smoke-test subprocess pipes after cleanup so successful inference
  does not fail strict warning checks.

### Changed

- Separate browser fixtures, runner, and chat/dashboard/library regression cases
  into modules; add coverage for abandoned compatibility checks.
- llama-server backends always listen on 127.0.0.1 instead of following
  `server.host`, which exposed every backend port when serving on a network.
- Tuned recipes are invalidated when the kernel, GPU compute runtime, Level
  Zero, IGC, Mesa Vulkan driver, or oneAPI version changes.
- Hugging Face downloads with an explicit file name now list the repository
  to fetch remaining shards and the projector.

## [0.9.1] - 2026-10-07

### Fixed

- Launch with `--load-mode` on llama.cpp builds that support it. Current
  upstream removed `--no-mmap` and `--mlock`, so recipes with `no_mmap` or
  `mlock` failed to start (#86). Older binaries keep the legacy flags.

## [0.9.0] - 2026-10-07

### Added

- Document Intel Arc GPU setup, Linux device permissions, SYCL warm-up, and
  ahead-of-time build targets.

### Changed

- Place chat history and model settings controls in the responsive header.
- Reduce bundled logo and tool artwork sizes without changing their appearance.
- Hide inactive repository scan progress indicators.

### Fixed

- Detect DRM allocations reported as bare byte counts when checking GPU ownership.
- Reserve more host memory before model loads on Linux to allow safe cleanup after large GPU allocations.
- Make semantic-search tests deterministic with and without optional dependencies.

## [0.9.0rc2] - 2026-10-01

### Changed

- Cache unchanged chat summaries during sidebar and folder polling.
- Reuse unchanged GGUF metadata across model registration and readiness checks.
- Prune ignored directories before scanning repositories and share scan logic.
- Explain missing local model paths before attempting runtime installation.
- Give actionable Windows GPU detection guidance.
- Keep package and lockfile release versions consistent.

### Fixed

- Keep the model resident lock until a child is confirmed stopped; serialize
  stop workers and finish cleanup even when startup or shutdown is cancelled.
- Refuse conflicting external Linux GPU residents before model eviction.
- Reject malformed OpenAI and agent request bodies with HTTP 400 and require
  actual boolean agent approvals; require a fresh confirmation for each tool.
- Forward Ollama generation as a completion prompt rather than chat messages.
- Allow stopped Linux backend ports to be reused while old connections remain
  in TIME_WAIT, while still rejecting an active listener.
- Authenticate the terminal status UI against token-protected local servers.
- Pin the optional MCP integration to its supported SDK major version and clean
  up sessions after failed initialization.
- Queue local inference and model loads behind exclusive image work, retaining
  shared admission through streamed response cleanup and rejecting an exclusive
  grant when existing shared work cannot drain safely.
- Include exclusive admission delay in model-wait and first-token timings.
- Discover the vision companion's advertised image model before eviction,
  reject unknown models without stopping text, and preserve backend errors.
- Bind the Docker service to its container interface so published ports work;
  document loopback-only host publication.
- Save chat histories atomically so interrupted writes preserve existing data.
- Validate chat records and requests, skip corrupt histories, and explain storage failures.
- Remove the old chat file when an overwrite import changes its folder.
- Reject invalid folder and chat identifiers that could escape storage.
- Stop partially started model processes when loading fails or is cancelled,
  and settle concurrent waiters so later requests can recover.
- Handle files disappearing during repository scans.
- Preserve upstream Windows UTF-8 UI test fixes.

## [0.9.0rc1] - 2026-09-21

### Added

- Add `arc-llama-vision`, a bounded first-pass image-generation companion
  scaffold: a standalone, local-first service exposing `GET /health`,
  `GET /v1/models` with image modality metadata, and `POST /v1/images/generations`
  over a backend-neutral adapter seam. Ships deterministic `fake` and
  `unavailable` test backends (no model weights or ML dependencies), with a
  documented contract for plugging in real backends; core upstream routing
  does not yet proxy image endpoints, so clients call the companion directly.
- Add `arc-llama run [MODEL|GGUF|HF_SPEC]`, a guarded one-command path that
  detects Arc hardware, installs a verified runtime when needed, registers or
  discovers a model, reports its context/KV/backend and estimated VRAM fit,
  prints the OpenAI/UI endpoints, and starts serving.
- Read exact GGUF context, tokenizer, tensor, and KV-cache metadata to improve
  fit estimates and reject known speculative-decoding tokenizer mismatches.
- Add measured A/B gates for speculative decoding and community recipes, with
  automatic rollback unless the candidate improves the configured workload.
- Add llama-server build provenance and confidence scoring to shared recipes;
  aggregate only measurements from matching recipe/build groups using medians.
- Redesign the model manager around first-run readiness and model selection,
  and keep chat model/settings state synchronized with it.
- Add a documented contract for integrating a separate audio companion service.
- Add a Plugins panel to the web UI, backed by the new read-only
  `GET /admin/plugins` catalog of discovered plugins (name, stable status,
  and any metadata published via a backward-compatible optional plugin
  `info()` hook).
- Add request timing and model resource measurements to the admin UI, with
  cached VRAM fit estimates and clear startup failure diagnostics.
- Record plugin discovery failures and expose plugin health and metadata so
  optional integrations can fail independently and visibly, including their
  advertised API routes.

### Changed

- Route image generation through the main chat composer: selecting the
  Vision tool from the chat tools menu switches the composer into image
  mode (placeholder, mode chip, and disabled attachments), the prompt is
  typed in the main message input, and submitting posts to the existing
  plugin generation endpoint instead of opening a separate browser prompt
  window. Normal text chat, the loading animation, plugin error cards, and
  the GPU/resource-lease safety contract are unchanged.
- Fresh `run` setups default to portable Vulkan while preserving a recognised
  existing SYCL runtime. `--setup-only` validates the full launch plan without
  starting a service, and clearly oversized recipes are stopped before launch.
- Benchmark measurements use reported token counts and expose steadier summary
  data for recipe and speculative-decoding comparisons.
- Model switching now drains active requests according to the configured
  interruption policy before stopping the resident backend.
- Preserve refreshed model details and use the structured ComfyUI queue state
  when tracking image-generation jobs.
- Bundle the pinned Markdown and syntax-highlighting browser assets so the local
  UI works offline.

### Fixed

- Avoid leaked asyncio future exceptions after a failed model start.
- Bound binary discovery work and deduplicate candidates by filesystem identity.
- Advertise the installed Arc Llama version through the FastAPI application.

### Security

- Verify downloaded runtime asset sizes and SHA-256 digests when available,
  reject unsafe archive members, and publish installations atomically.
- Fully validate downloaded community registries, bound their size and values,
  and install them atomically without replacing a known-good registry on error.
- Escape raw model HTML and reject unsafe Markdown link and image protocols in
  the chat UI.

### Testing

- Add bare-wheel CI checks on Linux and Windows, a real-browser UI regression
  suite, and static browser-script checks.
- The Python suite, Ruff, mypy, wheel/sdist build, and browser suite pass on
  the release branch. The maintainer reports the Windows end-to-end test run
  for this branch also passes.

## [0.8.1] - 2026-09-05

### Fixed

- Fix Windows runtime installation when GitHub's latest release has no binary assets.
- Keep Windows Rich diagnostics printable on legacy code pages.
- Verify Windows Vulkan and SYCL inference, including streaming requests, on Battlemage B60.

## [0.8.0] - 2026-09-05

### Added
- Safe speculative decoding for registered models, with capability validation and target-only fallback when a requested mode is unsupported.
- A community tune-recipe registry, with explicit lookup, refresh, and share commands. Measurements are never uploaded automatically.
- An installable plugin extension point for adding routes and lifecycle integrations without changing the inference core.
- Open WebUI and LM Studio integration documentation, a Docker Compose stack, CORS support, and a Compose health check.

### Fixed
- Preserve configured speculative decoding after a failed llama.cpp capability probe.
- Use numeric `video` and `render` group IDs in Docker Compose so GPU device access works consistently on Linux hosts.

## [0.7.1] - 2026-08-24

### Fixed
- `arc-llama tune` now survives backend crashes/OOMs during candidate measurement instead of aborting the whole sweep. (#58)

### Changed
- Merged GitHub `main` back into the release branch so PyPI 0.7.0 and the repository are consistent.

## [0.7.0] - 2026-08-19

### Added
- Memory-aware context/batch defaults now respect `ARC_LLAMA_MAX_CTX` as a global ceiling on auto-suggested context length. (#55)
- `arc-llama add` gained `--batch-size` to complement `--ubatch-size` and prints the chosen `ctx`/`ub`/`b` values after registration. (#55)
- SYCL launches now auto-detect and source Intel oneAPI `setvars.sh` when the runtime libraries are not visible, supporting non-standard install prefixes such as `/mnt/storage/opt/intel/oneapi`. Set `paths.oneapi_setvars` in the config to override the auto-detected path. (#56)
- Added an opt-in inference smoke test (`tests/test_smoke.py`). Set `ARC_LLAMA_SMOKE_MODEL` to run it locally on a machine with a model and Intel Arc GPU.
- Windows GPU detection via WMIC with PowerShell fallback.
- Windows ggml backend sibling discovery (`ggml*.dll`).
- Windows oneAPI `.bat` setvars sourcing and Level Zero DLL discovery.
- GitHub Actions CI matrix for Ubuntu and Windows.

### Changed
- Dockerfile now pins llama.cpp to `b10280` (was `b9946`). (#54)
- CI now runs `mypy src/arc_llama` and builds the Dockerfile on every PR.
- README updated with Windows-specific setup instructions.

### Fixed
- `.dockerignore` no longer excludes `docker-entrypoint.sh`, so the Dockerfile can build again.
- Cleaned up mypy errors in `detect.py`, `runtime.py`, `server.py`, and `cli.py`.
- Hardened `Config.save()` for concurrent Windows renames.
- Strengthened agent tool path traversal check for Windows drives.
- Tests now pass on Windows (library prefixes, `.dll`/`.bat` detection, symlinks, `pwd`, `curl`).

## [0.6.2] - 2026-08-11

Identical code to 0.6.1; packaging fix only. The 0.6.1 sdist accidentally included a local virtualenv (`.venv-test/`), whose absolute symlinks broke the wheel build, so 0.6.1 shipped no wheel and a 62 MB sdist. The sdist now explicitly excludes local virtualenvs and scratch files. If you pinned 0.6.1, move to 0.6.2.

## [0.6.1] - 2026-08-11

Bugfix release clearing the remaining concurrency and leak findings from the full-source audit. No new features, no config or API changes.

### Fixed
- A streamed request whose BackgroundTask never ran (mid-stream upstream death, shutdown with an open stream) leaked the global in-flight counter permanently — and since the auto-tuner gates every sweep on that counter, one leaked stream silently disabled background tuning until restart. The decrement now runs from the body generator's `finally`, is idempotent, and floors at zero. (#27)
- Model eviction no longer kills an incumbent's generation mid-stream: `_evict_for` waits (bounded) for the incumbent's per-model in-flight count to drain, and `rebuild_model` does the same before applying a recipe edit to a running model. (#28, #31)
- The lock-free fast path in `ensure_active` could hand out a server that an eviction was about to stop, or be missed by the drain because the request hadn't been counted yet. Acquisition is now atomic with the readiness check, and a `_stopping` mark closes the teardown window. (#29)
- The auto-tuner could start a benchmark load that evicted a just-arrived real request; `measure()` now re-checks the abort hook after the edit POST, the only window where that request can register. (#30)
- The end-of-sweep recipe restore no longer leaves the last candidate persisted when the edit endpoint fails: it retries, then falls back to a direct config write. (#37)
- Upstream proxying leaked the `httpx.AsyncClient` connection pool on every call, and the response too on mid-stream failure; both are now closed exactly once. (#38)
- `Autotuner.start()` is serialized with `stop()`, so a racing start/stop can no longer kill the loop or orphan a task. (#34)
- The autotuner reads running models via `Router.running_models()` instead of poking `router._servers` directly. (#33)
- `tune --dry-run` no longer marks the model as tuned (#22); draft-MTP is no longer auto-enabled on hybrid SSM models (#23); health/admin endpoints report a model as loaded only once its health check passed (#40); the deferred restore no longer consumes shared abort signals (#32); config writes are atomic (#36).

## [0.6.0] - 2026-07-30

### Added
- Background auto-tuner. Once a model has been used and the router is idle, `arc-llama serve` runs the same staged KV/ubatch/flash-attention sweep that `arc-llama tune` uses, over loopback HTTP, aborting instantly when a real request arrives. The tuned recipe is written via the existing `/admin/models/{name}/edit` endpoint.
- `[tune]` config section (`auto`, `idle_seconds`, `target`, `prompt_tokens`, `gen_tokens`, `min_uses`, `retune_on_fingerprint_change`) and per-model tune state ([`tune_state`, `tuned_at`, `tune_fingerprint`, `tune_error`]) persisted in the existing config.
- Fingerprint-based invalidation. A fingerprint covers the model file, `llama-server` binary, GPU `pci_slot`/`arch`/`backend`, arc-llama version, and a `TUNE_SCHEMA_VERSION` constant. Stale tuned recipes are treated as `untuned` again without a time schedule.
- Admin endpoints: `GET /admin/tune/status`, `POST /admin/tune/{name}` (queue now), `DELETE /admin/tune` (abort running sweep). `tune_state` is exposed in `GET /admin/status` model entries for the web UI/TUI.
- `arc-llama serve --auto-tune` / `--no-auto-tune` CLI overrides and an auto-tune banner at startup.
- `arc-llama tune --status` prints the per-model tune state table without measuring.
- Manual `arc-llama tune` (single model and `--all`) now records the same fingerprint and `tuned` state via a shared helper.

### Changed
- `tune_model` now accepts `should_abort` and `on_stage` callbacks. The recipe restore is wrapped in a `try/finally`, and `TuneReport.aborted` reports whether the sweep was abandoned mid-stage. Aborted sweeps restore only winners from fully completed stages.
- `Router` exposes `last_activity` and `inflight` counters; request completion bumps `last_activity` so long generations count as activity.
- MoE expert offload (`n_cpu_moe`) is now a measured tune axis: for MoE models that need offload, the sweep computes the minimum feasible layer count from per-layer expert-tensor GGUF accounting (against the winning KV type and workload context), measures it, and probes one step below/above. The `/admin/models/{name}/edit` endpoint now accepts `n_cpu_moe`, and ubatch candidates that would not fit under the chosen offload are skipped rather than measured into an OOM. `TUNE_SCHEMA_VERSION` bumped to 2, so previously tuned recipes are retuned.
- Registration-time MoE offload suggestion now uses the same VRAM estimator as the load-time guard (minimum feasible `--n-cpu-moe` *layer* count from tensor metadata), replacing the file-size/expert-count guess — `--n-cpu-moe N` is a layer count, not an expert count.

### Fixed
- Exceptions or `CancelledError` during a tune sweep no longer leave the last losing candidate's recipe persisted — the original/winning recipe is restored in `finally`.
- The router's VRAM fit guard now subtracts the expert tensor bytes that `--n-cpu-moe` keeps on the host, instead of counting full weights and refusing exactly the models expert offload was enabled to rescue. When offload bytes cannot be determined, the guard warns and permits the load rather than silently disabling the feature.

## [0.5.0] - 2026-07-23

Highlights: `arc-llama install-runtime` downloads a prebuilt portable Vulkan llama-server, removing the need to install oneAPI or build from source.

### Added
- `arc-llama install-runtime` command to download a prebuilt llama-server from official ggml-org/llama.cpp releases. Vulkan is the default backend, portable, and requires no oneAPI installation. SYCL remains optional. Verified end to end on Battlemage B60.
- `arc-llama tune` staged autotuner for KV cache type, ubatch, and flash attention. It measures performance on your card and writes the winning recipe. Added `arc-llama tune --all` to sweep every registered model in one run.
- `arc-llama benchmark` harness for prompt-eval and generation tokens per second.
- Vulkan backend support via `backend = "vulkan"` in the config, alongside SYCL.
- Windows support for the launcher, CLI, and config paths. CI is green on windows-latest and ubuntu-latest for Python 3.10 to 3.12.
- Auto-scan for new GGUFs on `serve` startup, and auto-detection of sidecar speculative-draft (MTP) models.
- Experimental agent loop, terminal agent UI, MCP client, checkpoints, chat persistence, and chat export/import. Gated behind `ARC_LLAMA_EXPERIMENTAL_AGENT`.

### Changed
- `arc-llama init` now writes a config even when no llama-server is present, and points users to `install-runtime`.
- `init` and `install-runtime` set each GPU's `backend` to match the actual binary. Previously, it always defaulted to SYCL, which mismatched Vulkan builds.
- `doctor` now surfaces AOT build guidance, device-ID VRAM fallback, metadata-based KV class, crash-log surfacing, config migration, and Prometheus-style metrics.

### Fixed
- Backend detection now scans sibling `libggml-*.so` shared libraries for modern modular builds, and no longer false-matches bare backend NAME strings in `libggml.so`. Previously, a downloaded Vulkan build reported its backend as "unknown", then as "sycl".
- Benchmark generation and prompt-eval measurement accuracy.
- MTP `ubatch_size` regression.
- MoE detection.

## [0.4.0]
Initial public releases.
