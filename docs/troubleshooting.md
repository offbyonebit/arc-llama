# Troubleshooting

Start by running `arc-llama doctor` (or `arc-llama doctor --json`). It checks
your Intel GPU, driver stack, ReBAR aperture, device permissions, runtime
binary, and known-bad builds.

This page is organized by what you see on screen. Each **Error:** line matches
the exact message Arc Llama prints unless marked otherwise.

## Install refused

### `pip install` says your Python environment is externally managed

> **Error (from pip):** `externally-managed-environment`

**Fix:** Install with `pipx install arc-llama` or `uv tool install arc-llama`
(or create a virtual environment with `python3 -m venv .venv && .venv/bin/pip install arc-llama`).
See [Using Arc Llama](usage.md#quick-start). If `arc-llama` is not found in your
shell afterwards, run `pipx ensurepath` (or `uv tool update-shell`) and open a
new terminal; on Windows, ensure the Python environment's `Scripts` folder is on
`PATH` or run `python -m arc_llama`.

### Windows says the Visual C++ Redistributable is missing

> **Error:** `Microsoft Visual C++ Redistributable (x64) is missing`

**Fix:** Install Microsoft's x64 Visual C++ Redistributable (`vc_redist.x64.exe`
from the link `arc-llama doctor` prints), then re-run `arc-llama install-runtime`
or `arc-llama doctor`.

### A llama.cpp runtime build is blocked

> **Error:** `Known-bad runtime`

**Fix:** Use the default pinned build (`arc-llama install-runtime`, or
`arc-llama install-runtime --backend sycl` / `arc-llama runtime update --runtime-version b12986`
for Windows SYCL, since `runtime update` defaults to `latest`). On Linux or
Vulkan, `arc-llama runtime update` installs the latest release. See
[Builds Arc Llama won't install](usage.md#builds-arc-llama-wont-install) for the
current block list.

### Linux SYCL runtime fails after installing a newer build

> **Error:** `This llama.cpp build needs the oneAPI 2026.2 SYCL runtime (builds after b12243).`

**Fix:** Install Intel's oneAPI 2026.2 runtime libraries alongside any existing
2026.1 install and point `paths.oneapi_setvars` in `config.toml` at 2026.2's
`setvars.sh` (see [GPU setup](gpu-setup.md#sycl-runtime-for-llamacpp-b12395-linux)),
or use the default portable Vulkan runtime.

## No card found

### `init`, `gpus`, or `start` finds no Intel GPU

> **Error:** `No Intel GPUs detected.`
> **Error:** `No Intel Arc GPU was detected.`

**Fix:**
- **Linux:** Add your user to `render` and `video` (`sudo usermod -aG render,video $USER`),
  log out and back in, and run `arc-llama doctor` (see [GPU setup](gpu-setup.md#device-permissions-linux)).
- **Windows:** Install or update the Intel Arc graphics driver and confirm the
  card appears in Device Manager, then re-run `arc-llama doctor`.
- **WSL2:** Install and run Arc Llama on Windows directly instead of inside WSL2.

### Vulkan cannot see your Intel GPU

> **Error:** `No Intel GPU visible to Vulkan`

**Fix:** On Linux, install your distro's Intel Vulkan driver package
(`mesa-vulkan-drivers` and `libvulkan1` on Ubuntu/Debian,
`mesa-vulkan-drivers` and `vulkan-loader` on Fedora, or `vulkan-intel` and
`vulkan-icd-loader` on Arch) and verify `/dev/dri/renderD*` permissions.

### Only integrated Intel graphics were detected

> **Error:** `Integrated Intel GPU (uses shared system memory; VRAM intentionally left unset).`

**Fix:** Integrated Intel graphics (such as Lunar Lake, Panther Lake, and Arrow
Lake) are detected when no discrete Arc card is present, but are not tuned for
yet. Guided starter downloads are skipped; you can still pick a small model
manually in **Discover**.

## Slow

### Resizable BAR looks disabled

> **Error:** `ReBAR looks off`

**Fix:** Enable **Resizable BAR** (and Above 4G Decoding) in your motherboard
BIOS, then confirm with `arc-llama doctor`.

### Linux Vulkan is running on an older Mesa version

> **Error:** `2x slower on older Mesa in our tests; update Mesa to 26.1 or newer.`

**Fix:** Update Mesa to 26.1 or newer using your distribution's package manager
or the command printed by `arc-llama doctor`.

### Windows SYCL silently falls back to CPU

> **Error:** `Windows SYCL release zips b12244 through b12299 fall back to CPU`

**Fix:** Switch to the pinned Windows SYCL build (`arc-llama install-runtime --backend sycl`,
currently `b12986`, or `arc-llama runtime update --runtime-version b12986`) or
use `--backend vulkan` (bare `arc-llama runtime update` defaults to `latest`,
which is currently blocked on Windows SYCL). Also note:
- On **Linux SYCL**, the first request after a load compiles GPU kernels and
  takes roughly 20 seconds once; build with AOT or use Vulkan to avoid it (see
  [GPU setup](gpu-setup.md#first-request-is-slow-on-sycl-about-20-seconds)).
- On **headless Windows**, Vulkan keeps `GGML_VK_KEEPALIVE=30` on by default so
  idle models stay on the GPU; for SYCL, connect a monitor or dummy plug (see
  [GPU setup](gpu-setup.md#windows)).

## Won't load

### Estimated VRAM exceeds the card

> **Error:** `This recipe is estimated to exceed GPU VRAM.`

**Fix:** Lower `ctx` in the model settings (or recipe), switch `cache_type_k`
and `cache_type_v` to `q8_0`, move a vision projector to RAM with
`mmproj_offload = false`, or pick a smaller quantization.

### Split GGUF model is missing a shard

> **Error:** `Split model is incomplete:`

**Fix:** Finish downloading the remaining `-0000X-of-0000N.gguf` shards into the
same folder, or remove the model registration and re-download it.

### Model load times out

> **Error:** `s while loading`

**Fix:** Raise `model_load_seconds` under `[server]` in `config.toml` (default
`300.0`) when loading very large models or reading from a slow USB drive. See
[Configuration reference](configuration.md#server).

### B-Line cannot load because free RAM is too low

> **Error:** `Not enough free RAM to load`

**Fix:** Close memory-heavy apps to free system RAM, or pick a smaller model.
See [B-Line](b-line.md) for memory requirements.

### Windows SYCL crashes MoE models during warmup

> **Error:** `Windows SYCL b13039 and later crash MoE models during warmup`

**Fix:** Undo the last update with `arc-llama runtime rollback`, install the
pinned Windows SYCL build (`arc-llama install-runtime --backend sycl`, currently
`b12986`), or switch to portable Vulkan (`arc-llama install-runtime --backend vulkan`).
If Windows oneAPI is installed in a custom location, point `paths.oneapi_setvars`
at its `setvars.bat`.

## Page won't open

### Another process already owns the web UI port

> **Error:** `Another program is already using port`

**Fix:** Stop the existing `arc-llama serve` or login task (check
`arc-llama autostart status` or disable it with `arc-llama autostart disable`),
or start on another port with `arc-llama start --port 11438` (or
`arc-llama serve --port 11438`). On Windows, you can inspect listeners with
`netstat -ano | findstr 11437`.

### A model's backend port is already in use

> **Error:** `Model port is already in use:`

**Fix:** Stop the leftover process listening on the reported `host:port`, or
change that model's `port` under `[[models]]` in `config.toml` (model ports
default starting at `18080`).

### Browser requests from another website are refused

> **Error:** `Arc Llama doesn't take requests from this website.`

**Fix:** Open the bundled UI from the server's own address, or add your trusted
web app's origin to `ARC_LLAMA_CORS_ORIGINS` and restart Arc Llama (see
[Security and remote access](security.md#api-keys-and-lan-mode)).

## Out of space

### Model or harness download does not fit on disk

> **Error:** `Not enough disk space in`

**Fix:** Free disk space, remove unused models or old runtimes
(`arc-llama runtime clean`), or choose another folder in **Download folder on
this server** (or update `paths.models_dir` in `config.toml`).

### B-Line install does not fit on disk

> **Error:** `Not enough disk space: this needs`

**Fix:** Free space on the disk holding `paths.models_dir` and `paths.state_dir`,
or remove unused B-Line files with `arc-llama runtime remove bline`. See
[B-Line](b-line.md#what-you-need) for space requirements.
