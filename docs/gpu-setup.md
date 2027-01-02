# GPU setup

Two things trip up first runs on Intel Arc under Linux: missing device
permissions, and a slow first request when using the SYCL backend. Neither is
a bug in Arc Llama. This page explains both and how to fix them.

Run `arc-llama doctor` at any point. It reports everything below.

## Device permissions (Linux)

Intel GPUs are exposed as device nodes under `/dev/dri/`. Your user needs to
be in the `render` and `video` groups to open them. If it is not, `doctor`
prints:

```text
user groups:
    render         warn
    video          warn
    → add yourself with `sudo usermod -aG render,video $USER` and re-login.
```

### Fix

```bash
sudo usermod -aG render,video $USER
```

Group changes apply to new login sessions only. Log out and back in (or
reboot), then confirm:

```bash
id -nG | tr ' ' '\n' | grep -E '^(render|video)$'
arc-llama doctor
```

Both groups should print and `doctor` should no longer warn. To try it in one
shell without logging out, `newgrp render` starts a subshell with the new
group, but a full re-login is the reliable fix.

### Services and containers

- A systemd **user** unit runs as you, so it inherits your groups after you
  log in again.
- A systemd **system** unit needs `SupplementaryGroups=render video` in its
  `[Service]` section.
- Docker needs the device and both groups, as in [Container](container.md):
  `--device /dev/dri:/dev/dri --group-add video --group-add render`.

### Windows

Group checks do not apply. `doctor` prints that they are unavailable. Install
the current Intel Arc graphics driver instead.

## Vulkan driver (Linux)

If `llama-server --list-devices` prints `(none)` (or omits your Intel card),
install the Vulkan driver and loader for your distribution:

- **Ubuntu / Debian:** `sudo apt install mesa-vulkan-drivers libvulkan1`
- **Fedora:** `sudo dnf install mesa-vulkan-drivers vulkan-loader`
- **Arch Linux:** `sudo pacman -S vulkan-intel vulkan-icd-loader`

If the driver is already installed and your card still does not appear, check
your access to `/dev/dri/renderD*` as described under [Device permissions
(Linux)](#device-permissions-linux).

## SYCL runtime for llama.cpp b12395 (Linux)

The prebuilt SYCL llama-server from b12395 on needs the oneAPI 2026.2
runtime. Intel's runtime packages are enough; you don't need the full
toolkit, and an existing 2026.1 install can stay:

```bash
wget -qO- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
  | gpg --dearmor | sudo tee /usr/share/keyrings/oneapi-archive-keyring.gpg >/dev/null
echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
  | sudo tee /etc/apt/sources.list.d/oneAPI.list
sudo apt update
sudo apt install --no-install-recommends intel-oneapi-runtime-libs=2026.2.0-178
```

If a shell or service puts 2026.1 on `LD_LIBRARY_PATH`, that still wins and
llama-server fails with a symbol lookup error. To stay on 2026.1, use
`--runtime-version b12243`. Windows needs nothing extra.

## First request is slow on SYCL (about 20 seconds)

With the SYCL backend, the first inference can take roughly **20 seconds**
longer than later requests when the GPU kernels aren't cached on disk yet.
This is expected, not a hang.

SYCL `llama-server` builds compile GPU kernels at runtime ("JIT"). Normally
the compiled kernels are cached on disk, but on Battlemage Arc Llama sets
`SYCL_CACHE_PERSISTENT=0`. With the cache enabled, `llama-server` crashed
with a `SIGSEGV` in `PersistentDeviceCodeCache::getItemFromDisc` using
`libsycl.so.9` from oneAPI 2026.0. Intel's compute runtime still keeps its own
on-disk compiler cache (`neo_compiler_cache`, enabled by default with a 1 GB
limit), so a later launch can reuse kernels that are still in it and only
compiles the rest. A model that stays loaded pays the compile once.

Arc Llama's cold-start budget is 300 seconds by default, so a 20 second warm-up
does not trigger a timeout. `arc-llama benchmark` reports it separately as
`Warm-up ... (SYCL JIT)` so it does not skew your tokens-per-second numbers.

### Remove the delay with an AOT build

Build `llama-server` with ahead-of-time (AOT) device code for your GPU. The
kernels are then compiled at build time and there is nothing to compile at
launch. Pass your GPU's `ocloc` device string to CMake:

| GPU | `GGML_SYCL_DEVICE_ARCH` |
| --- | --- |
| Battlemage (BMG-G21): B570, B580, Pro B50, Pro B60 | `bmg-g21` |
| Battlemage (BMG-G31): Pro B65, Pro B70 | `bmg-g31` |
| Alchemist: A770, A750, A580, Pro A60 | `acm-g10` |
| Alchemist: A380, A310 | `acm-g11` |

```bash
source /opt/intel/oneapi/setvars.sh
cmake -B build -DGGML_SYCL=ON -DGGML_SYCL_DEVICE_ARCH=bmg-g21 \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx
cmake --build build --config Release -j
```

Use the string from the table that matches your card. For several GPU
generations in one binary, pass a comma-separated list, for example
`-DGGML_SYCL_DEVICE_ARCH="acm-g10,bmg-g21"`.

With Docker, pass it as a build argument:

```bash
docker build --build-arg GGML_SYCL_DEVICE_ARCH=bmg-g21 -t arc-llama:bmg .
```

Then point Arc Llama at the new binary in `config.toml`:

```toml
[paths]
llama_server = "/path/to/your/build/bin/llama-server"
```

`arc-llama doctor` shows which `llama-server` it found. If you are unsure
which card you have, `arc-llama gpus` lists each GPU's name and architecture.
The table above matches the mapping Arc Llama uses internally
(`AOT_ARCH_BY_DEVICE_ID` in `arch.py`).

### Or use Vulkan

The portable Vulkan runtime that `arc-llama setup` installs does not use SYCL,
so this SYCL warm-up does not apply to it. Vulkan is the default because it
needs no oneAPI install and no build. SYCL is the option to reach for when
your own benchmarks show it is faster on your model. Compare them with
`arc-llama benchmark`. New Battlemage and Lunar Lake Vulkan recipes use f16
KV with flash attention off. With an enabled Vulkan GPU on Linux, `doctor`
and `serve` warn when Mesa is older than 26.1 and print upgrade guidance;
they do not run it.

## Also required: Resizable BAR

Both backends need Resizable BAR (ReBAR) enabled in the BIOS. Without it,
llama.cpp falls back to slow paths on Arc. `doctor` reports the ReBAR state.

## Requirements

### Linux

- Kernel **6.14+ recommended** for Battlemage (`xe` driver; 6.8 is the minimum
  where `xe` exists, but 6.14+ is stable for BMG) or 5.17+ for Alchemist
  (`i915`). This matches the threshold `arc-llama doctor` warns on.
- User in the `render` and `video` groups (`arc-llama doctor` will tell you;
  see [Device permissions](#device-permissions-linux) for the fix).

### Windows

- Windows 10/11 with Intel Arc graphics drivers installed.
- For SYCL: runtime libraries compatible with the selected llama-server build.
  Building it yourself also requires the oneAPI compiler/toolkit.
- `arc-llama doctor` will report which tools and runtime libraries it finds.
- Without a display connected to the Arc card, the Intel driver can move an idle model off the card into system RAM after a minute or two. On Vulkan, Arc Llama sets `GGML_VK_KEEPALIVE=30` automatically (override via the model's `env` setting in `config.toml`, Model settings, or `arc-llama model-runtime NAME --env GGML_VK_KEEPALIVE=0`, or in the shell). SYCL has no keepalive switch: use Vulkan, or plug a monitor or dummy plug into the Arc card.
- The `systemd` command is not available on Windows; use `arc-llama autostart enable`
  (Task Scheduler) or run `arc-llama serve` manually.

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
