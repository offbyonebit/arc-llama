# Windows Troubleshooting

Run `arc-llama doctor` first to inspect your GPU driver, runtime libraries, `llama-server` binary, and Resizable BAR (ReBAR) state.

## 1. Intel Arc Graphics Driver

- **Symptom:** SYCL shows no device, or inference falls back to slow paths.
- **Fix:**
  1. Install or update the Intel Arc graphics driver to `32.0.101.8860` or newer (Arc Pro driver: `32.0.101.8976` or newer).
  2. Enable **Resizable BAR (ReBAR)** in BIOS; without it, `llama.cpp` falls back to slow paths on Arc.
  3. Run `arc-llama doctor` to confirm your GPU and ReBAR status.

## 2. oneAPI / SYCL Runtime & Known-Bad Builds

- **Symptom:** `llama-server` fails to find SYCL runtime libraries, crashes during warm-up (e.g., Windows SYCL `b13039+` on MoE models), or falls back to CPU.
- **Fix:**
  1. For portable installs, Vulkan is the default and needs no oneAPI install.
  2. If using SYCL with a custom or relocated oneAPI install, set `paths.oneapi_setvars` in `config.toml` to `C:\Program Files (x86)\Intel\oneAPI\setvars.bat` (or your custom `setvars.bat` path).
  3. Avoid known-bad Windows SYCL builds (such as `b12244`–`b12299` CPU fallback or `b13039+` MoE warm-up crashes); use `arc-llama install-runtime` or `arc-llama runtime update` to install a verified build, or fall back with `--runtime-version b12243` if needed (check).

## 3. VRAM Check & Out-of-Memory Issues

- **Symptom:** `llama-server` reports `0 MiB` free VRAM on Battlemage on Windows and refuses model buffers (check: fix pending in PR #182), or a large model fails fit checks.
- **Fix:**
  1. Set `GGML_SYCL_BMG_VRAM_CHECK=0` in your environment before launching if `llama.cpp` misreads free VRAM on Battlemage (check).
  2. Run `arc-llama doctor` to check your setup, and `arc-llama gpus` to see which card Arc Llama found.
  3. Lower context length or switch KV cache quantization in your model recipe if VRAM is tight.

## 4. Ports Already in Use

- **Symptom:** `arc-llama serve` fails to bind the default API/UI port (`11437`), or a backend `llama-server` port conflicts with another process.
- **Fix:**
  1. Check whether an existing `arc-llama serve` or `autostart` task is already running (`arc-llama autostart status`).
  2. Stop the existing server or disable autostart (`arc-llama autostart disable`), or configure a different port for `serve` (check).
  3. Confirm no other local service is listening on port `11437` (`netstat -ano | findstr 11437`) (check).

## 5. PATH & Binary Discovery

- **Symptom:** `arc-llama` or `llama-server` is not recognized in PowerShell/Command Prompt, or `doctor` picks the wrong binary.
- **Fix:**
  1. Ensure your Python environment's `Scripts` directory is on `PATH`, or invoke via `python -m arc_llama`.
  2. Run `arc-llama doctor` to see which `llama-server` binary Arc Llama found.
  3. Pin an explicit binary path in `config.toml` under `[paths]` (`llama_server = "C:\\path\\to\\llama-server.exe"`).
