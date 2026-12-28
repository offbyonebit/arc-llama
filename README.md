# Arc Llama

[![Arc Llama 1.3 trailer: the chat model picker lists your models, model settings show whether a change fits in memory before you load, thinking turns on or off per chat, a follow-up message queues while a reply streams, Word, Excel and PowerPoint files drop into chat, a QR code opens Chat on your phone, and setup recipes cover Continue, Cline, Zed, SillyTavern, AnythingLLM and Jan](https://raw.githubusercontent.com/offbyonebit/arc-llama/322978a18b54d95a4820525c251121abd8e2007b/docs/media/trailer-1.3.webp)](https://github.com/offbyonebit/arc-llama/blob/322978a18b54d95a4820525c251121abd8e2007b/docs/media/trailer-1.3.mp4)

<sub>Click for the version with sound. Music: "Dear Mr Super Computer" by HoliznaCC0, via [Free Music Archive](https://freemusicarchive.org/music/holiznacc0/power-pop/dear-mr-super-computer/), [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).</sub>

## Speed

Measured via `POST /completion` (`cache_prompt:false`, ~1k prompt, `n_predict=64`, `timings.*_per_second`). Numbers come from [`bench_results/SUMMARY.md`](bench_results/SUMMARY.md) (commit date `2026-07-10`); MTP decode tok/s is noisy (~19-24 tok/s across 5 runs on the same config).

| GPU | Model | Quant | Backend | Context | Prompt tok/s | Decode tok/s | Date |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| Arc Pro B60 | Qwen3.6-27B-MTP | Q4 | SYCL | 32,768 | 340.50 | 16.86 | 2026-07-10 |
| Arc Pro B60 | Qwen3.6-27B-MTP | Q4 | SYCL | 120,832 | 339.58 | 20.98 | 2026-07-10 |
| Arc Pro B60 | Qwen3.6-27B-MTP | Q4 | SYCL | 131,072 | 338.78 | 16.46 | 2026-07-10 |
| Stock `llama-server` vs Arc Llama tuned | Same card and model | Same | Same | Same | [to fill] | [to fill] | [to fill] |

> Run local LLMs on your Intel Arc GPU with one command.

Arc Llama is the easy way to run llama.cpp on an Intel Arc GPU. It detects your
card (A770, B580, Pro B60, Pro B70 and the rest of the Alchemist, Battlemage
and Lunar Lake lineup), installs a verified portable llama.cpp runtime (Vulkan
by default, SYCL when you ask for it), downloads a model that fits your VRAM,
and serves it with a web UI and OpenAI and Ollama compatible APIs. Think of it
as an Ollama alternative built for Arc: it handles the Arc specific gotchas so
you don't have to find them the hard way.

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

[![Arc Llama interface tour: models, discovery, runtime checks, chat, system status, and Work](https://raw.githubusercontent.com/offbyonebit/arc-llama/v1.1.0/docs/showcase/cover.png)](https://github.com/offbyonebit/arc-llama/blob/main/docs/showcase/01-models.md)

**[Click through the screenshot tour](https://github.com/offbyonebit/arc-llama/blob/main/docs/showcase/01-models.md)** ·
[All screenshots and interactive gallery](https://github.com/offbyonebit/arc-llama/blob/main/docs/showcase/README.md)

Release notes for every version are in the [changelog](https://github.com/offbyonebit/arc-llama/blob/main/CHANGELOG.md) and on the
[releases page](https://github.com/offbyonebit/arc-llama/releases).

> ⭐ If this saved you a few hours, a star on this repo keeps me building.

## What you get

- **Finds your GPUs and models.** `arc-llama init` detects every Intel GPU
  (Alchemist, Battlemage, Lunar Lake) and registers every `.gguf` under your
  scan paths with a recipe sized to your VRAM.
- **Arc gotchas handled.** Per-arch SYCL profiles set the right env vars and
  strip known-bad ones. Context, KV cache type and `-ngl` default from detected
  VRAM and model size.
- **OpenAI and Ollama compatible APIs** at `http://127.0.0.1:11437/v1/...` and
  `/api/...`, as described in the [compatibility contract](https://github.com/offbyonebit/arc-llama/blob/main/docs/compatibility.md).
- **Web UI and terminal UI.** Chat, model management, Hugging Face discovery,
  system status and experimental Work agents at `http://127.0.0.1:11437/`, or
  `arc-llama tui` in the terminal.
- **One process per model**, swapped in and out by a router, single-resident by
  default.
- **Background autotune** measures a faster recipe in the next idle window and
  steps aside when a real request arrives.
- **B-Line for Battlemage (Linux).** One click adds [B-Line](https://github.com/nxtlvlyt/b-line) by nxtlvltech, an
  engine made for these cards, with Qwen4 35B on a 24 GB card. See [B-Line](https://github.com/offbyonebit/arc-llama/blob/main/docs/b-line.md).
- **No lock-in.** It uses your `llama-server` binary, and plugins add routes
  without touching the inference core.

The full list is in [What you get](https://github.com/offbyonebit/arc-llama/blob/main/docs/features.md).

## Quick start

```bash
pip install arc-llama
arc-llama start            # guided browser setup, from card detected to first answer
```

Or step by step:

```bash
arc-llama init             # detect GPUs and write a starter config
arc-llama install-runtime  # portable Vulkan llama-server (--backend sycl for SYCL)
arc-llama doctor           # check what was found
arc-llama serve            # OpenAI-compatible API and web UI on 127.0.0.1:11437
```

`arc-llama run <model>` takes a registered name, a local GGUF or a Hugging Face
`repo:quant` and does all of the above in one go. `arc-llama import --from ollama`
or `--from lmstudio` reuses weights you already have. The
[full quick start](https://github.com/offbyonebit/arc-llama/blob/main/docs/usage.md#quick-start) covers every option, the systemd
unit and a first `curl` request.

## Tested hardware

The recorded native validations below used the candidates, models and recipes in
the linked reports (Linux: 0.9.0rc2; Windows: the 1.0 development branch). They do
not establish validation for every driver, model, or later release.

| GPU | Platform | Backend | Recorded validation |
| --- | --- | --- | --- |
| Arc Pro B60 (24 GiB) | Linux | Vulkan and SYCL | [Native release validation](https://github.com/offbyonebit/arc-llama/blob/main/docs/release-validation-linux-2026-10-03.md) |
| Alchemist (A-series) | Linux / Windows | Vulkan / SYCL | Hardware reports [requested](https://github.com/offbyonebit/arc-llama/issues/71) |
| Lunar Lake | Linux / Windows | Vulkan / SYCL | Hardware reports [requested](https://github.com/offbyonebit/arc-llama/issues/71) |
| Arc Pro B60 (24 GiB) | Windows 11 | Vulkan | [Native Windows validation](https://github.com/offbyonebit/arc-llama/blob/main/docs/release-validation-windows-2026-10-22.md) |

Alchemist and Lunar Lake are detected and use the same runtimes, so they are
expected to work, but they stay outside the [compatibility
contract](https://github.com/offbyonebit/arc-llama/blob/main/docs/compatibility.md) until a native result is recorded.

Have one of these devices? [Submit a hardware validation report](https://github.com/offbyonebit/arc-llama/issues/new?template=hardware-validation.yml)
with your environment, configuration, and observed results. Reports can include
checks you have not run; mark them as “not run” so the remaining coverage is clear.

## Requirements

- **Linux:** kernel 6.14+ recommended for Battlemage (`xe`) or 5.17+ for
  Alchemist (`i915`), and your user in the `render` and `video` groups.
- **Windows:** Windows 10/11 with Intel Arc graphics drivers installed.
- **Both:** ReBAR enabled in BIOS, and a `llama-server` built with SYCL or
  Vulkan (`arc-llama install-runtime` gets you a portable one).

`arc-llama doctor` checks these for you. The [full requirements](https://github.com/offbyonebit/arc-llama/blob/main/docs/gpu-setup.md#requirements),
including building a SYCL `llama-server` and pointing at a custom oneAPI
install, are in [GPU setup](https://github.com/offbyonebit/arc-llama/blob/main/docs/gpu-setup.md).

## Docs

- <a name="updating-llamacpp-safely"></a><a name="thinking-models"></a><a name="starting-at-windows-login"></a><a name="keeping-long-chats-usable"></a><a name="context-budgets-and-interrupted-answers"></a><a name="choosing-a-model-download-disk"></a><a name="chat-from-a-phone"></a>[Using Arc Llama](https://github.com/offbyonebit/arc-llama/blob/main/docs/usage.md): full quick start, updating llama.cpp, thinking models, Windows login, long chats, context budgets, download folders, chat from a phone, the model watchdog
- <a name="work-local-project-conversations"></a><a name="supported-agents"></a><a name="resume-context-and-file-changes"></a><a name="copy-based-project-jobs"></a>[Work: local project conversations](https://github.com/offbyonebit/arc-llama/blob/main/docs/work-overview.md): agents, sessions, undo and the command sandbox. More in [Work details](https://github.com/offbyonebit/arc-llama/blob/main/docs/work.md) and [Work harness details](https://github.com/offbyonebit/arc-llama/blob/main/docs/work-harnesses.md)
- <a name="benchmark--autotune"></a>[Benchmark & autotune](https://github.com/offbyonebit/arc-llama/blob/main/docs/benchmarks-and-autotune.md)
- <a name="multi-gpu"></a><a name="speculative-decoding"></a><a name="tune-mtp-speculation-on-your-hardware"></a>[Multi-GPU and speculative decoding](https://github.com/offbyonebit/arc-llama/blob/main/docs/multi-gpu-and-speculative.md), including MTP tuning
- <a name="uis"></a><a name="connect-a-frontend"></a><a name="open-webui"></a><a name="lmstudio"></a><a name="upstreams"></a>[Frontends and upstreams](https://github.com/offbyonebit/arc-llama/blob/main/docs/frontends-and-upstreams.md): web UI, terminal UI, Open WebUI, LM Studio, app recipes, upstream endpoints
- <a name="container"></a>[Container](https://github.com/offbyonebit/arc-llama/blob/main/docs/container.md)
- <a name="configuration-reference"></a><a name="update-check-off-by-default"></a>[Configuration reference](https://github.com/offbyonebit/arc-llama/blob/main/docs/configuration.md), including the opt-in update check and [per-model runtimes](https://github.com/offbyonebit/arc-llama/blob/main/docs/per-model-runtimes.md)
- [GPU setup](https://github.com/offbyonebit/arc-llama/blob/main/docs/gpu-setup.md), [security](https://github.com/offbyonebit/arc-llama/blob/main/docs/security.md) and [upgrading](https://github.com/offbyonebit/arc-llama/blob/main/docs/upgrading.md)
- [B-Line](https://github.com/offbyonebit/arc-llama/blob/main/docs/b-line.md): what it needs, what it does on your PC, how to remove it
- <a name="architecture"></a>[Architecture](https://github.com/offbyonebit/arc-llama/blob/main/docs/architecture.md)
- <a name="why-not-just-use-ollama--vllm"></a>[Why not just use Ollama / vLLM?](https://github.com/offbyonebit/arc-llama/blob/main/docs/comparison.md)
- <a name="path-to-10"></a>[1.0 release plan](https://github.com/offbyonebit/arc-llama/blob/main/docs/1.0-plan.md) and the [changelog](https://github.com/offbyonebit/arc-llama/blob/main/CHANGELOG.md)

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

MIT , see [LICENSE](https://github.com/offbyonebit/arc-llama/blob/main/LICENSE).
