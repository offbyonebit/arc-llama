# Multi-GPU and speculative decoding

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

## Multi-GPU

`arc-llama init` registers every Intel GPU it finds. Each model in the config
is bound to a specific PCI slot. Vulkan uses `--device` for a configured index,
a unique name/memory match, or the only listed device. Without a resolved index,
llama.cpp chooses its default; ambiguous multi-device lists produce a warning.
SYCL probes Level Zero devices by
name before setting `ONEAPI_DEVICE_SELECTOR=level_zero:N`; if no unique match
is found, it keeps the configured SYCL index. Explicit model selectors win. Add your second card,
run `arc-llama gpus --refresh` to update `[[gpus]]` without losing model settings, then add models against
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
under hard host-memory limits; see the [incident follow-up](history/incidents/2026-10-01-host-ram-oom-verified-investigation.md).
It also passed a fresh 130429-token prompt in the configured 131072 context,
followed by cached generation and image recognition. Larger images may encode
more slowly on CPU. These results do not establish safety for the previous
all-GPU projector recipe.
