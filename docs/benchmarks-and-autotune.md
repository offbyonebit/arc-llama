# Benchmark & autotune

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

A chat that arrives during a background sweep ends it. The model goes back to its old settings and is loaded again,
and auto-tune waits 30 minutes before it tries that model again, then 2 hours, then 12 hours. "Tune now" on the page
doesn't wait.

arc-llama also probes your `llama-server --help` once per binary to emit the
right flag dialect (`-fa on|off|auto` on current builds vs boolean `-fa` on
pre-b6300 ones), so hand-built and prebuilt binaries both work. For runtimes
with the relevant flags, host prompt cache is capped at a quarter of RAM up to
8 GiB (4 GiB if RAM is unknown), with eight context checkpoints. Explicit model
flags or `LLAMA_ARG_CACHE_RAM` / `LLAMA_ARG_CTX_CHECKPOINTS` take precedence.
