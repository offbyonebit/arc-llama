# Compatibility contract

This contract starts with the 0.9 release line. Changes outside the guarantees
below may still happen during 0.9, but releases will document them.

## Supported hosts

- Windows 10/11 x86-64 and Linux x86-64.
- Python 3.10 through 3.14.
- Native validation is recorded for the **Arc Pro B60 (24 GiB)** on Linux
  (Vulkan and SYCL) and Windows 11 (Vulkan); see the README's Tested hardware
  table.
- Other Battlemage discrete cards (B570, B580, Pro B50, Pro B65, Pro B70) and
  Alchemist (A-series) GPUs are recognized and expected to work through the
  same Vulkan and SYCL runtimes, but no native results have been recorded for
  them yet, so they are not covered by this contract.
- Integrated Intel graphics (Lunar Lake, Panther Lake, Arrow Lake) are detected
  when no discrete Arc card is present, but are not tuned for yet. Hardware
  reports ([issue #71](https://github.com/offbyonebit/arc-llama/issues/71)) move
  a device into the validated list.
- Vulkan is the portable default. SYCL is supported when a compatible Intel
  oneAPI runtime and SYCL llama.cpp build are installed.

macOS is outside the supported hardware matrix because Intel Arc is not a
supported macOS inference target. Other GPU vendors may work through an
upstream server, but Arc Llama does not manage their local runtimes.

## OpenAI-compatible API

Arc Llama supports model discovery through `GET /v1/models` and forwards
non-streaming and streaming requests for:

- `POST /v1/chat/completions`
- `POST /v1/completions`
- `POST /v1/embeddings`

The request and response fields accepted by the active llama.cpp build are
passed through. Arc Llama guarantees routing, model selection, ordinary JSON
errors, and OpenAI-style server-sent event forwarding. A field implemented only
by a particular llama.cpp build remains conditional on that build. The `/admin`,
`/v1/agent`, and `/v1/chats` routes are Arc Llama extensions and are versioned
with this project rather than the OpenAI API.

`GET /health` returns HTTP 503 with `status: starting` until startup completes,
or `status: error` after a startup failure. Once ready it returns HTTP 200;
`status: loading` identifies a model launch, while `status: ok` means no model
launch is in progress.

### Model capabilities

Each local entry in `GET /v1/models` carries `metadata.capabilities`:
`chat` and `completion` for ordinary models (plus `vision` when a projector
or B-Line vision preset is active, and `tools`/`thinking` when supported by
llama.cpp template/runtime checks), only `embedding` for embedding models
(`embedding = true`), or only `rerank` for rerankers (`reranking = true`).

- **Vision-language models.** A model whose recipe has `mmproj` starts with
  `--mmproj` and accepts OpenAI `image_url` content parts in
  `/v1/chat/completions`. `arc-llama scan`, `add`, and `run` attach a
  projector from the model's folder automatically: one whose name shares
  the model's family (`mmproj-gemma-3-...`), or a generic `mmproj-F16.gguf`
  when every model in the folder is the same family. Hugging Face downloads
  fetch the repo's projector beside the model. Image requests to a model
  without a projector fail with HTTP 400 before any model is loaded. The
  projector's size counts toward the VRAM fit; set `mmproj_offload = false`
  to keep it on the CPU.
- **Rerankers.** `POST /v1/rerank` forwards to a model whose recipe sets
  `reranking = true`. Other models are refused with HTTP 400.
- **Split GGUFs.** Files named `<name>-00001-of-0000N.gguf` register as one
  model. Only the first shard is listed, sizes and VRAM fit cover every
  shard, Hugging Face downloads fetch all shards, and a missing shard fails
  with `shard_missing` before llama-server starts.

## Ollama-compatible API

Arc Llama also provides a small compatibility surface for Ollama-aware clients:

- `GET /api/tags` returns registered local and upstream models.
- `POST /api/chat` translates text, base64 PNG/JPEG/GIF/WebP images, function
  tools and tool-result history to the OpenAI chat path. Tool arguments return
  as JSON objects. Streamed argument fragments are assembled before a complete
  tool-call event is emitted; ordinary text streams immediately as NDJSON.
- `POST /api/generate` translates `prompt`, `system` and optional images to the
  same chat path, returning Ollama `response` text in JSON or NDJSON.
- Both accept `format: "json"` or a JSON schema object through OpenAI
  `response_format`. Sampling options supported here are `temperature`,
  `top_p`, `top_k`, `min_p`, `stop`, `seed`, `repeat_penalty` and `num_predict`.
  Actual tool, vision and schema enforcement still depends on the model and
  active llama-server build.
- `POST /api/show` returns basic local-library details, known GGUF architecture
  and context metadata, configured context parameters and capability tags.
  Unavailable templates, licenses, quantization/parameter counts and full
  tokenizer metadata are omitted; `verbose: true` is refused explicitly.
- `GET /api/ps` lists ready local models with known file sizes and basic
  details. It omits unmeasured VRAM allocation, content digests and per-request
  expiration times. Upstream-server residency is not observable here.

Common client settings `keep_alive` and server load options such as
`num_ctx`, `num_gpu`, `num_thread`, `num_batch`, `main_gpu`, `use_mmap`,
`use_mlock`, `numa`, `low_vram`, `f16_kv`, `logits_all`, `vocab_only` and
`num_gqa` are accepted and ignored. Configure model lifetime, context and runtime
settings in Arc Llama's controls. `think` (`true`, `false`, or an effort level
such as `"low"` or `"none"`) is translated for `/api/chat` and `/api/generate`
the same way as the chat **Think** control.
Unmappable prompt controls (raw/templates/suffixes and legacy encoded context)
and unknown options return clear errors. Load-only empty requests are refused
rather than being treated as chat generation. Invalid upstream tool arguments
or truncated streams return errors; a failed stream does not emit a successful
completion marker.

Field names and response shapes follow the
[public Ollama API documentation](https://github.com/ollama/ollama/blob/main/docs/api.md)
(accessed 2026-11-16). Tests exercise controlled upstream responses; they do not
establish native GPU inference, model tool quality or JSON-schema enforcement.

The Ollama routes translate requests into Arc Llama's existing model router;
they do not implement Ollama model storage, Modelfiles, or runtime management.

## Configuration compatibility

Existing documented keys are preserved throughout the 0.9 line. New optional
keys receive defaults when an older configuration is loaded. Removing or
changing the meaning of a documented key requires a schema-version change, an
automatic migration where feasible, and a changelog entry. Unknown keys may be
ignored and must not be used as the only copy of user data.

Recipes and community registries are treated as advisory inputs. Unsupported
recipe fields are ignored or rejected, and shared performance claims do not
become active without the command's provenance and local measurement gates.

## Experimental features

Multi-GPU scheduling, speculative strategies beyond target-only fallback,
agents, MCP tools, plugins, and the audio-companion contract are experimental
for 0.9. They may gain fields or stricter validation between minor releases.
Core single-GPU inference, runtime installation, model registration, routing,
and the three OpenAI-compatible endpoints above are the stabilization target.

### Splitting one model across GPUs (experimental)

A recipe can spread one model over several cards with `tensor_split` (one
proportion per card, for example `[1, 1]`) and `split_gpus` (the cards' PCI
slots, including the model's own GPU). Every listed GPU must be enabled and
use the same backend. The launcher exposes all of them to llama-server
(`ONEAPI_DEVICE_SELECTOR` or `--device`), and the fit check
counts their combined VRAM. An invalid combination falls back to the model's
single GPU with a warning.

## Anthropic Messages compatibility

`POST /v1/messages` translates Messages requests through the same local/upstream
chat proxy as `/v1/chat/completions`. Use a registered model name or alias, not a
hosted model name unless that name exists in your registry. Remote access follows
the existing client-key rules; this route accepts either `x-api-key` or
`Authorization: Bearer <key>`. If both are supplied, Bearer takes precedence.
Beta/version headers are accepted without enabling hosted service features.

Supported request shapes include string or text-block system prompts (including
mid-history `system` messages, which are folded into the next user turn, skipping
empty ones); user and assistant text; base64 PNG/JPEG/GIF/WebP images; inline
text, content-block, and base64 PDF `document` blocks (including inside
`tool_result`); client tools with `input_schema`; assistant `tool_use`,
`thinking`, `redacted_thinking`, and user `tool_result` blocks; tool selection
and parallel call control; `max_tokens`, `temperature`, `top_p`, `top_k`,
`stop_sequences` and `stream`. Tool errors are preserved as labeled tool output.
Metadata, cache hints, hosted service-tier/speed/geography hints, and other
unknown extra fields (such as `context_management`, `diagnostics`, `fallbacks`,
`safeguards`, and `output_config.task_budget`) are accepted and ignored (unknown
field names are logged once). They do not enable prompt caching, hosted tools or
geography guarantees locally.

`thinking: {"type":"adaptive"}` and `thinking: {"type":"enabled"}` enable
runtime template thinking; `disabled` disables it. An enabled request's
`budget_tokens` is accepted and ignored: a fixed thinking budget is not enforced
by the local runtime. Prior assistant `thinking` blocks are forwarded as
`reasoning_content` so the model template decides what to keep;
`redacted_thinking` blocks are dropped. `output_config.effort` maps to
`reasoning_effort`, and its JSON schema format maps to OpenAI `response_format`.
These remain dependent on the chosen runtime/template. `thread`, `mcp_servers`,
`container`, and `return_progress` return a 400 rather than silently dropping
chat state, tools, or incompatible stream-control flags.
Server-executed tools, document URLs or file IDs, and image-only scanned PDFs
are rejected with clear errors.

Responses contain thinking blocks (`{"type":"thinking","thinking":...,"signature":""}`
when the engine returns `reasoning_content` or, if missing, `reasoning`),
text/tool-use blocks, JSON object tool inputs, stop reasons and token usage.
Length and tool-call finishes map to `max_tokens` and `tool_use`.
An explicitly reported matched stop string maps to `stop_sequence`; a generic
OpenAI `stop` without that information maps to `end_turn` because it cannot
identify whether a custom sequence or ordinary end-of-turn ended generation.
Usage counts are forwarded, not estimated: an unreported count is zero and does
not establish that no tokens were consumed. No hosted cache-token counts are
invented.

Streams emit `message_start`, indexed content block start/delta/stop events,
`message_delta` and `message_stop`. Thinking is streamed first in its own block
with `thinking_delta`, followed by an empty `signature_delta` and
`content_block_stop` before any text block starts. Text is forwarded incrementally. Tool
metadata/arguments are collected until completion so split names/IDs and
parallel calls form stable blocks; argument fragments then use
`input_json_delta`. Final usage arrives in `message_delta`. A malformed,
truncated or failed upstream stream emits `error` without a success terminator.
Disconnects close the existing proxy's response/client and release local work.

```sh
curl http://127.0.0.1:11437/v1/messages \
  -H 'content-type: application/json' \
  -H 'x-api-key: YOUR_ARC_KEY' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"YOUR_REGISTERED_MODEL","max_tokens":128,"messages":[{"role":"user","content":"Hello"}]}'
```

`POST /v1/messages/count_tokens` accepts the same Messages body without
requiring `max_tokens`, accepts `x-api-key` or `Authorization: Bearer <key>`,
and returns `{"input_tokens": N}`. When a llama.cpp model is loaded, Arc Llama
asks the engine's `/v1/chat/completions/input_tokens` endpoint (falling back to
template tokenization for text-only requests on older engines, or to an
estimate when images are present); loaded B-Line models are asked at
`/v1/messages/count_tokens` for text-only requests (images fall back to an
estimate); unloaded models return an estimate without loading the model. To keep Claude Code compacting at your model's real limit instead of
assuming a larger default, you can set `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to the
per-slot context size (`ctx // parallel` when `parallel > 1`, otherwise `ctx`);
its effect can depend on the model name and has not yet been verified live with
Claude Code.

`GET /v1/models/{id}` returns a single model entry using the same schema as
`GET /v1/models`, including IDs containing slashes (`org/repo:tag`).

`POST /v1/responses` proxies directly to the engine's `/v1/responses` endpoint
and allows streamed responses to end without an OpenAI `data: [DONE]` marker.

Contract sources, accessed 2026-11-16:
[Messages request/response reference](https://platform.claude.com/docs/en/api/messages/create),
[stream event reference](https://platform.claude.com/docs/en/build-with-claude/streaming),
and [the Python SDK request fields](https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/resources/messages/messages.py).
A [CLI report](https://github.com/anthropics/claude-code/issues/68551) describes
adaptive thinking/cache hints sent to custom endpoints; this is reported client
behavior, not a measured CLI session here. Automated compatibility checks use
controlled upstream responses; no complete external CLI workflow is claimed.
