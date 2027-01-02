# B-Line `v1.5.12` stub server captures

Captured against the real pinned B-Line Docker image in `--stub` mode (no `/dev/dri`, no GPU weights):

- Version: `v1.5.12`
- Image: `ghcr.io/nxtlvlyt/b-line@sha256:7dad4326f031e68b0ba0e4618669cf7fe6f32f78c396d42dfda411b5f73382ca`
- Metadata files: `config.json`, `generation_config.json`, `tokenizer_config.json`,
  `tokenizer-compat/chat_template.jinja`, and `tokenizer-compat/tokenizer.json` from
  `nxtlvltech/Qwen4-35B-A3B-B-Line-int4` at revision `d22d73d8e36bb86eaa60c696c576925df694e557`
- Flags: `--stub --stub-step-ms 25 --host 0.0.0.0 --port <port> --served-model-name qwen4-35b-a3b-24gb --context 512 --slots 2 --api-key-file <file>`
  (plus `--max-output-tokens 128` for `models_ok`, `chat_max_tokens_999_exceeds_output_cap`, and
  `chat_max_tokens_200_exceeds_output_cap`; omitted for `models_ok_no_output_cap`, `model_single`, and
  `chat_max_tokens_exceeds_ctx_no_cap`)
- Notes on specific captures:
  - Host `machine` fields in `/v1/models` responses were replaced with generic placeholders.
  - `chat_stream_usage` keeps the exact opening, reasoning, finish, usage, and `[DONE]` frames (repeated middle SSE frames trimmed).
  - `chat_stream_return_progress` captures only the first 8 lines (`lines[:8]`), so it ends mid-stream; no `prompt_progress` field was emitted in `--stub` mode.
  - `chat_non_stream_extra` sent `repetition_penalty: 1.05`, `repeat_penalty: 1.05`, and `chat_template_kwargs: {"enable_thinking": false}`.
  - `messages_count_tokens_tools` sent a `system` string, one tool definition, and `tool_choice: {"type": "auto"}`; `messages_count_tokens_thinking` sent `thinking: {"type": "enabled", "budget_tokens": 64}`; `messages_count_tokens_effort` sent `output_config: {"effort": "low"}`.
  - Native B-Line `/v1/messages` (`messages_non_stream`, `messages_overflow`) returned `"content": []` when the stub emitted only reasoning tokens.
