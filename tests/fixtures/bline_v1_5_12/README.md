# B-Line `v1.5.12` stub server captures

Captured against the real pinned B-Line Docker image in `--stub` mode (no `/dev/dri`, no GPU weights):

- Version: `v1.5.12`
- Image: `ghcr.io/nxtlvlyt/b-line@sha256:7dad4326f031e68b0ba0e4618669cf7fe6f32f78c396d42dfda411b5f73382ca`
- Metadata files: `config.json`, `generation_config.json`, `tokenizer_config.json`,
  `tokenizer-compat/chat_template.jinja`, and `tokenizer-compat/tokenizer.json` from
  `nxtlvltech/Qwen4-35B-A3B-B-Line-int4` at revision `d22d73d8e36bb86eaa60c696c576925df694e557`
- Flags: `--stub --stub-step-ms 25 --host 0.0.0.0 --port <port> --served-model-name qwen4-35b-a3b-24gb --context 512 --slots 2 --api-key-file <file>`
  (plus `--max-output-tokens 128` for the `models_ok` and server-cap overflow captures; omitted for
  `models_ok_no_output_cap`, `model_single`, and `chat_max_tokens_exceeds_ctx_no_cap`)
- Host `machine` fields in `/v1/models` responses were replaced with generic placeholders, and the
  repeated middle SSE chunks in `chat_stream_usage` were trimmed while keeping the exact opening,
  reasoning, finish, usage, and `[DONE]` frames.
