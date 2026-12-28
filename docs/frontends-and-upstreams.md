# Frontends and upstreams

## UIs

Two front-ends are bundled and both talk to the same admin endpoints
(`/admin/status`, `/admin/load/{name}`, `/admin/stop/{name}`, `/admin/stop-all`):

- **Web UI** at `http://<host>:<port>/` (default `127.0.0.1:11437`). The Paper
  sidebar links Chat (`/chat`), experimental Work (`/work`), Models (`/`),
  Discover (`/#discover`), and System (`/#system`). Includes saved conversations,
  context meters, model Load/Stop controls, GPU status, and a "Stop all" button.
  Static HTML/CSS/JavaScript with bundled assets and no build step.
- **Terminal UI** via `arc-llama tui` , Textual-based. Bindings: `r` refresh,
  `l` load selected model, `s` stop selected, `S` stop all, `q` quit. Run it
  alongside `arc-llama serve` (or against a remote one with `--server`).

The web UI supports light and dark themes and adapts to desktop and mobile.

## Connect a frontend

The dashboard has a **Connect a frontend** button that opens a guided
integration panel for three choices — Open WebUI, Ollama, and any
OpenAI-compatible client. The panel is copy-only: it shows the exact values
to paste (derived from your configured host/port) with copy buttons, checks
whether Ollama is reachable locally, and lists your already-registered
upstreams. It never sends credentials anywhere and never signs in to or
modifies an external Open WebUI account.

- **Open WebUI** — Shows the exact Base URL (`http://127.0.0.1:11437/v1` by
  default) with a copy button, plus API-key guidance (any non-empty string
  works for loopback calls; remote clients need a valid key once client keys are configured). If the server binds all interfaces, the panel also notes which
  address to substitute when connecting from another machine.
- **Ollama** — Explains the existing `arc-llama upstream add` flow and
  provides a copyable command; registered upstreams are never overwritten.
- **OpenAI-compatible client** — Shows the OpenAI base URL and a copyable
  `curl` example (POSIX and Windows variants) that exercises
  `/v1/chat/completions`.

The data comes from a read-only `GET /admin/integration` endpoint (admin
token-gated like the other admin reads). Everything works offline: the
panel uses no external assets and only probes the local Ollama default
address.

### App recipes

The System page's **Connect a frontend → App recipes** tab includes Continue,
Cline, Zed, SillyTavern, AnythingLLM and Jan. Examples use the current loaded
chat model, falling back to a configured chat model (or a labeled placeholder).
Refresh details after switching models. All six use the OpenAI-compatible API;
Continue has YAML, Zed has a settings block when its context is known (otherwise
form values), with its API key entered separately in the provider UI. Apps
configured through forms have copyable field values
rather than an invented import format. Each recipe links its current official
setup docs. Replace the key placeholder using the localhost/LAN guidance in the
panel; no actual key is included in a recipe. Custom frontend capabilities still
depend on the chosen model.

### Apps that run in Docker

Inside a container, `127.0.0.1` is the container itself, so an app there can't
reach Arc Llama at that address. Use this base URL instead:

```text
http://host.docker.internal:11437/v1
```

- **Docker Desktop (Windows, macOS):** that address works as is.
- **Docker on Linux:** start the container with
  `--add-host=host.docker.internal:host-gateway`, start Arc Llama with
  `arc-llama serve --lan`, and put the API key it creates into the app
  (`arc-llama keys create NAME` makes another one).

### Apps that speak Ollama's API

Set their Ollama address to `http://127.0.0.1:11437`. Chat, generate and the
model list work; pulling models and embeddings don't. The
[compatibility page](compatibility.md#ollama-compatible-api) has the full list.

To reuse models you already
downloaded with Ollama or LM Studio, see
[`arc-llama import`](usage.md#quick-start).

## Open WebUI

[Open WebUI](https://github.com/open-webui/open-webui) is a self-hosted ChatGPT-style interface. arc-llama speaks the OpenAI API, so they wire together directly.

### One command with docker compose

```bash
# GGUF models from $HOME/models; Open WebUI at http://localhost:3000
docker compose up

# Or point at a different model directory
MODELS_DIR=/mnt/data/models docker compose up
```

The first time you open `http://localhost:3000` you'll create a local admin account. arc-llama's models appear automatically in the model picker.

### Manual (bare-metal `arc-llama serve`)

1. Run `arc-llama serve` (listening on `127.0.0.1:11437` by default)
2. In Open WebUI → **Settings → Admin Panel → Connections**, add an OpenAI connection:
   - **Base URL:** `http://127.0.0.1:11437/v1`
   - **API Key:** any non-empty string for loopback access; remote clients need a valid client key or admin token once client keys are configured
3. Models appear immediately in the chat model picker.

If Open WebUI runs in Docker, use the address from
[Apps that run in Docker](#apps-that-run-in-docker).

If Open WebUI and arc-llama are on different machines, replace `127.0.0.1` with the host IP and run `arc-llama serve --host 0.0.0.0` (or set `ARC_LLAMA_HOST=0.0.0.0`).

## LMStudio

LMStudio's local server (port 1234 by default) exposes an OpenAI-compatible API. Add it as an arc-llama upstream and its models appear alongside your local Arc models in a single endpoint — useful for running a second model on a CPU or a different GPU while your Arc card handles local GGUF inference.

```bash
# LMStudio running on the same machine
arc-llama upstream add lmstudio http://127.0.0.1:1234

# LMStudio on the host from inside a Docker container
docker compose exec arc-llama arc-llama upstream add lmstudio http://host.docker.internal:1234
```

LMStudio models appear in `/v1/models` with `owned_by: "upstream:lmstudio"` and requests are proxied transparently — no local llama-server is started for them.

To point Open WebUI (or any other client) at arc-llama only, and let it discover both local Arc models and LMStudio models through the same `/v1` endpoint, no extra configuration is needed — the model list is already merged.

## Upstreams

arc-llama can merge models from other OpenAI-compatible endpoints (e.g. Ollama,
vLLM, or another arc-llama instance) into its own model list and proxy requests
to them transparently:

```bash
# Add an upstream
arc-llama upstream add ollama http://127.0.0.1:11434

# List upstreams
arc-llama upstream list

# Remove
arc-llama upstream remove ollama
```

Upstream models appear in `/v1/models` with `owned_by: "upstream:NAME"` and are
routed directly to the upstream endpoint — no local llama-server is started.
The model list is cached for 30 seconds and refreshed on demand.
