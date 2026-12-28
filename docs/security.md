# Security and remote access

Arc Llama binds to `127.0.0.1` by default. Keep that default for a workstation
used by one person.

Binding to `0.0.0.0`, a LAN address, or a public interface exposes the inference
API to that network. llama-server backends always listen on `127.0.0.1`
regardless of `server.host`, so only Arc Llama's own routes are reachable.

## API keys and LAN mode

`arc-llama serve --lan` binds every interface after asking for confirmation
(`--yes` skips it), creates an API key named `lan` if none exists, and prints
the addresses other devices can use. Manage keys with:

```bash
arc-llama keys create phone     # prints the key once; only its hash is stored
arc-llama keys list             # usage counts and last use
arc-llama keys revoke <id>
```

Keys live in `<state_dir>/api-keys.json` (mode 0600), not in `config.toml`, and
a running server picks up changes immediately. The same operations are
available to admin-token holders at `GET/POST /admin/api-keys` and
`DELETE /admin/api-keys/{id}`.

The rule for `/v1/*` and `/api/*`:

- Loopback callers never need a key.
- Remote callers need `Authorization: Bearer <key>` (or the admin token) once
  at least one key exists.
- With no keys at all, remote callers are let through. This keeps existing
  Docker and LAN setups working; create a key to close it.
- A key file that is damaged or can't be read counts as keys being on. Remote
  callers then need the admin token until you restore or delete the file.
- `/v1/agent` and everything under it always needs the admin token, on this
  machine too, because the agent can read files and run commands. A key is not
  enough.
- `/v1/chats` and everything under it, the saved chats, needs the admin token
  from any other device, because saved agent chats hold file contents. On this
  machine it needs no token when the address is `127.0.0.1` or `localhost`.
  Under any other name, or from a web page of another site, it does. Docker's
  published port counts as another device.

The bundled chat page asks for a key the first time a remote browser is
refused and remembers it in that browser. Without the admin token, that browser
keeps its own chat history, and clearing the site's data deletes it. To give a device you fully
trust the history saved on the server: export the chats there first, clear the
site's data, enter the admin token when the page asks for a key, then import the
export. The admin token also opens settings and the agent, so treat it like a
login to the computer.

A reverse proxy on the same machine connects from loopback, so requests it
forwards skip the key check. If it also sends `Host: 127.0.0.1` or `localhost`
(nginx does by default), or passes on whatever Host a visitor sends, they can
open the saved chats and the admin token too. Have the proxy accept only its own
hostname and pass that on, and block `/admin/session-token`. Enforce authentication in the proxy, or run it on
another host.

Keys are bearer secrets sent in clear text over plain HTTP. On anything but a
trusted home network, put a reverse proxy with TLS and rate limits in front of
Arc Llama, or use a VPN or SSH tunnel.

Set `ARC_LLAMA_ADMIN_TOKEN` to a long random value when running as a service.
Do not place it in browser URLs, logs, screenshots, or a public configuration
repository. The bundled UI can request the token only from a loopback peer and
rejects cross-origin token requests. Configure `ARC_LLAMA_CORS_ORIGINS` with an
explicit comma-separated allowlist when a separate trusted web client needs
browser access.

A website open in your browser can send requests to programs on the same
computer. Arc Llama refuses those on `/v1` and `/api`, unless the website is on
this computer or in `ARC_LLAMA_CORS_ORIGINS`. Apps that aren't websites (desktop
apps, editors, browser add-ons, Open WebUI's server) aren't affected. One gap is
left: a website that points its own name at `127.0.0.1` looks like Arc Llama's
own page and can still use the loaded model. It can't open saved chats or files.

Behind a reverse proxy without TLS, pass the original `Host` header on (nginx:
`proxy_set_header Host $http_host;`), or add the page's address to the list.

Runtime downloads are checked against the release asset size and SHA-256 digest
when GitHub supplies one. Archive paths and special files are validated before
extraction, and a failed install does not replace the working runtime.

Community recipe registries are untrusted input. Downloads have a 16 MiB limit,
full schema and value validation, safe recipe-field allowlists, and atomic
installation. A shared recipe is still advisory: retain the provenance check and
local A/B benchmark unless you have independently verified the source.

Plugins run inside the Arc Llama process with the service account's filesystem
and network access. Install only code you trust and review its declared routes.
Model output is untrusted too; the chat UI escapes raw HTML and filters unsafe
Markdown link and image protocols before inserting rendered content.

## Agent command sandbox on older Linux kernels

On Linux, the built-in agent's shell commands run under Landlock (kernel 5.19 or
newer). Landlock limits where they can write. Only Landlock ABI 4, in Linux 6.7
and newer, can also stop them from opening a TCP connection to Arc Llama's own
port. On kernels from 5.19 to 6.6, a sandboxed command can still reach the local
API, read the session token and start another agent run with wider settings.
On those kernels, leave auto-approve off for Work runs that may run commands, so
every command still waits for your approval. Windows and macOS have no command
sandbox at all.
