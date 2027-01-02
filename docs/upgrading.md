# Upgrading and rolling back

Arc Llama keeps its settings in one TOML file: `~/.config/arc-llama/config.toml` on Linux (or
`$XDG_CONFIG_HOME/arc-llama/config.toml`), `%APPDATA%\arc-llama\config.toml` on Windows, or the file
given with `--config`. This page says what happens to that file when you move between versions.

Arc Llama keeps two kinds of state, and they move between versions differently:

- **Configuration:** the TOML file above.
- **Application data:** under `paths.state_dir`, which defaults to `~/.local/state/arc-llama` (or
  `$XDG_STATE_HOME/arc-llama`), or `%LOCALAPPDATA%\arc-llama` on Windows. It includes:
  - chats (`chats/`);
  - Work projects and jobs (`work/work.sqlite3` plus job copies);
  - Work conversations, profiles and Undo backups;
  - installed runtimes and harnesses;
  - caches.

## Upgrading

Upgrading keeps every setting. Configs written by 0.8.0, 0.9.0, 0.9.1.2 and 1.0.0 load in this version
with every value unchanged and no warnings; settings added since then start at their defaults.
Nothing to do by hand.

### 1.0 and 1.1

**Configuration:** fully compatible in both directions.
- Upgrading keeps all 57 settings 1.0.0 writes.
- Rolling back costs nothing: 1.0.0 already keeps settings it doesn't know. That includes 1.1's
  `agent.opencode_bin` and `agent.hermes_bin`, which 1.0.0 doesn't use, so Work on 1.0.0 falls back
  to OpenCode or Hermes on `PATH`.
- Unknown sections, unknown keys inside known sections and unknown keys inside model entries all
  survive saves by either version.
- One difference: 1.0.0 writes `ARC_LLAMA_ADMIN_TOKEN` from the environment into the file when it
  saves; 1.1 does not.

**Chats and Work jobs:** the storage formats are identical in 1.0.0 and 1.1, so no migration runs
either way. Moving between them:
- keeps every chat, including interrupted replies;
- keeps workspaces and jobs;
- never runs a completed job again;
- pauses a job whose model call was cut off by the restart, for manual resume; that call is never
  replayed.

The rehearsal results are in `docs/history/release-readiness-1.1.md`.

## Rolling back to an older version

An older version starts with a newer config, but it does not know the settings added after it. It
logs one line for each, such as:

```
Ignoring unknown config key 'llama_server' in ModelConfig
```

and runs without them. **If the older version then saves the config** (for example after a change
in the dashboard or a model download), those settings are removed from the file. Upgrading again
brings them back at their defaults, not your values.

Settings a rollback can reset:

| Rolling back to | Settings reset once that version saves |
|---|---|
| 0.9.0 or 0.9.1.x | Per-model `llama_server` and `env` (dedicated runtimes); `server.inference_first_response_seconds`, `server.inference_stream_idle_seconds` |
| 0.8.x | The above, plus `server.switch_drain_seconds` |

To roll back without losing them:

1. Stop Arc Llama and copy the config file somewhere safe:
   - **Linux:** `cp ~/.config/arc-llama/config.toml ~/arc-llama-config.before-rollback.toml`
   - **Windows (PowerShell):** `Copy-Item "$env:APPDATA\arc-llama\config.toml" "$HOME\arc-llama-config.before-rollback.toml"`
2. Install the older version and use it.
3. After upgrading again, copy the saved file back before starting Arc Llama.

## Automatic config backups

The first time a new version of Arc Llama saves an existing `config.toml`, it keeps a private copy
next to it named `config.toml.bak-<UTC-timestamp>-<old-version>` (using `unknown` the first time
no prior version was recorded). On Linux the backup uses owner-only permissions (`0600`). Arc Llama
keeps the last three automatic backups and ignores backup failures so saving still succeeds.

The last version that saved each config is recorded in `config-version.json` inside `paths.state_dir`.
To restore one of those copies, stop Arc Llama and replace `config.toml` with the backup file:

- **Linux:** `cp -p ~/.config/arc-llama/config.toml.bak-<stamp>-<version> ~/.config/arc-llama/config.toml`
- **Windows (PowerShell):** `Copy-Item "$env:APPDATA\arc-llama\config.toml.bak-<stamp>-<version>" "$env:APPDATA\arc-llama\config.toml" -Force`

## Backing up before an upgrade

Automatic backups protect only `config.toml`. They do **not** protect chats or Work jobs: in the
1.1 rehearsal, a failed upgrade that damaged `work/work.sqlite3` left Work unreadable after a
config-only restore. To be able to return to exactly where you were:

1. Stop Arc Llama (`systemctl --user stop arc-llama.service`, or stop `arc-llama serve`). Copying
   while it runs can capture a half-written database.
2. Copy the config folder (the config file and your skills) and the whole state directory:

   **Linux:**

   ```bash
   mkdir -p ~/arc-llama-backup
   cp -a ~/.config/arc-llama ~/arc-llama-backup/config
   cp -a ~/.local/state/arc-llama ~/arc-llama-backup/state
   ```

   **Windows (PowerShell):**

   ```powershell
   $backup = "$HOME\arc-llama-backup"
   New-Item -ItemType Directory -Force -Path $backup | Out-Null
   Copy-Item -Recurse -Force "$env:APPDATA\arc-llama" "$backup\config"
   Copy-Item -Recurse -Force "$env:LOCALAPPDATA\arc-llama" "$backup\state"
   ```

   Use your `--config` path, `paths.state_dir` and `paths.skills_dir` if you changed them. Downloaded
   models (`paths.models_dir`) are not touched by upgrades and need no copy. The state directory also
   holds installed runtimes and harnesses, which can be large. Excluding `runtime/` (`runtime\`) and
   `harnesses/` (`harnesses\`) is safe; they can be reinstalled.
3. Upgrade and start Arc Llama.
4. If the upgrade fails: stop Arc Llama, install the previous version, replace both folders with the
   copies, then start it:

   **Linux:**

   ```bash
   rm -rf ~/.local/state/arc-llama
   cp -a ~/arc-llama-backup/state ~/.local/state/arc-llama
   rm -rf ~/.config/arc-llama
   cp -a ~/arc-llama-backup/config ~/.config/arc-llama
   ```

   **Windows (PowerShell):**

   ```powershell
   $backup = "$HOME\arc-llama-backup"
   Remove-Item -Recurse -Force "$env:LOCALAPPDATA\arc-llama"
   Copy-Item -Recurse -Force "$backup\state" "$env:LOCALAPPDATA\arc-llama"
   Remove-Item -Recurse -Force "$env:APPDATA\arc-llama"
   Copy-Item -Recurse -Force "$backup\config" "$env:APPDATA\arc-llama"
   ```

The backup contains your chats and the admin token, so keep it private. The config file is saved
with owner-only permissions; `cp -a` keeps them.

From 1.1 on, Arc Llama keeps settings it does not recognise: a config written by a later version
keeps those settings when an older 1.1+ version saves it, so rolling back from future releases does
not lose them. For the historical 1.0 → 1.1 → 1.0 → 1.1 rehearsal record, see
`docs/history/release-readiness-1.1.md`.

## Checking it yourself

`scripts/check_config_versions.py` installs published releases in throwaway environments (no GPU,
no model, your real config untouched) and repeats both round trips:

```
.venv/bin/python scripts/check_config_versions.py --versions 0.8.0 0.9.1.2
```

The automated suite runs the same checks on fixtures those releases wrote
(`tests/test_config_versions.py`).
