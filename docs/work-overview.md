# Work: local project conversations

Enable **Work (experimental)** in **System → Agents for Work**. The switch saves
`work_mode = true` in the `[server]` section of your config (default `false`).
Reload the page to update navigation; the server needs no restart. New CLI
invocations read the same setting, including a config selected with `--config`.
Changing the switch uses the same admin authentication as other settings.
Work lets an agent read files, make edits and run commands in a project folder.

You can also enable Work when starting the server:

```bash
ARC_LLAMA_EXPERIMENTAL_AGENT=1 arc-llama serve
```

For a service installation, set the variable in the service environment and
restart the service. Open **Work** in the sidebar (or `/work`), choose a model
and a project folder on the server, select an **Agent**, and send a task.
Follow-ups retain earlier conversation context. The activity display shows
startup, thinking, writing, tool execution, and pending approvals as reported
by the agent. Use **Stop** to cancel the active task.

## Supported agents

Work integrates each harness through an adapter; support is specific to the
agents below. Install external agents from the Agent menu or System page,
or make an existing installation available to the process running Arc Llama.

| Agent | Integration | Available controls |
| --- | --- | --- |
| Built-in | Included with Arc Llama | File/command tools, approvals, and optional auto-approve |
| OpenCode | Installed `opencode` executable | Streamed replies, approvals, tool profiles, and native slash commands |
| Hermes Agent | Installed `hermes` with ACP support | Streamed replies and thought activity, file-edit and flagged-command approvals; no auto-approve |

Arc Llama uses `agent.opencode_bin` first, then `ARC_LLAMA_OPENCODE_BIN` or PATH.
The Agent menu offers managed copies beside external OpenCode or Hermes installations. OpenCode
uses its existing project/user tool setup. Named tool profiles let you choose
which MCP servers, skills, web tools, and other tools a task can use.
Type `/` in the composer to see available commands, including Work's `/compact`.

For Hermes, `hermes acp --check` should succeed. Arc Llama discovers the binary
through `agent.hermes_bin`, then `ARC_LLAMA_HERMES_BIN` or PATH. Each task uses an isolated
Hermes home; global Hermes credentials, MCP configuration, skills, and memory
are not imported. Primary and auxiliary model requests use Arc Llama's selected
local model, with cloud fallback disabled. Hermes uses its native approval
policy: file edits and flagged commands ask, while routine commands can run
under that policy. OpenCode profiles and native slash commands are unavailable
for Hermes. See [Work harness details](work-harnesses.md).

## Resume, context, and file changes

Open **Sessions** in Work to reopen a saved conversation with its project,
model, agent selection, and earlier tasks, then send a follow-up. This restores
the conversation; it does not restart an interrupted process. Chat has a
separate **History** control for saved chats.

The Work context meter shows token usage against the model's context limit and
flags partial or approximate counts. Before an external agent's first request,
its instructions and tools are not yet counted. Once inference starts, the
meter counts the full model request; exactness depends on the local runtime's
counting support. Use **Compact session** or `/compact <focus>` after a task
finishes to summarize earlier context. The full session stays saved, but a
summary can omit details.

Conversational Work operates in the selected project folder. Review the file
changes after a task—including after pressing **Stop** or losing the
connection—and use **Undo** while the server still holds the run's backup.
Undo refuses to overwrite later independent edits and may be unavailable for
large projects or files. Reopened sessions retain change history and keep
**Undo** available while the run's backup is still on the server. On Linux, the built-in agent's shell
commands run under Landlock (kernel 5.19+; `arc-llama doctor` shows whether it
is on, and each command's output says so when it isn't): they can only create, change or
delete files inside the project folder, temp folders and your cache folder
(`~/.cache`, which Go, uv and pip need), and get "Permission denied" elsewhere. They can still read anything you can read, use the network
and change file permissions, so this limits accidents, not a determined attacker.
On Linux 6.7 and newer they also can't connect to Arc Llama's own API port. On older
kernels they can, so a command could use the local admin API to start another run;
there, leave auto-approve off for Work runs that may run commands.
Set `ARC_LLAMA_COMMAND_SANDBOX=off` to turn it off. OpenCode and Hermes run
commands under their own policies, and Windows has no command sandbox.
Connected tools may access external services according to the harness setup.

## Copy-based project jobs

The earlier project-job interface remains at `/workbench`. Register a project
folder, choose a local model, and save project instructions and permissions.
New jobs use an independent copy of the current regular files, including
uncommitted edits. Your original project stays unchanged until you review and
explicitly apply a job's changes. Undo restores the original file contents and
refuses to overwrite later independent edits.

Jobs run independently of the browser. Progress, tool results, approvals, and
conversation state are saved after each step. Pause takes effect between steps.
A server restart pauses interrupted work; uncertain tool operations require your
review before resume and are never automatically repeated. Commands need a
separate approval for each exact call. File-edit permission applies only to the
job copy, and saved project-setting changes apply to future jobs.

Work supports file-only jobs across platforms. Optional commands require Linux,
Bubblewrap, prlimit, and a working systemd user session. The command sandbox has
no host-home, network, or GPU access; only its project copy is writable, along
with a temporary directory. It uses aggregate memory/process limits, a CPU quota,
and time/output/file-size limits. There is no fallback to an unrestricted shell.

Copies exclude Git metadata, environments, dependencies, build outputs, `.env`
files, and symbolic links. Limits: 4000 files, 16 MiB per file, 128 MiB per copy,
20 retained copies, and 30 model turns per job. Project virtual environments and
MCP/user-skill tools are not exposed in these copy-based jobs. Commands use
installed OS tools. A finished agent run still needs review; a completed job is
not a claim that its code passed tests. See [Work details](work.md).
