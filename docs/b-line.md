# B-Line

[B-Line](https://github.com/nxtlvlyt/b-line) is an engine for Intel Battlemage cards, made by nxtlvltech
(Apache-2.0) and built on Niluthon's Xenithium. Arc Llama can install it and run it beside llama.cpp, which
stays the engine for everything else.

## What you need

- Linux with [Docker](https://docs.docker.com/engine/install/) that your user can run without `sudo`
- A Battlemage card with 24 GB, like the Arc Pro B60
- Enough memory and free disk space for the model you pick. B-Line itself is a 1 GB download, once for both

| Model | Name for `add` | Memory | Free disk space |
|---|---|---|---|
| Qwen4 35B A3B | `qwen4-35b-a3b-24gb` | 32 GB. Below 56 GB, B-Line's settings for less memory are used | about 52 GB |
| Muse Glimmer 1.5 30B | `muse-glimmer-1.5-30b-24gb` | 16 GB | about 43 GB |

The page only offers B-Line on Linux with an Intel card. It isn't available on Windows.

## Install

On the Discover page, press **Install** under the model you want. It shows the size and your free space before anything is
downloaded. You can cancel, and installing again goes on from what's already there. Or in a terminal:

```bash
arc-llama add qwen4-35b-a3b-24gb --engine bline --dry-run   # only show what it would do
arc-llama add qwen4-35b-a3b-24gb --engine bline
```

If you have one of these models already, give their folder in place of the name, and `--drafter FOLDER` for the
helper model. They are checked, not copied.

After that it's a normal model: load, stop, chat and use it through the API like any other. Switching between it and a
llama.cpp model works as usual.

## The models

Both are the maker's own versions of open models, with a small helper model that guesses ahead. That is where most of
the speed comes from.

- **Qwen4 35B A3B** runs with B-Line's own preset.
- **Muse Glimmer 1.5 30B** is by Meta (Apache-2.0, with a
  [usage policy](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-30B-B-Line/blob/main/USAGE_POLICY.md)). B-Line has
  no preset for it, so Arc Llama brings the settings. On one Arc Pro B60 it wrote code at 109 tokens a second and an
  essay at 65. The same model in llama.cpp did 25.5 and 25.6 (one answer of 512 tokens each, temperature 0).
  It always thinks before it answers: with thinking switched off it thinks as little as it can. It answers one request
  at a time, and others wait.

## What it does on your PC

- It runs only B-Line versions that were tried with Arc Llama, by their exact contents, and only the model files on a
  list that comes with Arc Llama. Every file is checked after the download, and again before a start if it changed.
- The list of tried versions is signed. It is fetched when you install or update B-Line, and once a day if you turned
  on update checks. That way a version that turned out bad can be withdrawn: From its next start on,
  Arc Llama then refuses to run it.
- When a newer version was tried, the Discover page shows **Update B-Line**. Nothing updates by itself. An update that is
  cut off leaves the old version in place. `arc-llama install-runtime --engine bline` does the same from a terminal, and
  fetches damaged model files again.
- It runs in a Docker container as your own user, without extra rights. It sees the model (read only), its own cache
  folder and your graphics cards, but none of your other files. Like any container it can reach the network.
- It listens on this PC only, behind a key that Arc Llama makes for every start.

## Limits

- Two models for now, 128K context. The default 24 GB presets are text only; Qwen4 has an optional vision preset (`qwen4-35b-a3b-24gb-vision`, enabled in Chat settings with **Enable pictures**) that uses about 0.9 GB more GPU memory (about 550 fewer experts on the card). No embeddings or reranking.
- Tuning, recipes and `model-runtime` are for llama.cpp models. B-Line sets itself up.
- A tool or answer format that only refers back to itself is refused, and so is a parent and child that include each
  other without a property in between (`oneOf` one way, `allOf` back).
- With several cards, B-Line uses the one the model is assigned to. That hasn't been tried on a PC with two Intel cards.

## Remove

1. Delete the model on the Models page, with its files. Files outside your models folder are left alone.
2. Reload the Discover page and press **Remove B-Line**, or run `arc-llama runtime remove bline`. That takes its image,
   its cache and keys, and any of its model files that are still there, like after a cancelled download. Anything that stayed is named. Docker itself stays.

## Reporting problems

`arc-llama support-bundle` includes B-Line's version and image, the redacted tails of its model and home logs,
redacted `bline-ctl.sh doctor --json` output when a host B-Line home exists, and a list of anything that is missing.
`arc-llama report` (or `arc-llama report --model NAME`) includes B-Line's version and image, the doctor status
summary, missing items, and the redacted log tail (`--text` prints the environment and GPU summary without logs).
B-Line keys, home paths, prompt text, and private addresses are redacted first.

- Report B-Line engine crashes, model loading/inference/output bugs inside B-Line, or `bline-ctl.sh doctor` failures
  to [B-Line's issue tracker](https://github.com/nxtlvlyt/b-line/issues).
- Report Arc Llama install/update/remove, container launch/stop/watchdog/router, settings, API proxy, or chat UI
  problems to [Arc Llama's issue tracker](https://github.com/offbyonebit/arc-llama/issues).
