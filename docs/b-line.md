# B-Line

[B-Line](https://github.com/nxtlvlyt/b-line) is an engine for Intel Battlemage cards, made by nxtlvltech
(Apache-2.0) and built on Niluthon's Xenithium. Arc Llama can install it and run it beside llama.cpp, which
stays the engine for everything else.

## What you need

- Linux with [Docker](https://docs.docker.com/engine/install/) that your user can run without `sudo`
- A Battlemage card with 24 GB, like the Arc Pro B60
- 32 GB of memory. Below 56 GB, B-Line's settings for less memory are used
- About 52 GB of free disk space: the model is about 45 GB, B-Line itself 1 GB to download and more once unpacked

The page only offers B-Line on Linux with an Intel card. It isn't available on Windows.

## Install

On the Discover page, press **Install** under **Qwen4 35B A3B (B-Line)**. It shows the size and your free space before anything is
downloaded. You can cancel, and installing again goes on from what's already there. Or in a terminal:

```bash
arc-llama add qwen4-35b-a3b-24gb --engine bline --dry-run   # only show what it would do
arc-llama add qwen4-35b-a3b-24gb --engine bline
```

If you have the same model files already, give their folder in place of the name, and `--drafter FOLDER` for the
helper model. They are checked, not copied.

After that it's a normal model: load, stop, chat and use it through the API like any other. Switching between it and a
llama.cpp model works as usual.

## What it does on your PC

- It runs one B-Line version, the one this Arc Llama was made for, and only the model files on a list that comes with
  Arc Llama. Every file is checked after the download. A newer B-Line comes with a newer Arc Llama.
- It runs in a Docker container as your own user, without extra rights. It sees the model (read only), its own cache
  folder and the graphics card.
- It listens on this PC only, behind a key that Arc Llama makes for every start.

## Limits

- One model for now: Qwen4 35B A3B, text only, 128K context. No pictures, embeddings or reranking.
- Tuning, recipes and `model-runtime` are for llama.cpp models. B-Line sets itself up.
- A tool or answer format that only refers back to itself is refused.
- With several cards, B-Line uses the one the model is assigned to. That hasn't been tried on a PC with two Intel cards.

## Remove

1. Delete the model on the Models page, with its files. Files outside your models folder are left alone.
2. Remove B-Line itself: `docker image ls --digests ghcr.io/nxtlvlyt/b-line`, then `docker image rm` with the image ID.
3. Its cache is in `~/.local/state/arc-llama/bline-cache`.
