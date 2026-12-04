<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/arcangel-dark.svg">
    <img src="docs/brand/arcangel-light.svg" alt="ArcAngel" width="760">
  </picture>
</p>

<h3 align="center">Fast local AI for Intel Arc GPUs.</h3>
<p align="center">An inference engine built for Intel Xe2, running on your own machine.</p>

<p align="center">
  <a href="#install"><b>Install</b></a> ·
  <a href="#performance">Performance</a> ·
  <a href="#supported-gpus">GPUs</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#documentation">Docs</a>
</p>

<p align="center">
  <a href="https://github.com/itstxl/arcangel/releases/latest"><img alt="release" src="https://img.shields.io/github/v/release/itstxl/arcangel?label=release&labelColor=08080c&color=e2d9cb"></a>
  <a href="LICENSE"><img alt="license" src="https://img.shields.io/github/license/itstxl/arcangel?labelColor=08080c&color=e2d9cb"></a>
  <a href="docs/docker.md"><img alt="docker" src="https://img.shields.io/badge/docker-ghcr.io-e2d9cb?labelColor=08080c"></a>
  <a href="https://enpora.ai"><img alt="by Enpora" src="https://img.shields.io/badge/by-Enpora-e2d9cb?labelColor=08080c"></a>
</p>

**Free, open source, and fully local.** ArcAngel currently runs
[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), a strong coding model, on Intel Xe2
GPUs: the Arc B570 and B580, the Arc Pro B50, B60 and B70, and the Arc 130V and 140V in Lunar Lake laptops. It serves an
OpenAI-compatible API that [opencode](https://opencode.ai) and other coding agents use directly.

- **Fast.** ~140 tok/s writing new code on an Arc B580, ~250 when rewriting files, ~90 tok/s with 90k tokens of
  context. About four times llama.cpp's generation speed on the same card, and eight times its prompt speed.
- **Long context.** 96k tokens on a 12 GB card; up to 1M on the Pro cards.
- **Two setups per card.** Everything in VRAM for speed, or part of the model in system RAM for a better
  quantization or more context.
- **One command.** The installer detects the card, picks the model and sets up the server and opencode,
  natively or in Docker.

## Install

```sh
git clone https://github.com/itstxl/arcangel && cd arcangel
./install.sh
```

It detects your card, asks which setup you want, shows a plan, and after one confirmation installs the GPU
runtime if needed, downloads the right model, builds the engine for your card and starts the `arcangel`
service. Then pick **Inkling 2 Mini (ArcAngel)** in opencode.

Options, Omarchy bar widget and requirements: [docs/install.md](docs/install.md). Containers:
[docs/docker.md](docs/docker.md) (`ghcr.io/itstxl/arcangel`).

## Performance

Arc B580 (12 GB), full VRAM, 96k context, the default setup, through the server. llama.cpp (Vulkan, with its
DSpark draft model) on the same card and model.

| | ArcAngel | llama.cpp |
|---|---|---|
| New code, short context / rewriting a file | **141 / 251 tok/s** | 33-38 tok/s |
| New code at 30k / 90k of context | **96 / 93 tok/s** | ~18 / does not fit |
| Prompt reading at 4k / 90k | **1,843 / 1,356 tok/s** | ~225 / does not fit |

Speculative decoding (copy drafting and the [DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) draft
model) is on by default and leaves the output unchanged: HumanEval / HumanEval+ score 94.5% / 90.2% with it.
Offload setup, other cards and the accuracy checks: [docs/benchmarks.md](docs/benchmarks.md).

## Supported GPUs

| GPU | Memory | Full VRAM | Offload | Tested |
|---|---|---|---|---|
| Arc B570 | 10 GB | UD-IQ1_S, 32k | UD-Q4_K_XL, 32k | not yet |
| **Arc B580** | 12 GB | UD-Q2_K_XL, 96k | UD-Q4_K_XL, 96k | both |
| Arc Pro B50 | 16 GB | UD-Q2_K_XL, 256k | UD-Q4_K_XL, 256k | not yet |
| **Arc Pro B60** | 24 GB | UD-Q4_K_XL, 256k | UD-Q4_K_XL, 1M | both |
| **Arc Pro B70** | 32 GB | UD-Q4_K_XL, 512k | UD-Q4_K_XL, 1M | full VRAM |
| **Arc 140V** (Lunar Lake) | 32 GB shared | UD-Q4_K_M, 32k | UD-Q2_K_XL, 96k | full VRAM |
| Arc 130V (Lunar Lake) | 32 GB shared | UD-Q4_K_M, 32k | UD-Q2_K_XL, 96k | not yet |
| Arc 130V / 140V (Lunar Lake) | 16 GB shared | UD-Q2_K_XL, 32k | UD-IQ1_S, 64k | not yet |

**Offload** keeps the experts of the 12 layers that run once per token in system RAM and computes them on the
CPU alongside the GPU (needs ~32 GB of RAM); on Lunar Lake, whose GPU shares the system's memory, it is a smaller
quant with more context instead. Two of the same card can split the model between them
(experimental). Recipes: [cards.tsv](cards.tsv).

## Usage

```sh
systemctl --user start arcangel     # or in the foreground: server/run.sh
journalctl --user -u arcangel -f    # logs
```

The API is at `http://127.0.0.1:8082/v1` (model `inkling-2-mini`, localhost only). Settings, conversation
caching and two cards: [docs/usage.md](docs/usage.md).

## How it works

The current model, Inkling 2 Mini, is a mixture of experts (128 experts, 8 per token) whose 24 layers run as
48 visits. ArcAngel is SYCL C++ on Level Zero, with kernels tuned to each model it runs:

- **Per-format kernels** for every weight format in the model's quantizations, bit-exact with ggml, repacked
  at load into GPU-friendly layouts.
- **Prompt reading** on the XMX matrix units; **generation** as a recorded SYCL graph with int8 experts and
  attention; an 8- or 4-bit K/V cache.
- **Expert offloading** with AVX2 CPU kernels beside the GPU and a VRAM cache of the most-used experts.
- **Speculative decoding** with batched verification, copy drafting and the DFlash2 draft model, sampling on
  the GPU.

## Documentation

- [Install](docs/install.md), [Docker](docs/docker.md) and [Usage](docs/usage.md): setting up and running it
- [Benchmarks](docs/benchmarks.md) and [PERF.md](PERF.md): results per card, and how the speed was reached
- [SPEC.md](SPEC.md) and [Development](docs/development.md): the forward pass, building and testing
- [CHANGELOG.md](CHANGELOG.md): releases, stable (`main`, tagged `vX.Y.Z`) and nightly (`nightly`)

## Contributors

[@itstxl](https://github.com/itstxl) (engine, installer, recipes) ·
[@vvoland](https://github.com/vvoland) (Docker and Compose, template sandbox) ·
[@alpha2beta](https://github.com/alpha2beta) (Lunar Lake, kernels, speculative decoding) ·
[@marcellbaan](https://github.com/marcellbaan) (first Docker image, Arc Pro B60) ·
[@prg3](https://github.com/prg3) (multi-GPU device selection)

<br>

<p align="center">
  <a href="https://enpora.ai"><img src="docs/brand/enpora.png" alt="Enpora" width="44"></a>
</p>
<p align="center">
  <sub>ArcAngel is an open-source project by <a href="https://enpora.ai">Enpora</a>.</sub><br>
  <sub><a href="LICENSE">MIT license</a> · the model and tokenizer are Apache-2.0, downloaded, not included (<a href="NOTICE">NOTICE</a>)</sub>
</p>
