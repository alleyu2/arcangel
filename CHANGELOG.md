# Changelog

ArcAngel has two release channels:

- **Stable**: the `main` branch, tagged `vX.Y.Z` at each release. Tested on real cards before it is tagged. Docker:
  `ghcr.io/itstxl/arcangel:latest` (also `:stable` and `:vX.Y.Z`).
- **Nightly**: the `nightly` branch. Changes land there first, some of them marked experimental, and move to a
  stable release once they have been tested. Docker: `ghcr.io/itstxl/arcangel:nightly`. The rolling
  [nightly pre-release](https://github.com/itstxl/arcangel/releases/tag/nightly-build) lists what it has that the
  last stable release does not.

The server reports its version at start-up and in `GET /health` and `GET /stats`.

## v1.0.0

The first stable release: everything on `main` as of 2026-11-30.

**Engine.** A SYCL engine written for Inkling 2 Mini on Intel Xe2 (Arc B570, B580, Pro B50, Pro B60, Pro B70 and
Lunar Lake's Arc 140V), compiled ahead of time for each chip.
- Decode as one SYCL command graph per token, expert routing on the GPU, fused kernels for every weight format in
  Unsloth's UD quants (IQ1_S to Q8_0, NVFP4, MXFP4, BF16).
- Prompt reading on the XMX units (flash attention and expert GEMMs), up to 1,024-token chunks.
- 8-bit or 4-bit K/V cache; contexts up to 96k on a B580 and several hundred thousand tokens on the 24-32 GB cards.
- Expert offloading: the routed experts of chosen layers in pinned system RAM, computed by the CPU during decode,
  with a hot-expert cache in VRAM.
- Speculative decoding: copy drafting and the DFlash2 draft model (on by default in the full-VRAM setups), batched
  verification, GPU sampling; DSpark as an option.
- Checked against llama.cpp's CPU output layer by layer (`test-forward`).

**Server.** OpenAI-compatible API (`/v1/chat/completions` with streaming, reasoning as `reasoning_content`, tool
calls; `/v1/models`, `/health`, `/stats`, `/tokenize`), sandboxed and checksummed chat templates, the current
conversation kept on the GPU and two more stashed in system RAM.

**Install.** `install.sh` detects the card and offers two recipes per card (full VRAM, or offload), natively or in
Docker (`ghcr.io/itstxl/arcangel`, built by GitHub Actions with a build-provenance attestation), and can add the
model to opencode. An Omarchy bar widget lives in [omarchy-arcangel](https://github.com/itstxl/omarchy-arcangel).

**Speed on an Arc B580** (UD-Q2_K_XL, 96k context, default setup): 103 tok/s on short coding requests, 75 / 74 /
71 / 52 tok/s with 4k / 12k / 30k / 90k of context; prompt reading 984 tok/s at 4k, 705 tok/s at 90k. Other cards
and the measurements behind these numbers: README.md and PERF.md.

Thanks to [vvoland](https://github.com/vvoland) (Docker and Compose packaging, the template sandbox and checksums,
model info), [alpha2beta](https://github.com/alpha2beta) (Lunar Lake support, NVFP4 and Q5_K kernels, GPU argmax,
the incremental output parser, speculative decoding) and [marcellbaan](https://github.com/marcellbaan) (the first
Docker image, the Arc Pro B60 measurements).
