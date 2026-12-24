# RDNA3 INT4 speed path for Qwen3.8-27B, ported to current llama.cpp

This branch, `qwen38-port`, brings **Sachin Mahesh's rotated GPTQ INT4 inference path for the AMD Radeon RX 7900 XT** onto a recent llama.cpp (commit [`557d166`](https://github.com/ggml-org/llama.cpp/commit/557d16642f31c0de2a1781b6b5a2d9ab403e83c3), Dec 15, 2026). It is ready to build, and it comes with a step-by-step setup guide for making the model file and running it. The same change is also included as a single patch, [`docs/rdna3-int4/rdna3-int4-qwen27b.patch`](docs/rdna3-int4/rdna3-int4-qwen27b.patch), for applying to official llama.cpp. This is the **December 15, 2026 revision**; see [what changed](#revision-of-december-15-2026).

> **Status: experimental and not yet run on a GPU.** The port compiles for gfx1100, passes its tests in a software simulation of the card, and its Python tools pass theirs, but nobody has measured its speed or output on real hardware yet. Treat every number below as the original author's measurement on his own build, not a result of this port. [What was and was not tested](#what-was-tested).

## Why I explored this

Watching the development of powerful LLMs, from things that could only run on a server to the point where they can run locally, has been very interesting. I sought out a way to maximize what I had on hand. I run a single RX 7900 XT, and I wanted Qwen3.8-27B to be fast enough for everyday use on my own hardware.

On top of the original work, this port adds:

- Q8 cache support, which roughly doubles the context that fits on the card
- optional calibration on other languages, not only English
- settings that favor accuracy over raw speed

I've only been working with local AI models for a few months. Hopefully someone can benefit from this specific speed increase, the long context and the reinforced language variety.

## Credit: the original work

All of the core ideas, kernels and measurements come from **Sachin Mahesh** ([SILVERTHRONE32](https://github.com/SILVERTHRONE32)):

- Fork: [SILVERTHRONE32/llama.cpp-rdna3-int4](https://github.com/SILVERTHRONE32/llama.cpp-rdna3-int4), branch `rdna3-int4` (this port starts from its commit `5e851d6`, Nov 4, 2026). This repository is a GitHub fork of his, and his `rdna3-int4` branch is kept here unchanged.
- Report: Sachin Mahesh, *Rotated GPTQ-INT4 WMMA Inference on the Radeon RX 7900 XT in Llama.cpp*, November 3, 2026, published in the fork under [`docs/rdna3`](https://github.com/SILVERTHRONE32/llama.cpp-rdna3-int4/blob/rdna3-int4/docs/rdna3/README.md)

His approach stores the weights Hadamard-rotated and GPTQ-quantized to 4 bits, and multiplies them with RDNA3's native INT4 matrix instructions (`v_wmma_i32_16x16x16_iu4`). Many small decode steps are fused into single kernel launches, and dedicated RDNA3 kernels handle the attention and gated-delta-net layers. On his build he reports about 2,000 tokens/s prompt processing and 48-50 tokens/s generation for Qwen3.8-27B on one RX 7900 XT.

The `qwen38-port` branch is an independent port. It is **not affiliated with or endorsed by Sachin Mahesh or the llama.cpp project**. Please report problems with this port in this repository's [issues](https://github.com/22Caught/llama.cpp-rdna3-int4/issues), not to them.

## Timeline

| Date | What happened |
|---|---|
| Aug 3, 2026 | The llama.cpp version that the original fork is built on |
| **Nov 1, 2026** | **Original repository created**: [SILVERTHRONE32/llama.cpp-rdna3-int4](https://github.com/SILVERTHRONE32/llama.cpp-rdna3-int4), by Sachin Mahesh |
| Nov 4, 2026 | The last commit of his that this port uses (`5e851d6`) |
| **Dec 3, 2026** | **This fork created**, with the first version of the forward port, on llama.cpp of Nov 19 (`f8caa5e`) |
| Dec 15, 2026 | Second version, on llama.cpp of Dec 15 (`557d166`) |
| Dec 16, 2026 | Fixes and optional speculative decoding. The Qwen4 version starts in its own repository, [llama.cpp-rdna3-qwen4](https://github.com/22Caught/llama.cpp-rdna3-qwen4) |
| Dec 23, 2026 | Fixes found in a software simulation of the card (the RDNA3 attention kernel now runs on the 27B), unused code removed, and an optional disk cache for documents |

## Revision of December 15, 2026

This is a new revision of the port, dated December 15, 2026. The first revision, published December 3, 2026, was built on llama.cpp `f8caa5e` (Nov 19, 2026). This one moves to llama.cpp `557d166` (Dec 15, 2026), takes out the parts that llama.cpp now does itself, and keeps only what it still lacks. The patch went from 37 files and about 5,400 added lines to 29 files and about 3,900; the disk cache added on December 23 is llama.cpp's own code and adds 16 files and about 1,050 lines. The first revision is kept in this branch's history.

**Taken out, because llama.cpp now does these itself.** The right column says when each change was merged into llama.cpp:

| Taken out | In the original fork since | What llama.cpp has |
|---|---|---|
| The one-launch attention q/k norm, RoPE and KV-cache write | Nov 2 | The same, since Aug 9 ([#26767](https://github.com/ggml-org/llama.cpp/pull/26767)), and for Qwen's interleaved RoPE since Nov 24 ([#32500](https://github.com/ggml-org/llama.cpp/pull/32500)) |
| The gated-delta-net convolution fusion | Nov 2 | The same, since Dec 8 ([#33868](https://github.com/ggml-org/llama.cpp/pull/33868)) |
| The gated-delta-net decode kernel, with its q/k norm, gate and state-row folds | Nov 2 | The same, since Dec 8 ([#33868](https://github.com/ggml-org/llama.cpp/pull/33868)) |
| The matvec + residual-add fusion in decode | Nov 2 | Already in the version the original fork is built on (Aug 3) |
| Batched input uploads (`GGML_CUDA_BATCH_INPUTS`) | Nov 4 | Its own version, since Nov 25 ([#30685](https://github.com/ggml-org/llama.cpp/pull/30685)) |
| The fork's extra gated-delta-net tests | Nov 2 | Tests of the same kind, since Oct 14 ([#29353](https://github.com/ggml-org/llama.cpp/pull/29353)) |

Aug 9 and Oct 14 come before the original fork's own dates because it is built on llama.cpp of Aug 3, which did not have those two changes yet.

**Left out for now:** five smaller decode fusions that were built on fork fusions llama.cpp has since replaced (the convolution inside the qkv matvec, the z projection sharing the qkv launch, the alpha/beta projections inside the gated-delta-net kernel, the q/k/v projections in one launch, and the decode attention combine). Bringing them back needs new kernel work. Estimated cost: 3-4% of decode speed.

**Added or changed:**

- The chunked gated-delta-net prefill kernel now works with llama.cpp's new speculative-decoding replay (used with a draft model or MTP, not with n-gram drafting), steps aside where llama.cpp's own chunked kernel runs, and writes the right place when one batch holds several sequences longer than 1,024 tokens.
- Safeguards for llama.cpp's new features: rotated INT4 weights never receive its new pre-converted activations (they are not rotated, so they would give wrong output), and the INT4 fusions keep their inputs from being overwritten while they still read them.
- The INT4 matvec stops with an error on fusions it cannot do, instead of computing wrong results, and the RDNA3 attention kernel steps aside for llama.cpp's sparse-attention input.
- Fixes from a review of this revision: the launch scripts no longer force the INT4 path on (the model loader turns it on only for rotated INT4 files, so ordinary models run normally through the scripts), no double rotation when `GGML_INT4_INPLACE=0`, a per-thread fusion cache, and the server launcher no longer asks for llama.cpp's automatic fitting (with every layer kept on the GPU it could not act, and only logged a warning).
- Multilingual calibration is now optional. English WikiText is the default calibration text, as in the original fork, so the setup suits English and general use as it stands; the multilingual mix and translation pairs are an extra step for anyone working in other languages.
- `verify.sh --switches` times only the speedups that remain.
- Dec 16 fix: rotated weights are marked per file. Before, an ordinary Q4_0 model loaded beside the INT4 file, such as a draft model, was mistaken for a rotated one.
- Dec 16: optional speculative decoding with a separate MTP file (`INT4_MTP`, off by default), and build steps that leave out llama.cpp's web chat page, which contains non-commercial logo material.

**Changes of December 23, 2026.** The fixes were found by running the kernels in a software simulation of the card:

- **The RDNA3 prefill attention kernel now runs on the 27B.** It required the number of heads per K/V head to divide 64. The 4B and 9B have 4, but the 27B has 6, so on the 27B it never ran, and neither did the Q8 cache support added to it. This was already so in the original fork. Its speed on the 27B is unmeasured; `GGML_FA_RDNA3=0` turns it off.
- `GGML_MV_ROT=0`, which `verify.sh --switches` uses, no longer stops the program with an error.
- The kernel self-tests cover 6 heads per K/V head, and use a fair rounding limit for the chunked gated-delta-net kernel, which would otherwise have printed FAIL over differences of 0.03-0.05%.
- The guide no longer says a Q8 cache speeds up writing on the 27B, and quotes the right MTP figures.
- **New, off by default: documents can be kept between sessions.** `INT4_DISK=<folder>` saves what the server has read and picks it up again after a restart. This is llama.cpp's own disk prompt cache ([#32303](https://github.com/ggml-org/llama.cpp/pull/32303), Dec 16), brought forward from a newer version; llama.cpp calls it experimental. See [the guide](docs/rdna3-int4/SETUP.md#keep-documents-between-sessions-optional).
- **`preflight.sh` and `verify.sh` follow the card you choose.** With an RX 7900 and a second RDNA3 card in one PC, preflight ignored `HIP_VISIBLE_DEVICES` and rejected a correct build for the second card. Cards other than the RX 7900 now get estimated speed targets that only warn.
- **About 470 lines of unused code are gone:** the fork's development modes (`GGML_INT4=1` and `2`, `GGML_INT4_INPLACE=0`), the kernels for weight groups of 64 and 128 (the recipe uses 32), and leftover experiments in the output-head and gated-delta-net code. Every kernel that stays compiles to the same RX 7900 XT machine code as before. A rotated model on an AMD card outside the RX 7000 family used to run slowly; now it stops with a clear message.

**Change of December 24, 2026.** `mix_calib.py --tokenizer` balances a multilingual calibration mix by the model's tokens. Counted in characters, as before, a language that needs many tokens per character took far more than its share. The default English calibration is unaffected.

**Kept from the first revision:** the INT4 WMMA kernels, the RDNA3 prefill attention kernel with Q8 cache support, the small prefill matmul (now for prefill only), the IQ4_XS head cache, the calibration and GPTQ options, the check scripts, and Qwen3.5-4B and 9B support.

**Gained from the newer llama.cpp:** a Q8 attention kernel tuned for RDNA (faster writing with a Q8 cache on the 4B and 9B; it does not cover the 27B's 6 heads per K/V head), faster model loading on ROCm, leaner checkpoints for long conversations, and the fix for a compiler crash with LLVM 21.

## What this branch contains

| Commit | What it is |
|---|---|
| `5e851d6` and earlier | Sachin Mahesh's fork, unchanged |
| Dec 3-4 commits | The first port, onto llama.cpp `f8caa5e` (Nov 19), kept in the history |
| Move to upstream llama.cpp 557d166 | The source of official llama.cpp at `557d166`, as a snapshot (upstream's own history lives in [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)) |
| Port the RDNA3 INT4 speed path onto 557d166 | The port: 25 files, about 4,300 added lines |
| ci: adapt upstream workflows to this fork | Removes three workflows that cannot run here and moves the Python type check to a GitHub-hosted runner. A later commit (Dec 24) also removes llama.cpp's scheduled, publishing and issue-handling workflows, which build and publish for its own project |
| Add port README and setup guide | This section, [`docs/rdna3-int4/SETUP.md`](docs/rdna3-int4/SETUP.md) and the patch file |
| Later Dec 15-23 commits | Fixes from three reviews, optional multilingual calibration, and README and guide updates; see [the revision notes](#revision-of-december-15-2026) |

Outside this README, `docs/rdna3-int4/` and `.github/`, the branch is exactly llama.cpp `557d166` with the standalone patch applied.

The port contains:

- **From the fork, carried forward:** the INT4 WMMA kernels, the RDNA3 prefill flash-attention kernel, the chunked gated-delta-net prefill kernel (upstream still doesn't use its own on the RX 7900 XT), the small bf16 matmul for prompt processing, the decode fusions upstream lacks, the optional IQ4_XS output-head cache, the launch scripts (`examples/rdna3-int4/`) and the quantization tools (`tools/rdna3-int4-quant/`). The fork's unrelated Ossicle audio work is left out.
- **Left to upstream llama.cpp,** which now does these itself: the fused attention norm, RoPE and cache write; the gated-delta-net convolution and decode kernel with their folded steps; the residual add in decode; and batched input uploads.
- **Left out for now:** five smaller decode fusions that were built on fork fusions upstream replaced. By estimate they cost 3-4% of decode speed.
- **Added in this port:**
  - Q8_0 KV-cache support in the RDNA3 prefill attention kernel, so long contexts keep the speedups
  - optional multilingual GPTQ calibration (`mix_calib.py`), with translation pairs (`make_pairs.py`) and a bigger English share for translation work; English WikiText stays the default
  - optional `--act-order` and `--sequential` GPTQ, and long calibration samples kept in system RAM
  - an 8-bit output-layer option (`--embd q8_0`)
  - removal of hard-coded paths
  - launcher settings for cache type, context size, checkpoints and model name
  - llama.cpp's newer disk prompt cache (`INT4_DISK`), to keep long documents between sessions; off by default
  - preflight and verification scripts, for Qwen3.8-27B and the fork's original Qwen3.5-4B and 9B

Every change from the fork is listed in the guide's [change table](docs/rdna3-int4/SETUP.md#what-changed-versus-the-original-fork).

## Quick start

You need Linux, a recent ROCm (clang from LLVM 19 or newer), an RX 7900 XT, about 140 GB of disk and 32 GB of RAM. The full procedure is in [`docs/rdna3-int4/SETUP.md`](docs/rdna3-int4/SETUP.md). In outline:

```bash
git clone -b qwen38-port https://github.com/22Caught/llama.cpp-rdna3-int4 llama.cpp-int4 && cd llama.cpp-int4
examples/rdna3-int4/preflight.sh   # checks your machine and files; run it again any time to see your progress
# then: build for gfx1100 and make the rotated INT4 GGUF (SETUP.md steps 2-4)
examples/rdna3-int4/verify.sh      # when it's done: kernels, speed, quality, Q8 cache and a live server test
```

Qwen3.5-4B and Qwen3.5-9B, the fork's original models, work the same way and are much faster; see [Using the 4B or 9B](docs/rdna3-int4/SETUP.md#using-the-4b-or-9b).

The speedup only works with a specially prepared model file (Hadamard-rotated, GPTQ INT4). The guide's Step 3 makes it from the official Qwen3.8-27B weights. Expect an overnight run with the accuracy settings.

This branch is llama.cpp `557d166`. A newer llama.cpp needs the port redone, and a new model generation needs the quantization redone.

## What was tested

The port was prepared without access to an AMD GPU:

- **Done:**
  - Every changed GPU source file type-checks for gfx1100 (host and device side) against stand-in ROCm headers. A deliberate mistake planted in each new piece of code was caught, so the check really compiles it.
  - The whole tree builds and links on the CPU, including the server, benchmark, perplexity tool and backend tests, and the model loader recognises a rotated INT4 file.
  - The head-cache tool builds, and the quantization tools work with the newer GGUF Python library.
  - The GPTQ maths tests pass, and with default options the GPTQ script reproduces the original script's output bit for bit.
  - The preflight and verification scripts pass their tests against stand-in tools.
  - The patch applies cleanly to a fresh `557d166` checkout, and this branch's code is the result.
  - On Dec 23 the kernels ran in a software simulation of the card on a CPU: llama.cpp's own tests for them passed, and a miniature model with the 27B's head counts gave the same results as a CPU reference to within the 4-bit math's rounding. That checks the arithmetic and which kernels switch on, not speed or real hardware. A Qwen3.5-9B-shaped model on a simulated 12 GB RX 7700 XT (`gfx1101`) did the same; the full-size 9B needs about 6 GB there with 32k tokens of Q8 cache and 10.3 GB with 262k.
- **Not done:** any run on a real GPU, so speed and output are unconfirmed. `test-backend-ops` (SETUP.md step 2) and `verify.sh` (step 5) are how to check them; `verify.sh --switches` times each remaining speedup on its own. If you run them, results are welcome as an [issue](https://github.com/22Caught/llama.cpp-rdna3-int4/issues).

## How this was made

This port was produced with **AI assistance**. Claude (Anthropic's AI model) merged the fork's changes onto current llama.cpp, resolved the conflicts, wrote the additions and the guide, and reviewed the result. The repository owner ([22Caught](https://github.com/22Caught)) directed the work. The code has not been reviewed line by line by an experienced human GPU developer. Read it with that in mind.

llama.cpp's contribution rules allow AI-generated code, but the person submitting it must answer for every line and report measured results. This port has not run on a GPU or had a line-by-line human review, so it will not be submitted upstream. Please don't submit it there on this project's behalf.

## License

MIT, see [`LICENSE`](LICENSE). The port modifies llama.cpp (Copyright (c) 2023-2026 The ggml authors) and includes code from Sachin Mahesh's fork, which is distributed under the same MIT license. Qwen3.8-27B is released by the Qwen team under Apache 2.0, and no model weights are included here.

---

*Everything below this line is llama.cpp's own README, unchanged from upstream commit `557d166`.*

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT license
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
