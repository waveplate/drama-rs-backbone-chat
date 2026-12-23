# Chat and speech from the same Drama 3 backbone

This drama-rs fork uses the existing Fish Audio Drama 3 text-to-speech backbone to generate conversational
replies. The same loaded model can read them aloud, so you can chat without running a separate LLM.

The fork builds on drama-rs v0.3.1. Speech runs without PyTorch on a single CUDA GPU or on Apple Silicon via MLX.
[Upstream v0.3.1](https://github.com/apiplant/drama-rs/tree/v0.3.1), [Drama 3 model](https://huggingface.co/fishaudio/drama-3)

## About this fork

- **Chat in the terminal, studio, and API.** `drama chat` runs in the terminal. `drama serve --chat` adds a
  **Chat** tab to the script studio and enables `POST /v1/chat/completions`.
  [Chat commands and API examples](#conversations-and-spoken-replies-cuda)
- **Voice and playback controls.** The terminal and studio share character presets and can reuse the same
  default voice across replies. In the studio, you can edit and retry messages, choose what gets read aloud,
  and save voice clips and transcripts in the browser so you can restore them after restarting the server.
- **Int4 offload for smaller CUDA GPUs.** `--experts q4-ram` stores the routed experts in system RAM and
  caches the ones in use in VRAM. Use `--vram-gb` to set the Q4 VRAM budget and `--vram-layers N` to keep the
  first N layers' experts on the GPU. With 32 GB of system RAM, speech can run on a 6 GB card with about
  5 GiB of free VRAM. [Memory requirements and speech benchmarks](#smaller-gpus-int4-experts-in-ram-q4-ram)

### Try chat

Chat requires the CUDA build and the original Drama 3 checkpoint, even when using 4-bit experts. The full
text output head from that checkpoint adds about 1 GiB of VRAM. Download the weights under [Setup](#setup),
then build the studio and binary from this checkout.

```sh
(cd ui && pnpm install && pnpm build)
cargo build --release
./target/release/drama serve --chat
```

Open [the web studio](http://127.0.0.1:8080/) and select **Chat**. For terminal chat, build with
`cargo build --release` and run `./target/release/drama chat`. Add `--play` to hear replies.

## Model architecture

- **Backbone.** Qwen3.5-MoE (35B total / 3B active, 40 layers, gated-DeltaNet linear attention
  and full attention every 4th layer). The converted checkpoint uses 4-bit routed experts and 8-bit dense projections.
- **Codebook tower.** 13 transformer layers that predict codebooks 1–9 of every frame.
- **Codec.** The Fish modded-DAC encoder for voice cloning and the streaming decoder.

## Apple Silicon (MLX)

On an M-series Mac with macOS 15+, Rust 1.97+, CMake, Xcode command-line tools and the Metal toolchain:

```sh
(cd ui && pnpm install && pnpm build) # embed the web studio
cargo build --release --no-default-features --features mlx,cli
# Uses the existing drama-rs-v1 converted checkpoint; the usual model download/cache also works.
target/release/drama speak --model /path/to/drama-3-q4 --experts q4 --text "Hello from my Mac." --out hello.wav
```

The MLX backend runs the backbone, gated DeltaNet, routed int4 experts, audio tower and streaming codec on the
GPU. Voice-reference encoding uses the same converted codec. Q4/Q8 values are mapped losslessly to MLX's packed
affine format; weights remain quantized rather than expanding the 35B model to floating point. CPU and GPU use
the same memory pool, without pinned PCIe staging. Prefill groups rows by routed expert and bounds recurrent
computation graphs; decoding retains KV and convolution histories across calls.

Use `--no-default-features --features mlx,cli` for the CLI, or `mlx` alone for the library. CUDA remains the
default. Select exactly one backend. On MLX, `--experts auto` selects `q4`; original FP8 experts and their
RAM/VRAM placement controls remain CUDA-only. A Mac with at least 32 GB unified memory is the practical starting
point for the roughly 21 GiB checkpoint plus caches, codec and macOS. Larger contexts need more headroom.
`DRAMA_UNIFIED_MEMORY_GB` optionally sets MLX's allocator budget in GiB (default 80% of physical memory), without
changing system GPU limits. Release archives bundle `mlx.metallib` beside `drama`; Homebrew places it in
`share/drama-rs`. Keep that library when copying an installed binary. `--play` uses `ffplay` from FFmpeg on macOS.

The RTX 4090 numbers below are CUDA measurements. Mac performance and full checkpoint output parity have not
been measured; `cargo test --no-default-features --features mlx,cli --lib` checks packed quantization and
streaming state on Apple Silicon without downloading model weights.

## Footprint and speed (RTX 4090, int4 experts)

The default `--experts auto` uses the original FP8 experts when the checkpoint is present (higher quality, 1-2x
real time on a 24 GB card instead of 8.9x). These numbers are for `--experts q4`; both modes are compared
[below](#experts-where-they-run).

| | |
|---|---|
| weights on GPU (LM + codec) | ~21.4 GiB of 24 |
| decode | ~5.2 ms / frame ≈ 190 frames/s ≈ **8.9× real time** (21.5 frames = 1 s of audio) |
| prefill | ~140 ms for a 300-row prompt (text + 10 s reference voice) |
| time to first audio (streaming) | ~50–120 ms after the prompt is ready |
| codec decode | ~200× real time |

Each decode step is one CUDA-graph replay: lm_head → sampling (with RAS) → 13 tower layers
with 9 codebook samplers → backbone step for the new frame. Weight-streaming GEMVs prefetch
the next kernel's weights into L2 to hide launch gaps.

## Experts: where they run

The routed experts are 32 of the 35 B parameters, so they decide both quality and speed. Where they run:

| `--experts` | what | GPU memory | host RAM |
|---|---|---|---|
| `q4` | converted int4 experts on the GPU | ~21 GiB | small |
| `fp8-ram` | original FP8 in pinned host RAM, read over PCIe | ~4.5 GiB | ~32 GB |
| `fp8-vram` | original FP8 on the GPU | ~36 GiB | small |
| `fp8` | original FP8, **split by hardware**: as many layers in VRAM as fit, the rest in RAM | up to what's free | the remainder |
| `q4-ram` | converted int4 in pinned host RAM, a VRAM cache of the experts in use | 5 GiB and up (`--vram-gb`) | ~18 GB pinned |
| `auto` (default) | `fp8` if the original checkpoint is found and fits, else `q4`, or `q4-ram` when int4 does not fit | | |

`fp8` and `auto` look at the free VRAM and RAM at startup and print what they chose, for example
`original FP8 experts: 23/40 layers in VRAM (18.5 GB), 17 in host RAM (13.7 GB)`. A bigger GPU puts more layers
in VRAM, and with all 40 there the host RAM is not needed at all. `auto` falls back to `q4` if the original is
missing or the RAM left for the offloaded layers is short. `fp8-vram` fails with the number of layers that would fit
when the card is too small.

Advanced controls:

- `--vram-layers N`: keep the first N layers' routed experts resident in VRAM, for Q4 or FP8. The rest stay
  in RAM. Q4 uses its shared expert cache for the offloaded layers; FP8 reads the RAM weights over PCIe.
  Dense attention/shared-expert weights, the codec and the optional text head still use VRAM.
  `--fp8-vram-layers` and `--q4-vram-layers` remain aliases of this generic option.
- `--vram-reserve-gb G` (default 3): VRAM kept free for the CUDA context, KV caches, scratch buffers and codec when
  placing experts. Raise it for a larger `--max-len` or `--chunk`, or if another process uses the GPU.

Measured on an RTX 4090 (24 GB, PCIe 4.0 x16), decoding one sentence:

| | `q4` | `fp8` (auto: 23/40 layers in VRAM) | `--fp8-vram-layers 10` | `fp8-ram` |
|---|---|---|---|---|
| decode speed | 8.9x real time | 2.2x | 1.4x | 1.1x |
| time to first audio | ~150 ms | ~490 ms | ~690 ms | ~1 s |
| GPU memory | ~21 GiB | ~21 GiB | ~11 GiB | ~4 GiB |
| host RAM | small | ~14 GB pinned | ~24 GB | ~32 GB |
| KL vs original FP8 (main / heads) | 0.015 / 0.007-0.0085 | 0.010 / ~0.006 | same as `fp8` | same as `fp8` |

Every FP8 placement computes the same numbers: the audio is byte-identical across them, only the memory the experts
sit in changes. `fp8-vram` itself is not benchmarked: it needs a card with about 36 GB free, and the speed of the
split placements is the reason to expect it to approach `q4`'s (decode is memory-bandwidth-bound, and FP8 reads twice
the bytes of int4).

Tradeoffs:

- **FP8 is the higher-quality choice.** `q4` is for low latency, streaming into a conversation, or machines without
  the RAM or the original checkpoint. Parakeet ASR transcribed both identically on the test sentence; the quality
  gap is in the logit distributions (KL above), not a visible regression.
- **Speed scales with how many layers sit in VRAM** and with PCIe bandwidth for the rest: decode reads ~1 GB of
  experts per frame from RAM, so a PCIe 3.0 or x8 slot slows the RAM share (inferred, not measured).
- **Startup is longer** with FP8: the experts are copied into pinned RAM and VRAM (13-30 s versus ~10 s).
- **Disk:** FP8 needs both directories (60 GB); `q4` only `drama-3-q4` (21 GB).
- Dense linears are int8 in every mode, so FP8 is closer to the original but not bit-exact. KL is teacher-forced on each
  engine's own sampled frames over one utterance (`tools/check_engine.py --experts fp8|q4 --original models/drama-3`).

### Smaller GPUs: int4 experts in RAM (`q4-ram`)

`--experts q4-ram`, or `auto` when int4 does not fit, with `--vram-gb N` capping the VRAM the
engine takes, codec included (0, the default: what is free). When the whole model does not fit, the 18 GB of routed experts stay in page-locked RAM
and the rest of the limit becomes a VRAM cache of experts shared by all layers. A decode step uses 8 of a layer's
256 experts: a kernel inside the CUDA graph looks them up and copies the missing ones from RAM over PCIe, so the
step stays one graph replay. Eviction is GCLOCK (a hit raises a slot's count up to 3, the hand lowers it), all state
on the GPU. The prefill reads cached experts from their slots and streams the others, 64 at a time. A prompt whose
voice part (the reference) is the same as the last one starts from the saved state after it, so only the text is
prefilled. The codec's encoder (it runs once per reference voice) reads its weights from page-locked RAM too, which
leaves 0.4 GiB more to the cache. The output is bit-identical to the experts-in-VRAM run; a smaller cache only means
more copies.

Q4 supports fixed layer placement as well as its dynamic expert cache. For example, `--experts q4
--vram-layers 10 --vram-gb 12` keeps the first ten layers' experts fully resident, places the remaining
layers' experts in RAM, and uses the rest of the 12 GiB budget for their shared cache. The layer count
does not replace the memory budget: cached experts can come from any offloaded layer. Zero resident layers
selects the original Q4-RAM behavior; all layers selects full Q4 in VRAM, provided the budget fits.
Omitting the layer count preserves the existing placement defaults. `--no-voice-reuse` controls the
independent speech-prefix cache.

Measured on an RTX 4090 (PCIe 4.0 x16) with a cloned voice, the second and third of three sentences (the cache is
warm, the voice part is reused), `--vram-gb` limiting the engine as a smaller card would:

| `--vram-gb` | expert cache | cache hits | speed | first audio |
|---|---|---|---|---|
| 0 (whole model) | – | – | 7.9× real time | 60 ms |
| 12 | 7.4 GiB | 85% | 4.7× | 220 ms |
| 8 | 3.4 GiB | 61% | 2.95× | 290 ms |
| 6 | 1.4 GiB | 39% | 2.25× | 325 ms |
| 5 | 0.4 GiB | 0% | 1.6× | 365 ms |

The engine needs about 4.8 GiB besides the cache (LM weights 2.8, codec decoder 0.4, buffers 0.7, the codec's working
memory 0.75), so a 6 GB card, with about 5 GiB free, runs it. With the default limit (0) the engine takes what is free
less a sixteenth of it (256 MiB to 1 GiB). A cache smaller than one step's 320 experts gets no hits: every expert of
the step is copied.

The first sentence after loading is slower (about 1.1 s to the first audio), as the empty cache fills.

**RAM: at least 32 GB.** The experts take 18.1 GB of page-locked memory. Windows page-locks only about half of the
RAM for one process, so by default the engine page-locks at most 45% of the RAM (75% on Linux; `DRAMA_PIN_CAP_GB`
sets it); the experts past that stay in the mapped model files, and the CPU (AVX2) computes the ones the cache does
not hold. On a 32 GB machine that is about 3 GB of experts: at an 8 GiB limit 2.2× real time, 335 ms to the first
audio (the CPU's arithmetic differs from the GPU's, so the audio is not bit-identical, the speech is the same).
With 16 GB of RAM the experts do not fit at all.

## Quantization

`tools/convert.py` reads the original checkpoint shard by shard:

| tensor | format |
|---|---|
| routed experts (32B params, FP8 in the checkpoint) | int4, asymmetric, group 64, f16 scale+min, MSE clip search |
| attention / DeltaNet / shared expert / tower linears | int8, symmetric, group 128 |
| lm_head | only the 4097 sampleable rows (EOS + semantic band), bf16 |
| embeddings, router | bf16 |

## Install

The packages below install upstream drama-rs. [Build from this checkout](#setup) for the fork's chat and
Q4 offload features.

Upstream provides builds for Linux x86_64 (CUDA 12 runtime, Ampere or newer) and Apple Silicon (macOS 15+).
See the [upstream releases page](https://github.com/apiplant/drama-rs/releases).

```bash
brew install apiplant/tap/drama-rs     # Homebrew on Linux or Apple Silicon
sudo apt install drama-rs              # apt.apiplant.com
sudo pacman -S drama-rs                # apiplant.github.io/pacman
cargo install drama-rs                 # from crates.io (needs nvcc; DRAMA_CUDA_ARCH, default sm_89)
```

Repository setup for apt and pacman is in [`packaging/README.md`](packaging/README.md#using-the-packages).
As a library: `cargo add drama-rs --no-default-features` (drops clap, ureq and ntex); see `src/lib.rs` for an example.

## Model directories

The fork uses the same Drama 3 checkpoints as upstream.

| directory | what | size | needed for |
|---|---|---|---|
| `drama-3-q4` | converted build: dense int8 weights, int4 experts, codec, tokenizer | 21 GB | Q4 modes and a source of dense weights for FP8 |
| `drama-3` | the original [fishaudio/drama-3](https://huggingface.co/fishaudio/drama-3) checkpoint (block-FP8) | 39 GB | the full text output head for chat and the original FP8 experts |

Each is looked up in `models/<name>` in the working directory, its parent or next to the binary, then in
`~/.cache/drama-rs/<name>` (`$XDG_CACHE_HOME/drama-rs`), where they can be symlinks:

```bash
ln -s /path/to/drama-3-q4 ~/.cache/drama-rs/drama-3-q4
ln -s /path/to/drama-3    ~/.cache/drama-rs/drama-3
```

- `--model` (or `$DRAMA_MODEL`) names either directory. In FP8 mode, drama can generate the dense weights,
  codec and tokenizer from the original if the converted build is absent. Use `--original`, `--fp8-model`,
  or `$DRAMA_FP8_MODEL` to specify the original checkpoint explicitly.
- A missing `drama-3-q4` is downloaded from [apiplant/drama-q4](https://huggingface.co/apiplant/drama-q4)
  (about 21 GB) into `~/.cache/drama-rs/drama-3-q4`. The old `drama-q4` name is still found. The original is never
  downloaded for you: `hf download fishaudio/drama-3 --local-dir models/drama-3`.
- `--experts auto` (default) runs the original FP8 experts if the original is found and fits, otherwise the int4
  experts, and says which on startup. See the next section for the choices.

## Setup

The original checkpoint is required for chat or FP8 experts. For speech with int4 experts, the converted
checkpoint is sufficient. To embed the web studio, run `(cd ui && pnpm install && pnpm build)` before building the binary.

```bash
# 1. Download the weights
hf download apiplant/drama-q4 --local-dir models/drama-3-q4
hf download fishaudio/drama-3 --local-dir models/drama-3      # required for chat or FP8 experts

# 2. build (CUDA toolkit in /opt/cuda, or set CUDA_PATH; DRAMA_CUDA_ARCH defaults to sm_89,
#    a comma-separated list such as sm_86,sm_89 builds for several GPUs; DRAMA_CUDA_NO_PTX=1 omits
#    the PTX, so only the listed GPUs run. On Windows, build from a VS developer prompt)
cargo build --release
```

### Converting from the original checkpoint (optional)

To rebuild the quantized weights yourself from the original FP8 checkpoint:

```bash
hf download fishaudio/drama-3 --local-dir models/drama-3   # 42 GB

# needs a CUDA PyTorch; ~1 min per layer is plenty
python tools/convert.py models/drama-3 models/drama-3-q4

# the codec and tokenizer: `drama` converts them (in Rust) the first time it runs with models/drama-3 and no int4
# build, into ~/.cache/drama-rs/drama-3-dense
drama speak --text hi --out /dev/null
cp ~/.cache/drama-rs/drama-3-dense/{codec.safetensors,tokenizer.json} models/drama-3-q4/
```

## Usage

The examples use the default experts (FP8 when `models/drama-3` is there, split between VRAM and RAM by what
the GPU has free, else int4). Add `--experts q4` for low latency (8.9x real time, first audio in ~150 ms).

```bash
# speak to a file
drama speak --model models/drama-3-q4 --text "Hello there." --out hello.wav

# stream to the speakers while generating (PipeWire / pw-play)
drama speak --model models/drama-3-q4 --text "Hello there." --play

# clone a voice from a reference clip and its transcript
drama speak --model models/drama-3-q4 --play \
  --ref-wav voice.wav --ref-text "Exactly what is said in voice.wav." \
  --text "<|speaker:0|> [sighs] Fine. If we miss it, it's on you."

# on a smaller card: at most 8 GiB of VRAM, the routed experts in RAM
./target/release/drama speak --model models/drama-3-q4 --vram-gb 8 --text "Hello there." --out hello.wav

# keep the model loaded and speak every line typed on stdin
drama speak --model models/drama-3-q4 --interactive --play
```

Text is generated one sentence at a time, like the reference server's streaming endpoint.
Without a voice reference, Drama 3 often never ends after a sentence-final full stop when more
text follows. It fills the rest with silence: about a quarter of runs, measured on both the
original FP8 weights and this int4 build. Speaking each sentence on its own avoids that. A
speaker with no `--ref-wav` gets their own first sentence as the reference for the rest, so the
voice stays the same, and a sentence that still stalls is cut at a length cap and said again.
`--no-split` turns all of this off.

Sampling defaults follow the reference server: `--temperature 1.0 --top-k 30 --top-p 0.9`,
plus repetition-aware sampling over the last 16 frames. Multi-speaker text uses
`<|speaker:N|>` tags (N in 0..15); inline tags like `[laughs]` are passed through.

### Conversations and spoken replies (CUDA)

`drama serve --chat` enables conversational replies in the existing web studio. Its Chat and Script tabs
use the same loaded DRAMA model, TTS engine and voice controls. Text generation is part of drama-rs itself.
For CLI conversations, `drama chat` generates a text reply with that same model. With `--speak` it then
synthesizes the selected reply text; `--play` also plays it. These are two sequential passes through one
loaded backbone. Conversation history contains text and optional reasoning; audio frames do not enter the
text conversation. No separate Qwen model or weight modification is needed.

The terminal starts with the studio's Valley girl preset, shared voice instructions, role labels, and `[` generation prefix.
Edit the paragraphs in [`chat-templates.json`](chat-templates.json) to change the templates. The terminal reads the file
from the current directory on startup and uses built-in defaults if it is absent. `--templates PATH` selects another file.
Rebuild the web studio to apply edits to its defaults.

```sh
./target/release/drama chat --play --preset pirate
```

Use `--preset valley-girl|pirate|aristocrat|none` or `/preset NAME` during a conversation. `--instructions TEXT`
overrides the shared instructions, and `--system TEXT` replaces the full pinned prompt. When speaking, the terminal
shortens long silences and keeps the default voice across replies. `/reset-voice` starts a fresh voice.
`--speech-prefix '[whispers]'` adds a delivery tag and `--speech-regex PATTERN REPLACEMENT` applies a replacement
to spoken text. Repeat `--speech-regex` for more rules. Bare Rust regex patterns replace all matches and `/pattern/flags`
also accepts `g`, `i`, `m`, `s`, and `u`. Playback uses adaptive buffering by default. See `drama chat --help` for
buffer, chunk size, stalled attempt, and silence controls.

The converted checkpoint contains the full input embedding but only the speech output head. Chat also uses
the full-vocabulary `lm_head.weight` (BF16) from the **same original DRAMA checkpoint**. Normal model resolution
finds it next to the converted directory, in `models/drama-3`, or in the drama-rs cache. You can point `--model`
at the original directly, or use `--original PATH` when it is stored elsewhere. This adds about 0.96 GiB of GPU weights, plus a small logits buffer and
a second CUDA graph. The backbone, experts, caches and scratch buffers are shared. Ordinary TTS without
`--chat` does not load the extra head. Native chat currently requires CUDA; the existing MLX speech path is unchanged.

```bash
# Interactive text replies, optionally spoken using the same model
drama chat --model models/drama-3-q4 --experts q4 \
  --max-len 8192 --play \
  --keep-last-messages 12 --session-out outputs/chat/session.json

# A single question, with thinking enabled and reasoning printed separately
drama chat --model models/drama-3-q4 --experts q4 \
  --prompt "What is the capital of France?" \
  --thinking --show-reasoning --max-tokens 1024 --speak

# The web studio's Chat tab, using the same engine as /v1/speak
drama serve --chat --model models/drama-3-q4 --experts q4 --max-len 8192

# The same integrated server with int4 experts in RAM and a 12 GiB GPU budget
drama serve --chat --model models/drama-3-q4 --experts q4-ram \
  --vram-gb 12 --max-len 8192

# Pin ten layers' Q4 experts in VRAM and cache experts from the remaining layers
drama serve --chat --model models/drama-3-q4 --experts q4 \
  --vram-layers 10 --vram-gb 12 --max-len 8192

# CLI conversations use the same offload and context controls
drama chat --model models/drama-3-q4 --experts q4-ram \
  --vram-gb 12 --max-len 8192 --play --keep-last-messages 12
```

With chat enabled, the text output head is loaded before sizing the Q4-RAM expert cache, so it shares the
VRAM budget with speech. Automatic int4 placement also reserves space for that head. Text and audio decode
use the same expert cache; text prefills do not use or overwrite the saved speech-prefix snapshot. The speech
memory and performance figures above are from the source offload implementation; the combined chat path
has not been benchmarked. Longer contexts allocate larger buffers and may need a larger GPU budget.

Voice-prefix reuse is enabled for speech; `--no-voice-reuse` disables it for CLI and server runs. In the WebUI,
**Advanced speech → Keep stalled attempts** controls whether retried sentences reach playback immediately.
Turning it off buffers each sentence until generation finishes. The API exposes the same `keep_stalled`
boolean, defaulting to true.

Build the UI before the binary to include the Chat tab: `(cd ui && pnpm install && pnpm build)`, then
`cargo build --release`. Open `http://127.0.0.1:8080/` and select **Chat**.
The studio also keeps voice clips and transcripts in browser storage so references can be restored after a
server restart. Voice registration, reference editing and advanced speech settings work in both tabs.

Each message has a bottom-right action row: **Edit**, **Speak**, **Speak selected**, **Delete**. User messages also
have **Re-send**; **Save & re-send** sends an edited message immediately. Both use history up to that message
and replace all later messages with a new reply. **Save** alone keeps later replies. Editing saves the
new text into future conversation context and resets any stale reasoning and speech preview for that message;
later replies are kept. Delete removes the selected message and its reasoning from visible history and future
context. **Undo delete** restores the most recent removal. Deleting an answer allows **Retry reply** to answer
the remaining question again. History edits are available while generation is idle. The pinned prompt is
managed in Chat settings.

**Chat settings → Speech processing** is always visible. **Speech prefix** prepends text or delivery tags to each
spoken chat message. **Speech regex rules** apply JavaScript regex replacements in order to the selected speech
before the prefix is added; rules support patterns, replacements (including `$1` captures), flags, disabling,
removal and reordering. Both bare patterns with a separate Flags field and JavaScript `/pattern/flags` literals
are supported; literals use their own flags. **Test speech rules** shows editable input and the replacement
result, including the prefix, as you type. **Use latest reply** tests the most recent selected response text.
These settings are saved in the browser. They affect automatic speech, **Speak** and **Speak selected**.
The speech preview is collapsed by default; the original reply stays in the
conversation. Editing the preview creates a manual override; **Reset to rules** restores the current replacements.
Empty speech stays silent, even with a prefix.

**Inspector → Output → Keep default voice** is enabled by default. The first completed, uncapped utterance
anchors the default voice for later speech in the same browser tab, using its generated codec codes directly.
A fixed seed repeats sampling but does not fix speaker identity across different text. **Reset default voice**,
reloading the tab or restarting the server starts a new reference; the voice cache holds the 64 most recently
used sessions. Named voices and scripts with speaker tags use their existing voice selection. A reference
improves consistency, but delivery can still vary with text. Only complete, uncapped utterances from successful
requests can supply an anchor. For a voice that survives restarts, save a reference clip as a named voice.

The WebUI enables **Add role labels** in Chat settings by default. It
adds standalone `USER:` and `ASSISTANT:` labels, with separate instructions, history and latest-message sections.
These labels use no square brackets (which DRAMA uses for vocal delivery) or paired tags. Older UI settings
are migrated with labels enabled, and subsequent changes persist. The API enables them with `role_guard: true`.
Use `--role-guard=false` to turn them off in the terminal. Start a new chat or edit/delete existing incorrect
replies to avoid carrying them forward as examples.

**Saved system prompts** in Chat settings contains Valley girl, Pirate captain and Posh aristocrat presets.
Each preset asks the model to start its vocal delivery description with the character name.
**Instructions for all voices** sets the shared format for spoken replies, independently of the character.
Valley girl is the default. Untouched copies of the older built-ins are upgraded; custom edits are preserved.
Select a preset and **Load** it, or edit the prompt and **Save as new**; a dialog asks for its name.
Your saved prompts support **Update saved** and **Delete saved**; built-in demos remain available. The library
is saved locally in the browser, independently of conversation history and the selected API server.

Chat settings opens in a dialog. The web studio combines shared and character instructions into one pinned
user prompt that survives history trimming. The CLI and API use the same `System prompt:` heading, including
for a leading system entry in `messages`. Set the prompt with `--system "Reply in short sentences."`
(`--initial-message` is an alias) or the API's `initial_message`. The CLI's `--use-system-role` and the API's
`use_system_role` can send it as an actual system message.

**Generation prefix** supplies the beginning of the assistant answer before sampling. The studio and terminal
default to `[` to encourage a vocal description and pause the prefix while thinking is enabled. The prefix is
included in the returned answer and speech. Use `--generation-prefix ''` to clear it in the terminal. The API's
`generation_prefix` defaults to empty.
The older **Speech prefix** only modifies text after generation, immediately before TTS.
Speech replaces `...` and `…` with a period. Takes are hidden in chat until **Show takes** is clicked.
**Shorten long silences** is enabled in Inspector → Output. It reduces near-silent gaps of at least 0.8 seconds
to about 0.3 seconds, preserving shorter pauses. Processing works across streamed chunks, and playback,
waveforms and saved takes use the shortened audio. Disable it to keep generated timing. Advanced speech
controls in the inspector are always visible.
When editing a message, Enter saves, Shift+Enter inserts a line, and Ctrl+Enter saves and generates
(a new reply for user messages, speech for assistant messages). Connection settings are at the bottom of the inspector.
The TTS pass still uses the original
speech instructions in [`src/prompt.rs`](src/prompt.rs): `convert the provided text to speech`, or
`convert the provided text to speech reference to the following:` when cloning a reference.

The CLI and Chat settings expose these independent controls:

| Control | CLI | Behavior |
| --- | --- | --- |
| Thinking | `--thinking` / `--thinking=false` | Opens the assistant's thinking block, or supplies an empty closed block. Defaults off. Reasoning counts toward the response limit. |
| Show reasoning | `--show-reasoning` | Prints it separately in the CLI; the UI uses a collapsed disclosure. |
| Keep reasoning in context | `--keep-reasoning` | Includes completed reasoning in future text prompts. Defaults off; unfinished thinking is excluded. |
| System prompt | `--system TEXT` | Pinned assistant instructions, retained when history is trimmed. |
| Actual system role | `--use-system-role` | Opts into the real system role. DRAMA can behave unusually with it enabled. |
| Experimental role labels | `--role-guard=false` | Switch from plain `USER:` / `ASSISTANT:` labels to ChatML. |
| Prior history | `--keep-last-messages N` | Keeps at most N prior conversation messages, excluding the current user and pinned initial message. Omitted keeps all that fit; 0 keeps just the current and initial messages. |
| Token budget | `--context-tokens N` | Budget for prompt plus maximum response, at most `--max-len`. Defaults to the engine capacity. |
| Context overflow | `--context-overflow trim\|error` | Removes oldest whole turns or returns an error. Never truncates the current or initial message. |
| Response sampling | `--text-temperature`, `--text-top-k`, `--text-top-p`, `--seed` | Separate text sampling; existing `--temperature`, `--top-k`, `--top-p` control speech. |
| Speech selection | `--speech-part MODE` | `final` (default), `quotes`, `tagged`, `reasoning`, `all`, or `none`. |
| Speech tag | `--speech-tag say` | Tagged mode speaks only complete `<say>...</say>` spans. Ask the model to use that format in your user message. |

History is trimmed in complete turns, so an odd message limit may keep fewer messages than requested.
Trimming affects the next prompt, preserving the visible transcript. Each generation prefills fresh model
state, which also lets speech safely reuse the caches between text turns. A question/initial message that cannot fit
alongside the reserved response produces a clear error. Change `--max-len` at startup to allocate more capacity;
changing the per-request context budget does not resize GPU buffers.

Final-answer speech excludes reasoning, fenced code blocks and `<silent>...</silent>` blocks. Quotes mode
speaks complete straight or curly double-quoted spans; tagged mode requires a closing tag and has no fallback.
Reasoning is spoken automatically only with the explicit `reasoning` or `all` selection. The thinking prompt
matches the checkpoint's supplied template: it opens `<think>`, and generated `</think>` separates reasoning
from the final answer. If no closing marker is generated, the UI shows the text as an unseparated response
instead of claiming it is all reasoning. Automatic final-answer speech stays empty; manual **Speak** and
**Speak selected** remain available. Editing and saving that text explicitly turns it into answer text.

`finish=length` means the maximum response-token limit was reached; that budget includes both reasoning and
the answer. It does not by itself prove the prose is visibly cut off or that an answer was misclassified.
Each assistant message's **Raw response** disclosure preserves generated markers and the stop reason for
inspection. The UI trusts the server's separated content fields rather than parsing the final answer again.
The speech preview remains editable independently of conversation history.

In the CLI, `/system-role on|off`, `/thinking on|off`, `/reasoning-context on|off`, `/keep N|all`, and `/speech MODE` change the next
turn's settings. `/reset` clears the conversation while retaining the initial message; `/quit` exits.
`--session-out` saves messages, separate reasoning, speech selections and usage after every reply, before
speech synthesis. Voice cloning uses the existing `--ref-wav` / `--ref-text` pair.

`POST /v1/chat/completions` accepts the conversation and native options; it returns complete JSON, including
`choices[0].message.content`, `reasoning_content`, `reasoning_complete`, `reasoning_unseparated`, `raw_content`
and `speech_text`, along with `choices[0].finish_reason` and token usage with `dropped_messages`.
The caller sends conversation history with each request; the server
does not retain a shared conversation across clients. `/v1/info` reports `chat.enabled` and engine capacity.

```bash
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "initial_message": "Answer in short, complete sentences.",
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "thinking": false,
  "keep_reasoning": false,
  "keep_last_messages": 12,
  "max_tokens": 256,
  "speech_part": "final"
}'
```

This endpoint generates text only. Send its `speech_text` to `/v1/speak` to synthesize audio; the WebUI does
this automatically with the selected voice. Local text and speech requests queue on the same GPU worker.
Text completions return once finished; speech can stream through the existing WAV endpoint.
See `/docs` for request and response fields.

### HTTP server

```bash
drama serve                                   # http://127.0.0.1:8080; --addr 0.0.0.0:8080 to expose it
drama serve --voice me=voice.wav="Exactly what is said in voice.wav."   # preload voices (repeatable)

curl localhost:8080/v1/speak -d '{"text": "Hello there."}' -o hello.wav
curl localhost:8080/v1/speak -d 'Plain text works too.' -o hi.wav
curl -sN "localhost:8080/v1/speak?stream=1" -d '{"text": "Streams while it renders."}' | pw-play -   # or ffplay -
curl "localhost:8080/v1/voices?name=me&text=Exactly%20what%20is%20said." --data-binary @voice.wav
curl localhost:8080/v1/speak -d '{"text": "In my voice.", "voice": "me", "seed": 7}' -o me.wav

# dialogue: alice is <|speaker:0|>, bob <|speaker:1|> (or {"0": "alice", "1": "bob"})
curl localhost:8080/v1/speak -o talk.wav -d '{"voices": ["alice", "bob"],
  "text": "<|speaker:0|> Are you coming? <|speaker:1|> [sighs] Fine, give me a minute."}'
```

`POST /v1/speak` takes JSON (`text`, and optionally `voice`, `voices`, `stream`, `temperature`, `top_k`, `top_p`, `seed`,
`split`, `max_new`, `voice_session`) or the text as a plain body, and returns 44.1 kHz mono 16-bit WAV. A
`voice_session` key (1–64 bytes) reuses a generated reference between requests without explicit voices or
speaker tags; choose a fresh key to reset. With `stream` the WAV is sent
while it is generated. `GET /v1/voices` lists the voices and `GET /health` returns `ok`. One GPU engine serves
requests in order. The server is the `serve` feature (ntex), which needs Rust 1.97.

Open `http://127.0.0.1:8080/` for the web UI, a small studio built into the binary: a script editor that highlights
speaker and `[laughs]`-style tags, a voice library (drop in or record a clip), per-speaker casting, sampling controls,
audio that plays while it is generated (buffered so it never stalls on a GPU slower than real time) and a list of takes
with waveforms and WAV download. `/docs` has the API reference (OpenAPI 3.1 at `/openapi.json`).

The **Connection** button opens **Inspector → Server connection**. Set **Drama API base URL** to a server root
such as `http://127.0.0.1:8080`. The UI connects automatically on startup, applies URL edits after a short pause
or when you leave the field, and retries failed connections in the background. No Connect action is required.
The setting is saved in this browser and applies to chat,
speech streaming, voices, transcription, capability checks and the API documentation link. Blank uses the current
page's server, and an optional trailing `/v1` is normalized automatically. Connection failures and disabled chat are
shown separately. Start this fork's server with `--chat` to enable chat. If a compatible server omits chat status
from `/v1/info`, the studio checks `/openapi.json` for `POST /v1/chat/completions`.

To run the UI on another port, use `(cd ui && pnpm dev)` or serve a production build of `ui/dist`, then choose
the API URL in Connection settings. The API supports credential-free cross-origin GET/POST requests and OPTIONS
preflights, so a reverse proxy is optional. The Vite development proxy also works with a blank base URL;
`DRAMA_URL=http://host:8080 pnpm dev` in `ui/` changes that proxy target.

![The drama web UI](docs/ui.png)

When the [`fluid-speech`](https://fluid-speech-rs.apiplant.com) binary is on `PATH` (or named by `$FLUID_SPEECH`), the
server can transcribe: `POST /v1/transcribe` takes an audio clip and returns `{"text": ...}`, and registering a voice
without `text` transcribes the clip for you (the UI does this as soon as you add one). It runs on the CPU so the GPU stays
with the TTS model (`DRAMA_TRANSCRIBE_DEVICE` overrides that). Without the binary transcription is disabled: `GET /v1/info`
says so, the UI shows a link to install it, and you type transcripts by hand. `fluid-speech` is not bundled.

The UI lives in `ui/` (Solid 2 + Tailwind) and is embedded at build time: run `pnpm install && pnpm build` in `ui/`
before `cargo build`, or the binary serves the API without it.

Other commands: `encode` / `decode` (codec only), `bench` (decode speed), `trace` (engine tests).

## Tests

All checks compare against a plain-PyTorch reference (`tools/reference.py`):

```bash
PY=python  # a CUDA PyTorch
$PY tools/make_tiny.py models/drama-3/config.json test/tiny-src --tokenizer models/drama-3/tokenizer.json
$PY tools/convert.py test/tiny-src test/tiny
$PY tools/check_engine.py test/tiny                     # engine logits vs reference, per step
# int4 vs original FP8 (KL, top-1), on a real prompt: random rows make the model emit EOS,
# which never happens mid-utterance in real use and skews the codebook-head comparison
drama speak --model models/drama-3-q4 --text "..." --out x.wav --prompt-out test/work/prompt.bin
$PY tools/check_engine.py models/drama-3-q4 --original models/drama-3 --rows-file test/work/prompt.bin --steps 12
$PY tools/check_codec.py models/drama-3/codec.pth clip.wav test/work models/drama-3-q4/codec.safetensors
```

`tools/make_bench_model.py` writes a full-size random model for speed/memory tests without the
download.

## Layout

```
kernels/drama.cu   LM kernels: int8/int4 GEMVs, fused MoE, gated DeltaNet, attention, sampling
kernels/codec.cu   codec kernels: im2col, snake, ConvNeXt, windowed attention, VQ encode
src/engine.rs      prefill (cuBLAS + grouped MoE) and the graph-captured decode step
src/codec.rs       streaming codec decoder, encoder, resampler
src/tts.rs         prompt -> frames -> audio pipeline, LM and codec overlapped
ref/               upstream sources used as the reference (sglang-omni, codec)
```
