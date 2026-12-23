# voxlocal

**Native Rust full-duplex local voice engine for Ollama, LM Studio, llama.cpp, vLLM & Freefall — WebRTC AEC3, ~80–100ms barge-in, and ~650ms post-VAD pipeline latency on open laptop/desktop speakers (no headphones required).**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.85+-orange.svg)](https://www.rust-lang.org/)

---

## Why `voxlocal` exists

Most local voice assistants for Ollama fail on open speakers for three reasons:
1. **Self-interruption / speaker echo loops:** Without real acoustic echo cancellation, the microphone hears the AI speaking and triggers endless false barge-ins.
2. **Broken or sluggish barge-in:** Interrupting the AI mid-sentence either blocks until the sentence finishes or leaks stale buffered audio into the next turn.
3. **High latency:** Cold-spawning TTS per sentence or running unbuffered Python pipelines turns every reply into a 3–5 second wait.

`voxlocal` solves the hard real-time audio layer in native Rust:
- **Pure-Rust WebRTC AEC3 (`sonora`)** + High-Pass Filter + Noise Suppression + AGC2 fed by the exact 10ms speaker playback reference at native **48 kHz** WASAPI rate.
- **Silero VAD v5 (`voice_activity_detector`)** running on the echo-cancelled 16 kHz stream with lock-free SPSC ring buffers (`ringbuf`).
- **Fast barge-in cutoff (~80–100ms end-to-end acoustic cutoff):** `64ms` Silero VAD detection (`2 × 32ms` chunks) + `~10–20ms` WASAPI output buffer drain (atomic abort flag flips in `<1µs`), plus instant background TTS pre-warm so zero stale audio bleeds into the next turn.
- **Works with any local LLM server:** Native Ollama `/api/chat` (`think: false` for Qwen3/DeepSeek) **plus** auto-detected OpenAI-compatible `/v1/chat/completions` SSE for **LM Studio**, **llama.cpp (`llama-server`)**, **vLLM**, **LocalAI**, and **Jan**.

---

## Real-World Bare-Laptop Benchmark (Windows, Built-In Speakers)

Tested on a Windows laptop's built-in speakers (`Speakers (Realtek(R) Audio)`) and built-in mic (`Microphone Array (Realtek(R) Audio)`) at high volume (`--gain 0.9`) with **Windows Audio Enhancements explicitly turned OFF** (`mmsys.cpl` → `Enable audio enhancements` unchecked), using the exact default v0.1.0 settings (`NS=moderate`, `vad_threshold=0.40`, `barge_chunks=2`):

| Test Condition (Built-In Laptop Speakers, OS Enhancements OFF) | Without AEC3 (`--no-aec`) | With **`voxlocal` AEC3** |
|---|---:|---:|
| **Peak speaker echo hitting mic (`mic_raw`)** | `-26.9 dB` | `-24.9 dB` (louder!) |
| **Residual audio after processing (`after_aec3`)** | `-26.9 dB` | `-80.6 dB` to `-83.2 dB` |
| **Measured Echo Return Loss Enhancement (ERLE)** | `+0.0 dB` | **up to `+55.7 dB`** (up to `+59.7 dB` with `--ns high`) |
| **Silero VAD during silence while AI speaks** | `0.52` – `0.87` | **`0.00`** across 12.2s continuous playback |
| **False barge-ins during silence** | **4 false triggers in 10s** | **0 false triggers** |
| **Double-talk barge-in (human voice `-34.2 dB`, quieter than `-24.9 dB` echo)** | Broken by echo | **Clean trigger (`vad=0.87`, `~80–100ms` acoustic cutoff)** |

### Live Latency Breakdown with Local Ollama (RTX 3060 Ti 8 GB, Windows 11)
- **STT (`faster-whisper small`, CUDA `float16`, persistent warm worker):** `216ms – 410ms`
- **LLM TTFT (`qwen3-vl:4b-instruct` / `qwen3:8b`, streaming `/api/chat`):** `26ms – 77ms`
- **Post-VAD pipeline latency (endpoint closed → first audio on speakers, excluding trailing silence):** **`460ms – 878ms`** (median `~650ms`, including after rapid consecutive barge-ins)
- **Total human-perceived turn latency (including default `--silence-ms 900` endpointing wait):** **`~1.35s – 1.75s`** (tunable down to `--silence-ms 550` for `~1.0s – 1.2s` faster turn-taking)

---

## Architecture

```text
  [Mic 48kHz WASAPI] ──► Lock-free SPSC RingBuffer ──┐
                                                      ▼
  [Speaker Playback 48kHz] ──► 10ms Reference ──► [Sonora WebRTC AEC3 + HPF + NS + AGC2]
         ▲                                            │
         │ (Atomic abort + <1µs drain on barge-in)    ▼ 16kHz clean mono
  [Persistent Warm Piper TTS]                 [Silero VAD v5 (32ms frames)]
         ▲                                            │
         │ (Sentence-chunked streaming)               ▼ Speech endpoint / Barge-in
  [Ollama /api/chat] ◄──── [Warm CUDA faster-whisper STT worker]
```

---

## Try the 20-Second Speaker Echo Test (Zero Dependencies!)

You do **not** need Python, Ollama, or Piper just to verify AEC3 + barge-in on your own laptop speakers. Download the pre-built `voxlocal.exe` + `test_speech_48k.wav` from [GitHub Releases](https://github.com/abdelrazzakkayrawan/voxlocal/releases) (or build with `cargo build --release`) and compare:

```powershell
# 1. Baseline WITHOUT AEC3 (stay silent for 15s on loud speakers -> watch false barge-ins fire)
.\voxlocal.exe --test-aec --no-aec --wav test_speech_48k.wav --seconds 15 --gain 0.9

# 2. WITH voxlocal WebRTC AEC3 (stay silent 10s -> 0 false barge-ins, then speak over the AI -> instant cut!)
.\voxlocal.exe --test-aec --wav test_speech_48k.wav --seconds 20 --gain 0.9
```

*(Note: Some Windows laptops enable Realtek/Intel hardware AEC in OS Audio Enhancements by default. To test raw software AEC3 performance, temporarily disable **Enable audio enhancements** in `mmsys.cpl` → Recording → Microphone → Advanced.)*

---

## Quick Start — Live Voice Chat with Ollama (Windows)

### Prerequisites
- [Ollama](https://ollama.com/) running locally (`ollama serve`) with a model pulled (e.g., `ollama pull qwen3:8b` or `ollama pull qwen3-vl:4b-instruct`)
- [Rust](https://rustup.rs/) (if building from source) + Python 3.10+ (for CUDA/CPU `faster-whisper` STT)

### Option A: Pre-Built Windows Release Zip (Fastest — No Rust Required)
1. Download and extract `voxlocal-<tag>-windows-x64.zip` from [GitHub Releases](https://github.com/abdelrazzakkayrawan/voxlocal/releases) (automatically built on every version tag via GitHub Actions; includes `voxlocal.exe`, `scripts/`, `assets/test_speech_48k.wav`, and `RUN.md`).
2. Run the single setup command (checks Python & Ollama with clear errors if missing, installs `faster-whisper`, downloads Piper + voice):
```powershell
.\scripts\setup.ps1
# Add -Arabic for local Arabic TTS, or -SkipOllama if using LM Studio / llama.cpp / vLLM
```
3. Start talking:
```powershell
.\voxlocal.exe --chat --lang en --model qwen3:8b
```

### Option B: Build from Source
```powershell
git clone https://github.com/abdelrazzakkayrawan/voxlocal.git
cd voxlocal

# Single setup command (fails clearly if Python or Ollama is missing)
.\scripts\setup.ps1
cargo build --release

# Ollama (default: http://127.0.0.1:11434)
.\target\release\voxlocal.exe --chat --lang en --model qwen3:8b

# LM Studio / llama.cpp / vLLM (auto-detects OpenAI /v1/chat/completions SSE when URL ends with /v1)
.\target\release\voxlocal.exe --chat --base-url http://127.0.0.1:1234/v1 --model local-model

# Arabic conversation (requires .\scripts\setup.ps1 -Arabic)
.\target\release\voxlocal.exe --chat --lang ar --model qwen3:8b
```

> **VRAM tip for 8 GB GPUs (e.g. RTX 3060 Ti):** Pair `--whisper-model small` (~1 GB VRAM) with `qwen3:8b` (~5.2 GB VRAM), or `--whisper-model large-v3` (~3.1 GB) with `qwen3-vl:4b-instruct` (~3.3 GB) so both models stay 100% in VRAM at ~30–70ms TTFT.

---

## Bonus: Full-Duplex Voice Bridge for `Freefall` (Local Skydive Desktop Agent)

If you use [Freefall](https://github.com/freefall-ai/freefall) on Windows to control your mouse & keyboard by voice, `voxlocal` can replace its blocking mic loop with continuous WebRTC AEC3 + Silero VAD + CUDA Whisper + live voice abort:

```powershell
# Safe dry-run preview first (prints planned actions, injects nothing; no wake word required)
.\target\release\voxlocal.exe --freefall --lang en

# Real mouse & keyboard control (requires wake word 'freefall' / 'فري فول' / 'حاسوب' by default!)
# Stop commands ('stop', 'stop it', 'توقف يا زلمة', 'وقف التنفيذ') NEVER require a wake word.
.\target\release\voxlocal.exe --freefall --freefall-live --lang en

# Optional: opt out of the wake-word requirement in live mode
.\target\release\voxlocal.exe --freefall --freefall-live --no-wake-word --lang en
```

> **Warning — `--freefall-no-confirm`:** You can optionally pass `--freefall-no-confirm` alongside `--freefall-live` to skip Freefall's terminal confirmation prompts. Only enable this if you understand the risk: it allows the agent to send messages, delete files, submit forms, or trigger irreversible actions without asking first. Keep your wake word enabled or be ready to say `"stop"` / press `Esc` twice to abort immediately.

---

## Key CLI Options

| Flag | Default | Description |
|---|---:|---|
| `--chat` | default | Live full-duplex voice chat with local Ollama |
| `--test-aec` | `false` | Standalone AEC3 + barge-in acoustic test using a 48 kHz WAV file |
| `--no-aec` | `false` | Disable AEC3/NS/AGC2 in `--test-aec` for A/B echo comparison |
| `--freefall` | `false` | Full-duplex voice bridge with live voice-abort for Freefall (safe dry-run by default) |
| `--freefall-live` | `false` | Enable real mouse/keyboard injection in `--freefall` mode (requires wake word by default) |
| `--wake-word` | `false` (dry-run) / `true` (live) | Require a wake word (`freefall` / `فري فول` / `حاسوب`) in `--freefall` dry-run mode |
| `--no-wake-word` | `false` | Opt out of the default wake-word requirement in `--freefall-live` mode |
| `--freefall-no-confirm` | `false` | **Dangerous:** Skip Freefall confirmation prompts in `--freefall-live` mode |
| `--freefall-python` | `C:\Program Files\Freefall\brain\python\python.exe` | Path to Freefall's Python binary (env: `VOXLOCAL_FREEFALL_PYTHON`) |
| `--freefall-config` | `%USERPROFILE%\.config\freefall\config.toml` | Optional path to Freefall `config.toml` (env: `VOXLOCAL_FREEFALL_CONFIG`) |
| `--model` | `qwen3-vl:4b-instruct` | LLM model name |
| `--base-url` / `--ollama-url` | `http://127.0.0.1:11434` | Ollama URL, or any `.../v1` OpenAI-compatible server (LM Studio, llama.cpp, vLLM) |
| `--api-key` | `""` | Optional bearer token for OpenAI-compatible servers (or `OPENAI_API_KEY` env var) |
| `--whisper-model` | `small` | `faster-whisper` model (`tiny`, `base`, `small`, `large-v3`) |
| `--lang` | `en` | Language (`en`, `ar`, `auto`, etc.) |
| `--vad-threshold` | `0.40` | Silero VAD speech threshold for barge-in (`0.0`–`1.0`) |
| `--barge-chunks` | `2` | Consecutive 32ms speech chunks required to fire barge-in (`2` = `64ms`) |
| `--ns` | `moderate` | WebRTC Noise Suppression level (`low`, `moderate`, `high`) |
| `--silence-ms` | `900` | Trailing silence before end-of-utterance |
| `--gain` | `0.75` | Speaker output gain (`0.1`–`1.0`) |
| `--list-devices` | `false` | Print detected audio input/output devices and exit |

---

## Current Scope & Roadmap (`v0.2.0`)

`voxlocal` is an early `v0.1.0` release tested primarily on **Windows 11 (WASAPI + NVIDIA CUDA)** with a lightweight Python worker for `faster-whisper` STT. Planned for `v0.2.0` based on community feedback:
- [ ] **`voxlocal serve`**: OpenAI-compatible `/v1/realtime` WebSocket server so any web UI or desktop agent can plug into `voxlocal` as a drop-in local voice backend
- [ ] **Zero-Python Single Binary**: Native Rust ONNX/Whisper STT via `ort` (already statically linked for Silero VAD)
- [ ] **Cross-platform verification** on Linux (PipeWire/ALSA) & macOS (CoreAudio)
- [ ] **Pluggable TTS backends** (Kokoro ONNX, OpenAI-compatible `/v1/audio/speech`)

Feedback, benchmarks on your hardware, and PRs are very welcome — open an issue and tell us which `v0.2.0` feature you want first!

---

## License

MIT — see [LICENSE](LICENSE).
