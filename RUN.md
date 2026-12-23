# voxlocal — Quick Run Guide (Windows)

## 1. 20-Second Speaker Echo Test (Zero Dependencies!)
Test WebRTC AEC3 on your laptop/desktop speakers without Python or Ollama:

```powershell
# Baseline WITHOUT AEC3 (stay silent 15s -> watch false barge-ins)
.\voxlocal.exe --test-aec --no-aec --wav assets\test_speech_48k.wav --seconds 15 --gain 0.9

# WITH voxlocal AEC3 (stay silent 10s -> 0 false barge-ins, then speak over the AI!)
.\voxlocal.exe --test-aec --wav assets\test_speech_48k.wav --seconds 20 --gain 0.9
```

## 2. One-Command Setup for Voice Chat
Requires **Python 3.10+** and **Ollama** (pass `-SkipOllama` if using LM Studio / llama.cpp / vLLM):

```powershell
.\scripts\setup.ps1
# Add -Arabic for the local Arabic Piper voice:
.\scripts\setup.ps1 -Arabic
```

## 3. Talk to Ollama / LM Studio / llama.cpp
```powershell
# Ollama (default: http://127.0.0.1:11434)
.\voxlocal.exe --chat --lang en --model qwen3:8b

# LM Studio / llama.cpp / vLLM (any .../v1 OpenAI-compatible server)
.\voxlocal.exe --chat --base-url http://127.0.0.1:1234/v1 --model local-model

# Arabic voice chat (after .\scripts\setup.ps1 -Arabic)
.\voxlocal.exe --chat --lang ar --model qwen3:8b
```

## 4. Freefall Voice Bridge (Optional)
```powershell
# Safe dry-run preview (injects nothing)
.\voxlocal.exe --freefall --lang en

# Live mouse/keyboard control (wake word required by default; say "stop" anytime to abort)
.\voxlocal.exe --freefall --freefall-live --lang en
```
Custom Freefall install path: pass `--freefall-python <PATH>` or set `VOXLOCAL_FREEFALL_PYTHON`.
