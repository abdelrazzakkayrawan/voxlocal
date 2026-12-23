"""Persistent warm CUDA faster-whisper STT worker for voxlocal.
Protocol over stdin/stdout (binary framing):
  Request : 4-byte little-endian uint32 byte_len + raw float32 16kHz mono PCM bytes
  Response: 1 line JSON: {"text": "...", "ms": 84, "lang": "en"}
"""
import glob
import json
import os
import re
import site
import struct
import sys
import time
import numpy as np

# Register pip-installed NVIDIA CUDA DLL directories (cublas/cudnn) on Windows
# before importing faster_whisper / ctranslate2.
_DLL_HANDLES = []
if os.name == "nt":
    search_roots = []
    try:
        search_roots.append(site.getusersitepackages())
    except Exception:
        pass
    try:
        search_roots.extend(site.getsitepackages())
    except Exception:
        pass
    extra_dirs = []
    for root in search_roots:
        if not root:
            continue
        for bin_dir in glob.glob(os.path.join(root, "nvidia", "*", "bin")):
            if os.path.isdir(bin_dir):
                extra_dirs.append(bin_dir)
    if extra_dirs:
        os.environ["PATH"] = os.pathsep.join(extra_dirs) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            for d in extra_dirs:
                try:
                    _DLL_HANDLES.append(os.add_dll_directory(d))
                except Exception:
                    pass

from faster_whisper import WhisperModel

# Common Whisper hallucinations on silence/pops (Arabic + English)
_HALLUCINATION_RE = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"اشترك.*القناة",
        r"لا\s*تنس.*اشتراك",
        r"تفعيل\s*الجرس",
        r"شكرا.*المشاهدة",
        r"ترجمة\s+",
        r"thanks?\s+for\s+watching",
        r"please\s+subscribe",
        r"^\s*[\.\-_,،!؟?\s]+\s*$",
    )
]


def _is_hallucination(text: str) -> bool:
    t = text.strip()
    if len(t) < 2:
        return True
    return any(rx.search(t) for rx in _HALLUCINATION_RE)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    model_name = sys.argv[1] if len(sys.argv) > 1 else "small"
    lang = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "auto" else None

    t0 = time.monotonic()
    try:
        model = WhisperModel(model_name, device="cuda", compute_type="float16")
        _ = list(model.transcribe(np.zeros(16000, dtype=np.float32), beam_size=2, language=lang)[0])
        dev = "cuda/float16"
    except Exception as e:
        sys.stderr.write(f"[stt_worker] CUDA init failed ({e}), falling back to CPU int8\n")
        sys.stderr.flush()
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        _ = list(model.transcribe(np.zeros(16000, dtype=np.float32), beam_size=2, language=lang)[0])
        dev = "cpu/int8"

    sys.stdout.write(
        json.dumps(
            {
                "ready": True,
                "model": model_name,
                "device": dev,
                "load_ms": int((time.monotonic() - t0) * 1000),
            }
        )
        + "\n"
    )
    sys.stdout.flush()

    stdin_bin = sys.stdin.buffer
    try:
        while True:
            hdr = stdin_bin.read(4)
            if not hdr or len(hdr) < 4:
                break
            nbytes = struct.unpack("<I", hdr)[0]
            if nbytes == 0:
                break
            raw = stdin_bin.read(nbytes)
            if len(raw) < nbytes:
                break
            audio = np.frombuffer(raw, dtype=np.float32).copy()
            t1 = time.monotonic()
            segments, info = model.transcribe(
                audio,
                beam_size=2,
                language=lang,
                vad_filter=False,
                condition_on_previous_text=False,
                no_speech_threshold=0.58,
            )
            kept = []
            for s in segments:
                txt = s.text.strip()
                if not txt:
                    continue
                if getattr(s, "no_speech_prob", 0.0) > 0.65 or getattr(s, "avg_logprob", 0.0) < -1.15:
                    continue
                kept.append(txt)
            text = " ".join(kept).strip()
            if _is_hallucination(text):
                text = ""
            ms = int((time.monotonic() - t1) * 1000)
            sys.stdout.write(
                json.dumps({"text": text, "ms": ms, "lang": info.language}, ensure_ascii=False)
                + "\n"
            )
            sys.stdout.flush()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
