import json
import os
import urllib.request
import zipfile
from pathlib import Path

PIPER_DIR = Path(r"C:\Users\Gaming Corner\.gemini\antigravity\scratch\voxlocal\assets\piper")
PIPER_DIR.mkdir(parents=True, exist_ok=True)

def download(url, dest: Path):
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"Already exists: {dest.name} ({dest.stat().st_size:,} bytes)")
        return
    print(f"Downloading {dest.name}...")
    req = urllib.request.Request(url, headers={"User-Agent": "voxlocal/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(131072)
            if not chunk:
                break
            f.write(chunk)
    print(f"  -> Done: {dest.stat().st_size:,} bytes")

# 1. Native Windows Piper binary
zip_path = PIPER_DIR / "piper_windows_amd64.zip"
download(
    "https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_windows_amd64.zip",
    zip_path,
)
if not (PIPER_DIR / "piper" / "piper.exe").exists():
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(PIPER_DIR)
    print("Extracted piper.exe successfully.")

# 2. Fast, clear English neural voice (en_US-lessac-medium)
voice_base = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium"
download(f"{voice_base}/en_US-lessac-medium.onnx", PIPER_DIR / "en_US-lessac-medium.onnx")
download(f"{voice_base}/en_US-lessac-medium.onnx.json", PIPER_DIR / "en_US-lessac-medium.onnx.json")

print("Piper ready at:", PIPER_DIR / "piper" / "piper.exe")
