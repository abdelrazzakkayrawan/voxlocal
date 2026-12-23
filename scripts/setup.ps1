<#
.SYNOPSIS
    One-command setup for voxlocal on Windows:
    1. Installs Python STT dependencies (faster-whisper, numpy)
    2. Downloads native Windows Piper TTS binary + English neural voice (en_US-lessac-medium)
    3. Optionally downloads & patches Arabic neural voice (ar_JO-kareem-medium) with -Arabic

.EXAMPLE
    .\scripts\setup.ps1
    .\scripts\setup.ps1 -Arabic
#>
param(
    [switch]$Arabic,
    [switch]$SkipPython
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PiperDir = Join-Path $RepoRoot "assets\piper"
New-Item -ItemType Directory -Force -Path $PiperDir | Out-Null

Write-Host "=== voxlocal Setup ===" -ForegroundColor Cyan

if (-not $SkipPython) {
    Write-Host "[1/3] Installing Python STT packages (faster-whisper, numpy)..." -ForegroundColor Yellow
    python -m pip install --upgrade faster-whisper numpy
}

$PiperExe = Join-Path $PiperDir "piper\piper.exe"
if (-not (Test-Path $PiperExe)) {
    Write-Host "[2/3] Downloading Windows Piper TTS binary..." -ForegroundColor Yellow
    $ZipUrl = "https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_windows_amd64.zip"
    $ZipPath = Join-Path $PiperDir "piper_windows_amd64.zip"
    Invoke-WebRequest -Uri $ZipUrl -OutFile $ZipPath
    Expand-Archive -Path $ZipPath -DestinationPath $PiperDir -Force
    Remove-Item $ZipPath -Force
} else {
    Write-Host "[2/3] Piper TTS binary already installed." -ForegroundColor Green
}

Write-Host "[3/3] Checking English Piper voice (en_US-lessac-medium)..." -ForegroundColor Yellow
$EnBase = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium"
foreach ($fn in @("en_US-lessac-medium.onnx", "en_US-lessac-medium.onnx.json")) {
    $dst = Join-Path $PiperDir $fn
    if (-not (Test-Path $dst)) {
        Write-Host "  Downloading $fn..."
        Invoke-WebRequest -Uri "$EnBase/$fn" -OutFile $dst
    }
}

if ($Arabic) {
    Write-Host "[+] Checking Arabic Piper voice (ar_JO-kareem-medium)..." -ForegroundColor Yellow
    $ArBase = "https://huggingface.co/rhasspy/piper-voices/resolve/main/ar/ar_JO/kareem/medium"
    foreach ($fn in @("ar_JO-kareem-medium.onnx", "ar_JO-kareem-medium.onnx.json")) {
        $dst = Join-Path $PiperDir $fn
        if (-not (Test-Path $dst)) {
            Write-Host "  Downloading $fn..."
            Invoke-WebRequest -Uri "$ArBase/$fn" -OutFile $dst
        }
    }
    # Patch multi-codepoint English diphthong keys that cause Windows piper.exe to reject ar_JO-kareem-medium
    $ArJson = Join-Path $PiperDir "ar_JO-kareem-medium.onnx.json"
    python -c "import json; p=r'$ArJson'; cfg=json.load(open(p, encoding='utf-8')); cfg['phoneme_id_map']={k:v for k,v in cfg['phoneme_id_map'].items() if len(k)==1}; json.dump(cfg, open(p,'w',encoding='utf-8'), ensure_ascii=False, indent=2); print('  Patched ar_JO-kareem-medium.onnx.json cleanly.')"
}

Write-Host "`nSetup complete! Next steps:" -ForegroundColor Green
Write-Host "  1. Start Ollama (ollama serve) and pull a model (e.g. ollama pull qwen3:8b)"
Write-Host "  2. Run: .\target\release\voxlocal.exe --chat --model qwen3:8b"
