<#
.SYNOPSIS
    One-command setup for voxlocal on Windows:
    1. Checks required prerequisites (Python 3.10+ and Ollama) with clear errors if missing
    2. Installs Python STT dependencies (faster-whisper, numpy)
    3. Downloads native Windows Piper TTS binary + English neural voice (en_US-lessac-medium)
    4. Optionally downloads & patches Arabic neural voice (ar_JO-kareem-medium) with -Arabic

.EXAMPLE
    .\scripts\setup.ps1
    .\scripts\setup.ps1 -Arabic
    .\scripts\setup.ps1 -SkipOllama
#>
param(
    [switch]$Arabic,
    [switch]$SkipPython,
    [switch]$SkipOllama
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PiperDir = Join-Path $RepoRoot "assets\piper"
New-Item -ItemType Directory -Force -Path $PiperDir | Out-Null

Write-Host "=== voxlocal Setup ===" -ForegroundColor Cyan

# --- Prerequisite checks (fail fast with clear, actionable errors) ---
$missing = @()

if (-not $SkipPython) {
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    $pyOk = $false
    if ($pyCmd) {
        try {
            $verOut = & python --version 2>&1
            if ($LASTEXITCODE -eq 0 -and "$verOut" -match 'Python 3\.') {
                $pyOk = $true
                Write-Host "[OK] Found $verOut" -ForegroundColor Green
            }
        } catch {
            $pyOk = $false
        }
    }
    if (-not $pyOk) {
        $missing += "Python 3.10+ is missing or not on PATH.`n    Install from https://www.python.org/downloads/ (check 'Add Python to PATH'), reopen PowerShell, then re-run .\scripts\setup.ps1"
    }
}

if (-not $SkipOllama) {
    $ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($ollamaCmd) {
        Write-Host "[OK] Found Ollama at $($ollamaCmd.Source)" -ForegroundColor Green
    } else {
        $missing += "Ollama is missing or not on PATH.`n    Install from https://ollama.com/download (or pass -SkipOllama if you use LM Studio / llama.cpp / vLLM instead)."
    }
}

if ($missing.Count -gt 0) {
    Write-Host "`n[ERROR] Missing prerequisites:" -ForegroundColor Red
    foreach ($m in $missing) {
        Write-Host "  - $m" -ForegroundColor Red
    }
    exit 1
}

if (-not $SkipPython) {
    Write-Host "[1/3] Installing Python STT packages (faster-whisper, numpy)..." -ForegroundColor Yellow
    python -m pip install --upgrade faster-whisper numpy
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] Failed to install faster-whisper/numpy via pip." -ForegroundColor Red
        exit 1
    }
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

# Check if Ollama daemon is currently running
if (-not $SkipOllama) {
    try {
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2
        Write-Host "[OK] Ollama server is running at http://127.0.0.1:11434" -ForegroundColor Green
    } catch {
        Write-Host "[NOTE] Ollama is installed but not currently running. Start the Ollama app or run 'ollama serve' before chatting." -ForegroundColor Yellow
    }
}

$ExeHint = if (Test-Path (Join-Path $RepoRoot "voxlocal.exe")) {
    ".\voxlocal.exe"
} else {
    ".\target\release\voxlocal.exe"
}

Write-Host "`nSetup complete! Next steps:" -ForegroundColor Green
Write-Host "  1. Pull a model if you haven't yet: ollama pull qwen3:8b"
Write-Host "  2. Run: $ExeHint --chat --lang en --model qwen3:8b"
