use std::collections::VecDeque;
use std::f32::consts::PI;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, SampleRate, StreamConfig as CpalStreamConfig};
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::HeapRb;
use serde::{Deserialize, Serialize};
use sonora::config::{
    EchoCanceller, GainController2, HighPassFilter, NoiseSuppression, NoiseSuppressionLevel,
};
use sonora::{AudioProcessing, Config as ApmConfig, StreamConfig as SonoraStreamConfig};
use voice_activity_detector::VoiceActivityDetector;

const ENGINE_RATE: u32 = 48_000;
const VAD_RATE: u32 = 16_000;
const PIPER_RATE: u32 = 22_050;
const FRAME_MS: usize = 10;
const ENGINE_FRAME_SAMPLES: usize = (ENGINE_RATE as usize * FRAME_MS) / 1000; // 480 samples
const VAD_FRAME_SAMPLES: usize = 512; // Silero VAD v5 @ 16kHz = 32ms

#[cfg(windows)]
const DEFAULT_PYTHON: &str = "python";
#[cfg(not(windows))]
const DEFAULT_PYTHON: &str = "python3";

fn default_piper_bin() -> PathBuf {
    let mut p = PathBuf::from("assets").join("piper").join("piper");
    if cfg!(windows) {
        p.push("piper.exe");
    } else {
        p.push("piper");
    }
    p
}

fn default_en_piper_model() -> PathBuf {
    PathBuf::from("assets")
        .join("piper")
        .join("en_US-lessac-medium.onnx")
}

fn default_ar_piper_model() -> PathBuf {
    PathBuf::from("assets")
        .join("piper")
        .join("ar_JO-kareem-medium.onnx")
}

#[derive(Parser, Debug)]
#[command(
    name = "voxlocal",
    about = "Native Rust Full-Duplex Local Voice Engine (WebRTC AEC3 + Silero VAD + Instant Barge-In + Ollama)"
)]
struct Cli {
    /// Run full live voice conversation with local Ollama (default if --test-aec/--freefall is not set)
    #[arg(long)]
    chat: bool,

    /// Run full-duplex voice bridge for Freefall (local desktop mouse/keyboard agent)
    #[arg(long)]
    freefall: bool,

    /// Enable real mouse/keyboard control in --freefall mode (default is safe --dry-run; requires wake word by default unless --no-wake-word is passed)
    #[arg(long)]
    freefall_live: bool,

    /// Skip Freefall confirmation prompts in --freefall-live mode (WARNING: executes sending, deleting, or other risky actions without asking)
    #[arg(long)]
    freefall_no_confirm: bool,

    /// Max turns per Freefall voice command
    #[arg(long, default_value_t = 8)]
    freefall_max_turns: u32,

    /// Path to Freefall's bundled Python executable (env: VOXLOCAL_FREEFALL_PYTHON)
    #[arg(
        long,
        env = "VOXLOCAL_FREEFALL_PYTHON",
        default_value = r"C:\Program Files\Freefall\brain\python\python.exe"
    )]
    freefall_python: PathBuf,

    /// Optional path to Freefall config.toml (env: VOXLOCAL_FREEFALL_CONFIG; defaults to %USERPROFILE%\.config\freefall\config.toml)
    #[arg(long, env = "VOXLOCAL_FREEFALL_CONFIG")]
    freefall_config: Option<PathBuf>,

    /// Require a wake word ('فري فول' / 'حاسوب' / 'freefall') in --freefall dry-run mode (already ON by default in --freefall-live)
    #[arg(long)]
    wake_word: bool,

    /// Disable the default wake-word requirement in --freefall-live mode (any spoken utterance runs as a live task; stop commands never require a wake word)
    #[arg(long, conflicts_with = "wake_word")]
    no_wake_word: bool,

    /// Sonora noise suppression level: low, moderate, high
    #[arg(long, default_value = "moderate")]
    ns: String,

    /// Run Stage 1 AEC3 + Barge-In acoustic test mode using a WAV file
    #[arg(long)]
    test_aec: bool,

    /// Path to a 48kHz WAV file for --test-aec mode
    #[arg(long)]
    wav: Option<PathBuf>,

    /// LLM model name for --chat mode (Ollama, LM Studio, llama.cpp, vLLM)
    #[arg(long, default_value = "qwen3-vl:4b-instruct")]
    model: String,

    /// LLM base URL (use http://127.0.0.1:11434 for Ollama, or any .../v1 URL for LM Studio / llama.cpp / vLLM)
    #[arg(long, alias = "base-url", default_value = "http://127.0.0.1:11434")]
    ollama_url: String,

    /// Optional API key for OpenAI-compatible servers (or set OPENAI_API_KEY env var)
    #[arg(long, default_value = "")]
    api_key: String,

    /// Whisper model size for faster-whisper CUDA STT (tiny, base, small, large-v3)
    #[arg(long, default_value = "small")]
    whisper_model: String,

    /// Language code for Whisper STT (e.g. en, ar, auto)
    #[arg(long, default_value = "en")]
    lang: String,

    /// Python executable used to run the local faster-whisper STT worker
    #[arg(long, default_value = DEFAULT_PYTHON)]
    python: String,

    /// Path to Piper TTS binary (falls back to 'piper' on PATH if default path is missing)
    #[arg(long, default_value_os_t = default_piper_bin())]
    piper_bin: PathBuf,

    /// Path to Piper ONNX voice model
    #[arg(long, default_value_os_t = default_en_piper_model())]
    piper_model: PathBuf,

    /// VAD speech probability threshold to trigger barge-in (0.0 - 1.0)
    #[arg(long, default_value_t = 0.40)]
    vad_threshold: f32,

    /// Consecutive 32ms VAD speech chunks required before firing barge-in (default 2 = ~64ms)
    #[arg(long, default_value_t = 2)]
    barge_chunks: usize,

    /// Silence duration in ms after speech before sending utterance to Ollama
    #[arg(long, default_value_t = 900)]
    silence_ms: u64,

    /// Speaker output gain (0.1 - 1.0)
    #[arg(long, default_value_t = 0.75)]
    gain: f32,

    /// Duration in seconds for --test-aec (0 = until Ctrl+C)
    #[arg(long, default_value_t = 25)]
    seconds: u64,

    /// Disable AEC3/NS/AGC2 in --test-aec mode to compare raw speaker echo vs AEC3
    #[arg(long)]
    no_aec: bool,

    /// List available audio input/output devices and exit
    #[arg(long)]
    list_devices: bool,
}

#[derive(Serialize, Clone)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Serialize)]
struct OllamaChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    stream: bool,
    think: bool,
}

#[derive(Deserialize)]
struct OllamaChunk {
    message: Option<OllamaChunkMsg>,
    done: Option<bool>,
}

#[derive(Deserialize)]
struct OllamaChunkMsg {
    content: Option<String>,
}

#[derive(Serialize)]
struct OpenAiChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    stream: bool,
}

#[derive(Deserialize)]
struct OpenAiStreamChunk {
    choices: Option<Vec<OpenAiChoice>>,
}

#[derive(Deserialize)]
struct OpenAiChoice {
    delta: Option<OpenAiDelta>,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct OpenAiDelta {
    content: Option<String>,
}

#[derive(Deserialize)]
struct SttResponse {
    text: Option<String>,
    ms: Option<u64>,
    #[allow(dead_code)]
    lang: Option<String>,
}

fn load_wav_48k_mono(path: &PathBuf) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)
        .with_context(|| format!("Failed to open WAV file: {}", path.display()))?;
    let spec = reader.spec();
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => {
            let max_val = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.unwrap_or(0) as f32 / max_val)
                .collect()
        }
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.unwrap_or(0.0)).collect(),
    };
    let ch = spec.channels as usize;
    let mono: Vec<f32> = if ch <= 1 {
        raw
    } else {
        raw.chunks_exact(ch)
            .map(|c| c.iter().sum::<f32>() / ch as f32)
            .collect()
    };
    if spec.sample_rate == ENGINE_RATE {
        Ok(mono)
    } else {
        Ok(resample_linear(&mono, spec.sample_rate, ENGINE_RATE))
    }
}

fn resample_linear(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if src_rate == dst_rate || input.is_empty() {
        return input.to_vec();
    }
    let ratio = src_rate as f64 / dst_rate as f64;
    let out_len = ((input.len() as f64) / ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let a = input[idx];
        let b = input.get(idx + 1).copied().unwrap_or(a);
        out.push(a + (b - a) * frac);
    }
    out
}

fn generate_fallback_signal(seconds: usize) -> Vec<f32> {
    let n = ENGINE_RATE as usize * seconds;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / ENGINE_RATE as f32;
        let env = (0.5 + 0.5 * (2.0 * PI * 3.2 * t).sin()) * 0.45;
        let f1 = (2.0 * PI * (180.0 + 40.0 * (2.0 * PI * 1.1 * t).sin()) * t).sin();
        let f2 = 0.5 * (2.0 * PI * 620.0 * t).sin();
        let f3 = 0.25 * (2.0 * PI * 1450.0 * t).sin();
        out.push((f1 + f2 + f3) * env * 0.35);
    }
    out
}

fn rms_db(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -90.0;
    }
    let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
    let rms = (sum_sq / samples.len() as f32).sqrt();
    if rms < 1e-6 {
        -90.0
    } else {
        20.0 * rms.log10()
    }
}

fn downsample_48k_to_16k(frame_48k: &[f32], out_16k: &mut Vec<f32>) {
    for chunk in frame_48k.chunks_exact(3) {
        out_16k.push((chunk[0] + chunk[1] + chunk[2]) / 3.0);
    }
}

/// Normalize text for command matching: lowercase, fold Arabic Alef variants (أ/إ/آ/ٱ -> ا),
/// strip Arabic diacritics and tatweel, and treat punctuation as word separators.
fn normalize_command_word(word: &str) -> String {
    let mut out = String::with_capacity(word.len());
    for c in word.chars() {
        // Strip Arabic diacritics (harakat), superscript Alef, and tatweel
        if matches!(c, '\u{064B}'..='\u{065F}' | '\u{0670}' | '\u{0640}') {
            continue;
        }
        let mapped = match c {
            'أ' | 'إ' | 'آ' | 'ٱ' => 'ا',
            _ => c,
        };
        if mapped.is_alphanumeric() {
            for lc in mapped.to_lowercase() {
                out.push(lc);
            }
        }
    }
    out
}

/// Split original text into normalized tokens while keeping each token's original byte end offset.
fn tokenize_with_spans(text: &str) -> Vec<(String, usize)> {
    let mut tokens = Vec::new();
    let mut cur_start: Option<usize> = None;

    for (idx, ch) in text.char_indices() {
        let is_word_char =
            ch.is_alphanumeric() || matches!(ch, '\u{064B}'..='\u{065F}' | '\u{0670}' | '\u{0640}');
        if is_word_char {
            if cur_start.is_none() {
                cur_start = Some(idx);
            }
        } else if let Some(start) = cur_start.take() {
            let norm = normalize_command_word(&text[start..idx]);
            if !norm.is_empty() {
                tokens.push((norm, idx));
            }
        }
    }
    if let Some(start) = cur_start {
        let norm = normalize_command_word(&text[start..]);
        if !norm.is_empty() {
            tokens.push((norm, text.len()));
        }
    }
    tokens
}

/// Strip an optional leading wake word (normalized for case, punctuation, and Arabic variants).
/// Returns `(remaining_text, had_wake_word)`.
fn strip_wake_word(text: &str) -> (String, bool) {
    let trimmed = text.trim();
    let tokens = tokenize_with_spans(trimmed);
    if tokens.is_empty() {
        return (String::new(), false);
    }

    const WAKE_PHRASES: &[&[&str]] = &[
        &["فري", "فول"],
        &["فري", "فال"],
        &["يا", "حاسوب"],
        &["يا", "كمبيوتر"],
        &["يا", "مساعد"],
        &["free", "fall"],
        &["فريفول"],
        &["حاسوب"],
        &["كمبيوتر"],
        &["freefall"],
    ];

    for phrase in WAKE_PHRASES {
        if tokens.len() >= phrase.len()
            && phrase
                .iter()
                .enumerate()
                .all(|(i, w)| tokens[i].0 == *w)
        {
            let end_byte = tokens[phrase.len() - 1].1;
            let rest = trimmed[end_byte..]
                .trim_start_matches(|c: char| !c.is_alphanumeric())
                .trim();
            return (rest.to_string(), true);
        }
    }

    (trimmed.to_string(), false)
}

/// Returns true only when the utterance (after optional wake-word stripping) consists exclusively
/// of stop words/phrases plus allowed conversational fillers, with at least one stop word/phrase.
/// Normal tasks such as "stop the music in Spotify" return false.
fn is_stop_command(text: &str) -> bool {
    let tokens: Vec<String> = tokenize_with_spans(text).into_iter().map(|(t, _)| t).collect();
    if tokens.is_empty() {
        return false;
    }

    const STOP_PHRASES: &[&[&str]] = &[
        &["وقف", "التنفيذ"],
        &["اوقف", "التنفيذ"],
        &["توقف", "عن", "التنفيذ"],
        &["الغاء", "التنفيذ"],
        &["الغي", "التنفيذ"],
        &["الغاء", "الامر"],
        &["الغي", "الامر"],
        &["الغاء", "المهمة"],
        &["الغاء", "المهمه"],
        &["الغي", "المهمة"],
        &["الغي", "المهمه"],
        &["stop", "running"],
        &["stop", "execution"],
        &["stop", "everything"],
        &["stop", "that"],
        &["stop", "this"],
        &["cancel", "that"],
        &["cancel", "this"],
        &["cancel", "task"],
        &["cancel", "execution"],
        &["abort", "task"],
        &["abort", "execution"],
    ];

    const STOP_WORDS: &[&str] = &[
        "stop", "cancel", "abort", "quit", "halt",
        "توقف", "توقفي", "قف", "وقف", "وقفي", "اوقف", "اوقفي",
        "الغاء", "الغي", "الغى", "خروج",
    ];

    const FILLER_PHRASES: &[&[&str]] = &[
        &["لو", "سمحت"],
        &["لو", "سمحتي"],
        &["من", "فضلك"],
        &["right", "now"],
    ];

    const FILLER_WORDS: &[&str] = &[
        "it", "now", "please", "pls", "hey", "just", "ok", "okay",
        "يا", "زلمة", "زلمه", "خلص", "هلق", "هلا", "الان", "رجاء", "رجاءا", "فورا",
    ];

    let mut i = 0;
    let mut has_stop = false;

    while i < tokens.len() {
        if let Some(phrase) = STOP_PHRASES.iter().find(|p| {
            i + p.len() <= tokens.len()
                && p.iter().enumerate().all(|(k, w)| tokens[i + k] == *w)
        }) {
            has_stop = true;
            i += phrase.len();
            continue;
        }
        if STOP_WORDS.contains(&tokens[i].as_str()) {
            has_stop = true;
            i += 1;
            continue;
        }
        if let Some(phrase) = FILLER_PHRASES.iter().find(|p| {
            i + p.len() <= tokens.len()
                && p.iter().enumerate().all(|(k, w)| tokens[i + k] == *w)
        }) {
            i += phrase.len();
            continue;
        }
        if FILLER_WORDS.contains(&tokens[i].as_str()) {
            i += 1;
            continue;
        }
        return false;
    }

    has_stop
}

fn kill_active_freefall(slot: &Arc<Mutex<Option<Child>>>, running: &Arc<AtomicBool>) {
    if let Ok(mut guard) = slot.lock() {
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    running.store(false, Ordering::Release);
}

fn clean_for_tts(s: &str) -> String {
    let mut normalized = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '*' | '#' | '`' | '_' | '~' => {}
            '’' | '‘' => normalized.push('\''),
            '“' | '”' => normalized.push('"'),
            '—' | '–' => normalized.push_str(", "),
            _ => normalized.push(c),
        }
    }
    normalized.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Extract the next speakable sentence/clause from a streaming LLM buffer
fn pop_ready_sentence(buf: &mut String, flush: bool) -> Option<String> {
    if buf.trim().is_empty() {
        return None;
    }
    if flush {
        let s = clean_for_tts(buf);
        buf.clear();
        return if s.is_empty() { None } else { Some(s) };
    }
    loop {
        let split_at = {
            let bytes = buf.as_bytes();
            let mut found = None;
            for (i, ch) in buf.char_indices() {
                let end = i + ch.len_utf8();
                let is_hard = matches!(ch, '.' | '!' | '?' | '؟' | '\n');
                let is_soft = matches!(ch, ',' | ';' | ':' | '،') && end >= 45;
                if is_hard || is_soft {
                    // Avoid splitting decimal numbers like "3.5"
                    if ch == '.' && end < bytes.len() && bytes[end].is_ascii_digit() {
                        continue;
                    }
                    found = Some(end);
                    break;
                }
            }
            found
        };
        let Some(end) = split_at else {
            return None;
        };
        let piece: String = buf.drain(..end).collect();
        let cleaned = clean_for_tts(&piece);
        if !cleaned.is_empty() {
            return Some(cleaned);
        }
    }
}

/// Persistent warm Piper TTS process (~60ms TTFA instead of ~1.9s cold start!).
/// A dedicated pump thread streams raw 22050Hz i16 PCM straight into the 48kHz speaker ring buffer.
/// On barge-in, `reset_for_new_turn()` kills the old process and spawns a fresh warm one cleanly.
struct PersistentPiper {
    bin: PathBuf,
    model: PathBuf,
    out_rate: u32,
    pb_prod: Arc<Mutex<ringbuf::CachingProd<Arc<ringbuf::SharedRb<ringbuf::storage::Heap<f32>>>>>>,
    abort_playback: Arc<AtomicBool>,
    turn_epoch: Arc<AtomicU64>,
    child: Option<Child>,
    stdin: Option<std::process::ChildStdin>,
    pump_epoch: Arc<AtomicU64>,
    first_chunk_t0: Arc<Mutex<Option<(Instant, u64, u128)>>>,
    is_clean: bool,
}

impl PersistentPiper {
    fn new(
        bin: PathBuf,
        model: PathBuf,
        out_rate: u32,
        pb_prod: Arc<Mutex<ringbuf::CachingProd<Arc<ringbuf::SharedRb<ringbuf::storage::Heap<f32>>>>>>,
        abort_playback: Arc<AtomicBool>,
        turn_epoch: Arc<AtomicU64>,
    ) -> Result<Self> {
        let mut p = Self {
            bin,
            model,
            out_rate,
            pb_prod,
            abort_playback,
            turn_epoch,
            child: None,
            stdin: None,
            pump_epoch: Arc::new(AtomicU64::new(0)),
            first_chunk_t0: Arc::new(Mutex::new(None)),
            is_clean: false,
        };
        p.respawn(0)?;
        Ok(p)
    }

    fn respawn(&mut self, epoch: u64) -> Result<()> {
        self.stdin.take();
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }

        let mut child = Command::new(&self.bin)
            .arg("--model")
            .arg(&self.model)
            .arg("--output_raw")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("Failed to spawn piper at {}", self.bin.display()))?;

        let stdin = child.stdin.take().context("No stdin on piper")?;
        let mut stdout = child.stdout.take().context("No stdout on piper")?;

        // Give each spawned Piper process its own isolated epoch handle so dying threads
        // can never leak bytes into a newly spawned turn.
        let local_pump_epoch = Arc::new(AtomicU64::new(epoch));
        self.pump_epoch = Arc::clone(&local_pump_epoch);
        let pb_prod = Arc::clone(&self.pb_prod);
        let turn_epoch = Arc::clone(&self.turn_epoch);
        let first_chunk_t0 = Arc::clone(&self.first_chunk_t0);
        let out_rate = self.out_rate;

        std::thread::spawn(move || {
            let mut buf = [0u8; 2048]; // 1024 i16 samples @ 22.05kHz (~46ms)
            let mut leftover: Option<u8> = None;
            loop {
                let n = match stdout.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => n,
                };
                let cur_turn = turn_epoch.load(Ordering::Acquire);
                let my_turn = local_pump_epoch.load(Ordering::Acquire);
                if my_turn == 0 || cur_turn != my_turn {
                    // Stale/interrupted audio — discard immediately
                    continue;
                }

                // Log first-audio TTFA timing once per turn
                if let Ok(mut guard) = first_chunk_t0.lock() {
                    if let Some((t_eou, stt_ms, llm_ttft_ms)) = guard.take() {
                        let ttfa_ms = t_eou.elapsed().as_millis();
                        println!(
                            "\n  >> [TIMING] STT={stt_ms}ms | LLM_TTFT={llm_ttft_ms}ms | TOTAL_TTFA={ttfa_ms}ms (first audio on speakers!)"
                        );
                    }
                }

                let mut bytes = Vec::with_capacity(n + 1);
                if let Some(b) = leftover.take() {
                    bytes.push(b);
                }
                bytes.extend_from_slice(&buf[..n]);
                if bytes.len() % 2 == 1 {
                    leftover = bytes.pop();
                }

                let pcm_22k: Vec<f32> = bytes
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                    .collect();
                let pcm_out = resample_linear(&pcm_22k, PIPER_RATE, out_rate);

                let mut offset = 0;
                while offset < pcm_out.len() {
                    if turn_epoch.load(Ordering::Acquire) != my_turn {
                        break;
                    }
                    let pushed = {
                        let mut prod = pb_prod.lock().unwrap();
                        prod.push_slice(&pcm_out[offset..])
                    };
                    offset += pushed;
                    if offset < pcm_out.len() {
                        std::thread::sleep(Duration::from_millis(8));
                    }
                }
            }
        });

        self.child = Some(child);
        self.stdin = Some(stdin);
        self.is_clean = true;
        Ok(())
    }

    /// Kill any interrupted Piper immediately and pre-spawn a clean warm process while the user is speaking.
    fn prewarm_clean(&mut self) -> Result<()> {
        if !self.is_clean || self.child.is_none() {
            self.respawn(0)?;
        }
        Ok(())
    }

    fn begin_turn(&mut self, epoch: u64, t_eou: Instant, stt_ms: u64, llm_ttft_ms: u128, interrupted_prev: bool) -> Result<()> {
        if (interrupted_prev && !self.is_clean) || self.child.is_none() {
            self.respawn(epoch)?;
        } else {
            self.pump_epoch.store(epoch, Ordering::Release);
        }
        // Clear abort_playback BEFORE sending any new text to Piper so the output callback
        // can never race and drain the first chunks of the new turn!
        if self.abort_playback.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(15));
            self.abort_playback.store(false, Ordering::Release);
        }
        if let Ok(mut g) = self.first_chunk_t0.lock() {
            *g = Some((t_eou, stt_ms, llm_ttft_ms));
        }
        Ok(())
    }

    fn speak_sentence(&mut self, text: &str) -> Result<()> {
        if let Some(ref mut stdin) = self.stdin {
            self.is_clean = false;
            writeln!(stdin, "{text}")?;
            stdin.flush()?;
        }
        Ok(())
    }
}

impl Drop for PersistentPiper {
    fn drop(&mut self) {
        self.stdin.take();
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
        }
    }
}

struct PersistentStt {
    child: Child,
    stdin: std::process::ChildStdin,
    stdout: BufReader<std::process::ChildStdout>,
}

fn resolve_asset_path(path: &PathBuf) -> PathBuf {
    if path.is_absolute() || path.exists() {
        return path.clone();
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join(path);
            if candidate.exists() {
                return candidate;
            }
        }
    }
    path.clone()
}

fn find_on_path(bin: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn resolve_piper_bin(cli_path: &PathBuf) -> PathBuf {
    let resolved = resolve_asset_path(cli_path);
    if resolved.is_file() {
        return resolved;
    }
    let is_default = *cli_path == default_piper_bin();
    let is_bare_name = cli_path.components().count() == 1;
    if is_default || is_bare_name {
        let name = if is_bare_name {
            cli_path.to_string_lossy().into_owned()
        } else {
            "piper".to_string()
        };
        if let Some(found) = find_on_path(&name) {
            return found;
        }
        #[cfg(windows)]
        if !name.ends_with(".exe") {
            if let Some(found) = find_on_path(&format!("{name}.exe")) {
                return found;
            }
        }
        if is_default {
            return PathBuf::from("piper");
        }
    }
    resolved
}

#[inline]
fn f32_to_i16(s: f32) -> i16 {
    (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16
}

#[inline]
fn f32_to_u16(s: f32) -> u16 {
    (((s.clamp(-1.0, 1.0) + 1.0) * 0.5) * u16::MAX as f32).round() as u16
}

#[inline]
fn i16_to_f32(s: i16) -> f32 {
    s as f32 / 32768.0
}

#[inline]
fn u16_to_f32(s: u16) -> f32 {
    (s as f32 / 32768.0) - 1.0
}

#[allow(clippy::too_many_arguments)]
fn write_output_frames<T, C, P, F>(
    data: &mut [T],
    out_channels: usize,
    gain: f32,
    abort_out: &AtomicBool,
    playing_out: &AtomicBool,
    pb_cons: &mut C,
    ref_prod: &mut P,
    silence: T,
    convert: F,
) where
    T: Copy,
    C: Consumer<Item = f32>,
    P: Producer<Item = f32>,
    F: Fn(f32) -> T,
{
    if abort_out.load(Ordering::Acquire) {
        // Drain stale audio ONCE at callback start and output silence immediately!
        while pb_cons.try_pop().is_some() {}
        for frame in data.chunks_mut(out_channels) {
            for ch in frame.iter_mut() {
                *ch = silence;
            }
            let _ = ref_prod.try_push(0.0);
        }
        playing_out.store(false, Ordering::Release);
        return;
    }
    let mut any_non_zero = false;
    for frame in data.chunks_mut(out_channels) {
        let s = if let Some(v) = pb_cons.try_pop() {
            any_non_zero = true;
            v * gain
        } else {
            0.0
        };
        let sample_out = convert(s);
        for ch in frame.iter_mut() {
            *ch = sample_out;
        }
        let _ = ref_prod.try_push(s);
    }
    playing_out.store(any_non_zero, Ordering::Release);
}

fn read_input_frames<T, P, F>(data: &[T], in_channels: usize, cap_prod: &mut P, convert: F)
where
    T: Copy,
    P: Producer<Item = f32>,
    F: Fn(T) -> f32,
{
    for frame in data.chunks(in_channels) {
        let mono = frame.iter().map(|&v| convert(v)).sum::<f32>() / in_channels as f32;
        let _ = cap_prod.try_push(mono);
    }
}

impl PersistentStt {
    fn spawn(python_bin: &str, whisper_model: &str, lang: &str) -> Result<Self> {
        let script = resolve_asset_path(&PathBuf::from("scripts").join("stt_worker.py"));
        let mut child = Command::new(python_bin)
            .arg("-u")
            .arg(&script)
            .arg(whisper_model)
            .arg(lang)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| {
                format!(
                    "Failed to spawn Python STT worker '{}' at {} (is Python installed and on PATH? Pass --python <BIN> or run setup)",
                    python_bin,
                    script.display()
                )
            })?;

        let stdin = child.stdin.take().context("No stdin on STT worker")?;
        let mut stdout = BufReader::new(child.stdout.take().context("No stdout on STT worker")?);

        let mut ready_line = String::new();
        stdout.read_line(&mut ready_line)?;
        println!("  STT     : {}", ready_line.trim());

        Ok(Self {
            child,
            stdin,
            stdout,
        })
    }

    fn transcribe(&mut self, samples_16k: &[f32]) -> Result<(String, u64)> {
        let nbytes = (samples_16k.len() * 4) as u32;
        self.stdin.write_all(&nbytes.to_le_bytes())?;
        let byte_slice: &[u8] = unsafe {
            std::slice::from_raw_parts(samples_16k.as_ptr() as *const u8, samples_16k.len() * 4)
        };
        self.stdin.write_all(byte_slice)?;
        self.stdin.flush()?;

        let mut line = String::new();
        self.stdout.read_line(&mut line)?;
        let resp: SttResponse = serde_json::from_str(&line)
            .with_context(|| format!("Invalid JSON from STT worker: {line}"))?;
        Ok((resp.text.unwrap_or_default(), resp.ms.unwrap_or(0)))
    }
}

impl Drop for PersistentStt {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let host = cpal::default_host();

    if cli.list_devices {
        println!("=== Output Devices ===");
        if let Ok(devs) = host.output_devices() {
            for d in devs {
                println!("  OUT: {:?}", d.name().unwrap_or_default());
            }
        }
        println!("=== Input Devices ===");
        if let Ok(devs) = host.input_devices() {
            for d in devs {
                println!("  IN : {:?}", d.name().unwrap_or_default());
            }
        }
        return Ok(());
    }

    let test_aec_mode = cli.test_aec || (!cli.chat && !cli.freefall && cli.wav.is_some());
    let freefall_mode = cli.freefall;
    let is_arabic = cli.lang.eq_ignore_ascii_case("ar");

    // Auto-select Arabic Piper voice when --lang ar and default English model wasn't overridden
    let default_en_piper = default_en_piper_model();
    let default_ar_piper = resolve_asset_path(&default_ar_piper_model());
    let piper_bin_path = resolve_piper_bin(&cli.piper_bin);
    let piper_model_path = if is_arabic
        && cli.piper_model == default_en_piper
        && default_ar_piper.exists()
    {
        default_ar_piper
    } else {
        resolve_asset_path(&cli.piper_model)
    };

    let ns_level = match cli.ns.to_lowercase().as_str() {
        "low" => NoiseSuppressionLevel::Low,
        "high" => NoiseSuppressionLevel::High,
        _ => NoiseSuppressionLevel::Moderate,
    };

    let out_dev = host
        .default_output_device()
        .context("No default output audio device found")?;
    let in_dev = host
        .default_input_device()
        .context("No default input audio device found")?;

    let out_def = out_dev.default_output_config()?;
    let in_def = in_dev.default_input_config()?;

    let out_rate = out_def.sample_rate().0;
    let out_channels = out_def.channels() as usize;
    let in_rate = in_def.sample_rate().0;
    let in_channels = in_def.channels() as usize;

    println!("================================================================");
    println!(
        "  voxlocal — Native Rust Full-Duplex Voice Engine ({})",
        if test_aec_mode {
            "AEC3 TEST"
        } else if freefall_mode {
            if cli.freefall_live {
                "FREEFALL LIVE AGENT"
            } else {
                "FREEFALL DRY-RUN AGENT"
            }
        } else {
            "LIVE OLLAMA CHAT"
        }
    );
    println!("================================================================");
    println!(
        "  Speaker : {} ({} Hz, {} ch)",
        out_dev.name().unwrap_or_default(),
        out_rate,
        out_channels
    );
    println!(
        "  Mic     : {} ({} Hz, {} ch)",
        in_dev.name().unwrap_or_default(),
        in_rate,
        in_channels
    );

    // Lock-free SPSC ring buffers
    let (pb_prod, mut pb_cons) = HeapRb::<f32>::new(out_rate as usize * 30).split();
    let pb_prod = Arc::new(Mutex::new(pb_prod));
    let (mut ref_prod, mut ref_cons) = HeapRb::<f32>::new(ENGINE_RATE as usize * 2).split();
    let (mut cap_prod, mut cap_cons) = HeapRb::<f32>::new(in_rate as usize * 2).split();

    let abort_playback = Arc::new(AtomicBool::new(false));
    let is_playing = Arc::new(AtomicBool::new(false));
    let turn_epoch = Arc::new(AtomicU64::new(1));

    let abort_out = Arc::clone(&abort_playback);
    let playing_out = Arc::clone(&is_playing);
    let gain = cli.gain.clamp(0.05, 1.0);

    let out_cfg = CpalStreamConfig {
        channels: out_def.channels(),
        sample_rate: SampleRate(out_rate),
        buffer_size: cpal::BufferSize::Default,
    };

    let out_stream = match out_def.sample_format() {
        SampleFormat::F32 => out_dev.build_output_stream(
            &out_cfg,
            move |data: &mut [f32], _| {
                write_output_frames(
                    data,
                    out_channels,
                    gain,
                    &abort_out,
                    &playing_out,
                    &mut pb_cons,
                    &mut ref_prod,
                    0.0,
                    |s| s,
                );
            },
            |err| eprintln!("[speaker stream err] {err}"),
            None,
        )?,
        SampleFormat::I16 => out_dev.build_output_stream(
            &out_cfg,
            move |data: &mut [i16], _| {
                write_output_frames(
                    data,
                    out_channels,
                    gain,
                    &abort_out,
                    &playing_out,
                    &mut pb_cons,
                    &mut ref_prod,
                    0,
                    f32_to_i16,
                );
            },
            |err| eprintln!("[speaker stream err] {err}"),
            None,
        )?,
        SampleFormat::U16 => out_dev.build_output_stream(
            &out_cfg,
            move |data: &mut [u16], _| {
                write_output_frames(
                    data,
                    out_channels,
                    gain,
                    &abort_out,
                    &playing_out,
                    &mut pb_cons,
                    &mut ref_prod,
                    32768,
                    f32_to_u16,
                );
            },
            |err| eprintln!("[speaker stream err] {err}"),
            None,
        )?,
        other => anyhow::bail!("Unsupported output sample format: {other:?}"),
    };

    let in_cfg = CpalStreamConfig {
        channels: in_def.channels(),
        sample_rate: SampleRate(in_rate),
        buffer_size: cpal::BufferSize::Default,
    };

    let in_stream = match in_def.sample_format() {
        SampleFormat::F32 => in_dev.build_input_stream(
            &in_cfg,
            move |data: &[f32], _| {
                read_input_frames(data, in_channels, &mut cap_prod, |v| v);
            },
            |err| eprintln!("[mic stream err] {err}"),
            None,
        )?,
        SampleFormat::I16 => in_dev.build_input_stream(
            &in_cfg,
            move |data: &[i16], _| {
                read_input_frames(data, in_channels, &mut cap_prod, i16_to_f32);
            },
            |err| eprintln!("[mic stream err] {err}"),
            None,
        )?,
        SampleFormat::U16 => in_dev.build_input_stream(
            &in_cfg,
            move |data: &[u16], _| {
                read_input_frames(data, in_channels, &mut cap_prod, u16_to_f32);
            },
            |err| eprintln!("[mic stream err] {err}"),
            None,
        )?,
        other => anyhow::bail!("Unsupported input sample format: {other:?}"),
    };

    // Sonora WebRTC AEC3 + HPF + NS + AGC2 @ 48kHz mono
    let apm_stream_cfg = SonoraStreamConfig::new(ENGINE_RATE, 1);
    let apm_cfg = ApmConfig {
        echo_canceller: Some(EchoCanceller::default()),
        high_pass_filter: Some(HighPassFilter::default()),
        noise_suppression: Some(NoiseSuppression {
            level: ns_level,
            ..Default::default()
        }),
        gain_controller2: Some(GainController2::default()),
        ..Default::default()
    };
    let mut apm = AudioProcessing::builder()
        .config(apm_cfg)
        .capture_config(apm_stream_cfg)
        .render_config(apm_stream_cfg)
        .build();

    let mut vad = VoiceActivityDetector::builder()
        .sample_rate(VAD_RATE)
        .chunk_size(VAD_FRAME_SAMPLES)
        .build()
        .context("Failed to initialize Silero VAD v5")?;

    if test_aec_mode {
        out_stream.play()?;
        in_stream.play()?;
        return run_test_aec_mode(
            &cli,
            out_rate,
            in_rate,
            pb_prod,
            ref_cons,
            cap_cons,
            abort_playback,
            is_playing,
            turn_epoch,
            apm,
            vad,
        );
    }

    let base_trimmed = cli.ollama_url.trim_end_matches('/').to_string();
    let is_openai_compat = base_trimmed.ends_with("/v1");
    let resolved_api_key = if !cli.api_key.is_empty() {
        cli.api_key.clone()
    } else {
        std::env::var("OPENAI_API_KEY").unwrap_or_default()
    };

    // Safe default: --freefall-live requires a wake word unless explicitly opted out via --no-wake-word.
    // Dry-run stays unchanged (no wake word unless --wake-word is passed).
    let ff_wake = if cli.freefall_live {
        !cli.no_wake_word
    } else {
        cli.wake_word
    };

    // === LIVE LLM CHAT / FREEFALL AGENT MODE ===
    if freefall_mode {
        if !cli.freefall_python.exists() {
            anyhow::bail!(
                "Freefall Python executable not found at '{}'.\nPass --freefall-python <PATH> or set the VOXLOCAL_FREEFALL_PYTHON environment variable.",
                cli.freefall_python.display()
            );
        }
        println!(
            "  Agent   : Freefall ({}, wake_word={})",
            if cli.freefall_live {
                if cli.freefall_no_confirm {
                    "LIVE + NO-CONFIRM"
                } else {
                    "LIVE"
                }
            } else {
                "DRY-RUN (safe preview; add --freefall-live for real mouse/keyboard)"
            },
            ff_wake
        );
        println!("  Freefall: {}", cli.freefall_python.display());
    } else if is_openai_compat {
        println!(
            "  LLM     : {} (OpenAI-compatible /v1/chat/completions, model: {})",
            base_trimmed, cli.model
        );
    } else {
        println!("  Ollama  : {} (model: {})", base_trimmed, cli.model);
        // Pre-load the Ollama model into VRAM in the background while Piper & Whisper start
        let warm_url = format!("{base_trimmed}/api/chat");
        let warm_model = cli.model.clone();
        std::thread::spawn(move || {
            let body = serde_json::json!({
                "model": warm_model,
                "messages": [],
                "keep_alive": "10m"
            });
            let _ = ureq::post(&warm_url)
                .header("Content-Type", "application/json")
                .send(body.to_string());
        });
    }
    println!(
        "  Audio   : WebRTC AEC3 + NS({}) + HPF + AGC2 @ 48kHz | Lang={}",
        cli.ns, cli.lang
    );
    println!(
        "  TTS     : {} ({})",
        piper_bin_path.display(),
        piper_model_path.display()
    );
    println!("  Warming up persistent Piper TTS...");
    let mut piper = PersistentPiper::new(
        piper_bin_path,
        piper_model_path.clone(),
        out_rate,
        Arc::clone(&pb_prod),
        Arc::clone(&abort_playback),
        Arc::clone(&turn_epoch),
    )?;
    println!("  Loading warm CUDA faster-whisper ({})...", cli.whisper_model);
    let mut stt = PersistentStt::spawn(&cli.python, &cli.whisper_model, &cli.lang)?;

    enum PipelineEvent {
        PrewarmPiper,
        SpeakStatus(u64, String),
        Utterance(u64, Vec<f32>, Instant),
    }

    // Channel from DSP loop -> LLM/TTS/Freefall pipeline thread
    let (utt_tx, utt_rx) = mpsc::channel::<PipelineEvent>();
    let utt_tx_status = utt_tx.clone();

    let active_freefall: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
    let freefall_running = Arc::new(AtomicBool::new(false));

    let model_name = cli.model.clone();
    let llm_url = if is_openai_compat {
        format!("{base_trimmed}/chat/completions")
    } else {
        format!("{base_trimmed}/api/chat")
    };
    let llm_api_key = resolved_api_key;
    let epoch_worker = Arc::clone(&turn_epoch);
    let ff_slot_worker = Arc::clone(&active_freefall);
    let ff_run_worker = Arc::clone(&freefall_running);
    let ff_live = cli.freefall_live;
    let ff_no_confirm = cli.freefall_no_confirm;
    let ff_max_turns = cli.freefall_max_turns;
    let ff_python_path = cli.freefall_python.clone();
    let ff_config_override = cli.freefall_config.clone();
    let ff_lang = cli.lang.clone();

    std::thread::spawn(move || {
        let sys_prompt = if is_arabic {
            "أنت مساعد صوتي سريع وطبيعي يعمل محلياً. اجعل كل إجابة مختصرة جداً (جملة إلى 3 جمل قصيرة منطوقة بالعربية الفصحى البسيطة). لا تستخدم نقاطاً أو رموز Markdown أو نجوماً أو إيموجي أبداً."
        } else {
            "You are a fast, friendly, natural real-time voice assistant running locally. Keep every reply concise (1 to 3 short spoken sentences), clear, and conversational. Never use bullet points, markdown, asterisks, or emojis."
        };
        let mut history: Vec<ChatMessage> = vec![ChatMessage {
            role: "system".to_string(),
            content: sys_prompt.to_string(),
        }];
        let mut prev_turn_was_interrupted = false;

        while let Ok(ev) = utt_rx.recv() {
            let (my_epoch, utt_16k, t_eou) = match ev {
                PipelineEvent::PrewarmPiper => {
                    let _ = piper.prewarm_clean();
                    prev_turn_was_interrupted = false;
                    continue;
                }
                PipelineEvent::SpeakStatus(ep, msg) => {
                    if epoch_worker.load(Ordering::Acquire) == ep {
                        let _ = piper.begin_turn(ep, Instant::now(), 0, 0, false);
                        let _ = piper.speak_sentence(&msg);
                    }
                    continue;
                }
                PipelineEvent::Utterance(e, a, t) => (e, a, t),
            };
            if epoch_worker.load(Ordering::Acquire) != my_epoch {
                let _ = piper.prewarm_clean();
                continue;
            }
            // 1. Transcribe via warm CUDA faster-whisper
            let (user_text, stt_ms) = match stt.transcribe(&utt_16k) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("[STT error] {e}");
                    continue;
                }
            };

            let trimmed = user_text.trim();
            if trimmed.is_empty() || trimmed.len() < 2 {
                continue;
            }
            if epoch_worker.load(Ordering::Acquire) != my_epoch {
                prev_turn_was_interrupted = true;
                continue;
            }

            println!("\n[YOU] ({stt_ms}ms STT): {trimmed}");

            if freefall_mode {
                // Always strip an optional wake word first, then check for stop (stop never requires wake word).
                let (after_wake, had_wake) = strip_wake_word(trimmed);
                if is_stop_command(&after_wake) {
                    kill_active_freefall(&ff_slot_worker, &ff_run_worker);
                    let ack = if is_arabic { "توقفت." } else { "Stopped." };
                    println!("[FREEFALL] Aborted by voice.");
                    let _ = piper.begin_turn(my_epoch, t_eou, stt_ms, 0, prev_turn_was_interrupted);
                    let _ = piper.speak_sentence(ack);
                    prev_turn_was_interrupted = false;
                    continue;
                }
                if ff_wake && !had_wake {
                    println!("[FREEFALL] Ignored (wake word required).");
                    continue;
                }
                let task = after_wake.trim().to_string();
                if task.is_empty() {
                    println!("[FREEFALL] Ignored (empty task after wake word).");
                    continue;
                }

                // Kill any prior Freefall task cleanly before launching the new one
                kill_active_freefall(&ff_slot_worker, &ff_run_worker);

                let ack = if is_arabic { "حسناً." } else { "On it." };
                let _ = piper.begin_turn(my_epoch, t_eou, stt_ms, 0, prev_turn_was_interrupted);
                let _ = piper.speak_sentence(ack);
                prev_turn_was_interrupted = false;

                let user_profile = std::env::var("USERPROFILE").unwrap_or_else(|_| ".".to_string());
                let ff_config = ff_config_override.clone().unwrap_or_else(|| {
                    PathBuf::from(&user_profile)
                        .join(".config")
                        .join("freefall")
                        .join("config.toml")
                });

                let mut cmd = Command::new(&ff_python_path);
                cmd.env("PYTHONUTF8", "1")
                    .env("PYTHONIOENCODING", "utf-8")
                    .args(["-I", "-B", "-X", "utf8", "-m", "freefall.cli", "run", "--config"])
                    .arg(&ff_config)
                    .args(["--stt-language", &ff_lang, "--max-turns"])
                    .arg(ff_max_turns.to_string())
                    .args(["--text", &task]);
                if ff_live {
                    cmd.args(["--live", "--yes-live"]);
                    if ff_no_confirm {
                        cmd.arg("--no-confirm");
                    }
                } else {
                    cmd.arg("--dry-run");
                }

                println!("[FREEFALL -> {}] Running: {task}", if ff_live { "LIVE" } else { "DRY-RUN" });
                match cmd.spawn() {
                    Ok(child) => {
                        if let Ok(mut g) = ff_slot_worker.lock() {
                            *g = Some(child);
                        }
                        ff_run_worker.store(true, Ordering::Release);

                        let slot_watch = Arc::clone(&ff_slot_worker);
                        let run_watch = Arc::clone(&ff_run_worker);
                        let ep_watch = Arc::clone(&epoch_worker);
                        let tx_watch = utt_tx_status.clone();
                        std::thread::spawn(move || loop {
                            std::thread::sleep(Duration::from_millis(45));
                            let exited = {
                                if let Ok(mut g) = slot_watch.lock() {
                                    if let Some(ref mut c) = *g {
                                        match c.try_wait() {
                                            Ok(Some(status)) => {
                                                *g = None;
                                                Some(status.success())
                                            }
                                            Ok(None) => None,
                                            Err(_) => {
                                                *g = None;
                                                Some(false)
                                            }
                                        }
                                    } else {
                                        // Killed externally via barge-in
                                        run_watch.store(false, Ordering::Release);
                                        return;
                                    }
                                } else {
                                    return;
                                }
                            };
                            if let Some(ok) = exited {
                                run_watch.store(false, Ordering::Release);
                                if ep_watch.load(Ordering::Acquire) == my_epoch {
                                    let msg = if ok {
                                        if is_arabic { "تم التنفيذ." } else { "Done." }
                                    } else if is_arabic {
                                        "لم يكتمل الأمر."
                                    } else {
                                        "Task did not finish cleanly."
                                    };
                                    println!("[FREEFALL] Finished (ok={ok}).");
                                    let _ = tx_watch
                                        .send(PipelineEvent::SpeakStatus(my_epoch, msg.to_string()));
                                }
                                return;
                            }
                        });
                    }
                    Err(e) => {
                        eprintln!("[FREEFALL spawn error] {e}");
                        let msg = if is_arabic {
                            "تعذر تشغيل فري فول."
                        } else {
                            "Could not start Freefall."
                        };
                        let _ = utt_tx_status
                            .send(PipelineEvent::SpeakStatus(my_epoch, msg.to_string()));
                    }
                }
                continue;
            }

            history.push(ChatMessage {
                role: "user".to_string(),
                content: trimmed.to_string(),
            });
            if history.len() > 25 {
                history.drain(1..3);
            }

            let payload = if is_openai_compat {
                let req_body = OpenAiChatRequest {
                    model: model_name.clone(),
                    messages: history.clone(),
                    stream: true,
                };
                match serde_json::to_string(&req_body) {
                    Ok(p) => p,
                    Err(_) => continue,
                }
            } else {
                let req_body = OllamaChatRequest {
                    model: model_name.clone(),
                    messages: history.clone(),
                    stream: true,
                    think: false,
                };
                match serde_json::to_string(&req_body) {
                    Ok(p) => p,
                    Err(_) => continue,
                }
            };

            let t_llm = Instant::now();
            let mut req = ureq::post(&llm_url).header("Content-Type", "application/json");
            if !llm_api_key.is_empty() {
                req = req.header("Authorization", &format!("Bearer {llm_api_key}"));
            }
            let mut resp = match req.send(payload) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("[LLM error — is your local server running at {llm_url}?] {e}");
                    continue;
                }
            };

            let reader = BufReader::new(resp.body_mut().as_reader());
            let mut sentence_buf = String::new();
            let mut full_reply = String::new();
            let mut llm_ttft_ms: Option<u128> = None;
            let mut turn_started_tts = false;
            let mut was_interrupted = false;
            let mut in_think = false;

            print!("[AI ] ");
            let _ = std::io::stdout().flush();

            for line_res in reader.lines() {
                if epoch_worker.load(Ordering::Acquire) != my_epoch {
                    println!(" [INTERRUPTED]");
                    was_interrupted = true;
                    break;
                }
                let line = match line_res {
                    Ok(l) => l,
                    Err(_) => break,
                };
                let trimmed_line = line.trim();
                if trimmed_line.is_empty() {
                    continue;
                }

                let (tok_opt, is_done) = if is_openai_compat {
                    let Some(data_str) = trimmed_line.strip_prefix("data:") else {
                        continue;
                    };
                    let data_str = data_str.trim();
                    if data_str == "[DONE]" {
                        (None, true)
                    } else {
                        let chunk: OpenAiStreamChunk = match serde_json::from_str(data_str) {
                            Ok(c) => c,
                            Err(_) => continue,
                        };
                        if let Some(choice) = chunk.choices.and_then(|mut v| v.pop()) {
                            let tok = choice.delta.and_then(|d| d.content);
                            let done = choice.finish_reason.is_some();
                            (tok, done)
                        } else {
                            (None, false)
                        }
                    }
                } else {
                    let chunk: OllamaChunk = match serde_json::from_str(trimmed_line) {
                        Ok(c) => c,
                        Err(_) => continue,
                    };
                    let tok = chunk.message.and_then(|m| m.content);
                    let done = chunk.done.unwrap_or(false);
                    (tok, done)
                };

                if let Some(tok) = tok_opt {
                    if !tok.is_empty() {
                        // Skip <think>...</think> blocks emitted by reasoning models on /v1 endpoints
                        if tok.contains("<think>") {
                            in_think = true;
                        }
                        if in_think {
                            if let Some((_, after)) = tok.split_once("</think>") {
                                in_think = false;
                                if !after.is_empty() {
                                    if llm_ttft_ms.is_none() {
                                        llm_ttft_ms = Some(t_llm.elapsed().as_millis());
                                    }
                                    print!("{after}");
                                    let _ = std::io::stdout().flush();
                                    sentence_buf.push_str(after);
                                    full_reply.push_str(after);
                                }
                            }
                        } else {
                            if llm_ttft_ms.is_none() {
                                llm_ttft_ms = Some(t_llm.elapsed().as_millis());
                            }
                            print!("{tok}");
                            let _ = std::io::stdout().flush();
                            sentence_buf.push_str(&tok);
                            full_reply.push_str(&tok);
                        }
                    }
                }

                while let Some(sent) = pop_ready_sentence(&mut sentence_buf, is_done) {
                    if epoch_worker.load(Ordering::Acquire) != my_epoch {
                        was_interrupted = true;
                        break;
                    }
                    if !turn_started_tts {
                        turn_started_tts = true;
                        if let Err(e) = piper.begin_turn(
                            my_epoch,
                            t_eou,
                            stt_ms,
                            llm_ttft_ms.unwrap_or(0),
                            prev_turn_was_interrupted,
                        ) {
                            eprintln!("[Piper respawn error] {e}");
                            break;
                        }
                        prev_turn_was_interrupted = false;
                    }
                    if let Err(e) = piper.speak_sentence(&sent) {
                        eprintln!("[Piper write error] {e}");
                        prev_turn_was_interrupted = true;
                        break;
                    }
                }
                if is_done || was_interrupted {
                    break;
                }
            }
            if was_interrupted {
                let _ = piper.prewarm_clean();
                prev_turn_was_interrupted = false;
            }
            println!();
            if !full_reply.trim().is_empty() {
                history.push(ChatMessage {
                    role: "assistant".to_string(),
                    content: full_reply.trim().to_string(),
                });
            }
        }
    });

    out_stream.play()?;
    in_stream.play()?;

    println!("================================================================");
    println!("  READY! Speak naturally on your desktop speakers (NO headphones!).");
    println!("  You can interrupt the AI mid-sentence at any time. Ctrl+C to quit.");
    println!("================================================================");

    let mut ref_acc: Vec<f32> = Vec::with_capacity(2048);
    let mut cap_acc: Vec<f32> = Vec::with_capacity(2048);
    let mut vad_buf_16k: Vec<f32> = Vec::with_capacity(2048);
    let mut render_out = vec![0.0f32; ENGINE_FRAME_SAMPLES];
    let mut capture_out = vec![0.0f32; ENGINE_FRAME_SAMPLES];

    let mut pre_speech: VecDeque<Vec<f32>> = VecDeque::with_capacity(20);
    let mut utterance_16k: Vec<f32> = Vec::new();
    let mut recording = false;
    let mut started_via_barge = false;
    let mut speech_streak = 0usize;
    let mut silence_streak = 0usize;
    let silence_chunks_needed = ((cli.silence_ms as usize) / 32).max(10);
    let mut last_ai_audio_at: Option<Instant> = None;

    loop {
        while let Some(v) = ref_cons.try_pop() {
            ref_acc.push(v);
        }
        while let Some(v) = cap_cons.try_pop() {
            cap_acc.push(v);
        }

        let ref_need =
            ((ENGINE_FRAME_SAMPLES as f64) * (out_rate as f64 / ENGINE_RATE as f64)).ceil() as usize;
        let cap_need =
            ((ENGINE_FRAME_SAMPLES as f64) * (in_rate as f64 / ENGINE_RATE as f64)).ceil() as usize;

        if ref_acc.len() > ref_need * 10 {
            let drop_n = ref_acc.len() - ref_need * 4;
            ref_acc.drain(..drop_n);
        }
        if cap_acc.len() > cap_need * 10 {
            let drop_n = cap_acc.len() - cap_need * 4;
            cap_acc.drain(..drop_n);
        }

        while ref_acc.len() >= ref_need && cap_acc.len() >= cap_need {
            let ref_chunk: Vec<f32> = ref_acc.drain(..ref_need).collect();
            let cap_chunk: Vec<f32> = cap_acc.drain(..cap_need).collect();

            let mut ref_48k = if out_rate == ENGINE_RATE {
                ref_chunk
            } else {
                resample_linear(&ref_chunk, out_rate, ENGINE_RATE)
            };
            let mut cap_48k = if in_rate == ENGINE_RATE {
                cap_chunk
            } else {
                resample_linear(&cap_chunk, in_rate, ENGINE_RATE)
            };
            ref_48k.resize(ENGINE_FRAME_SAMPLES, 0.0);
            cap_48k.resize(ENGINE_FRAME_SAMPLES, 0.0);

            let _ = apm.process_render_f32(&[&ref_48k], &mut [&mut render_out]);
            let _ = apm.process_capture_f32(&[&cap_48k], &mut [&mut capture_out]);

            downsample_48k_to_16k(&capture_out, &mut vad_buf_16k);

            while vad_buf_16k.len() >= VAD_FRAME_SAMPLES {
                let vad_chunk: Vec<f32> = vad_buf_16k.drain(..VAD_FRAME_SAMPLES).collect();
                let prob = vad.predict(vad_chunk.clone());
                if is_playing.load(Ordering::Acquire) {
                    last_ai_audio_at = Some(Instant::now());
                }
                let ai_speaking = is_playing.load(Ordering::Acquire)
                    || last_ai_audio_at
                        .map(|t| t.elapsed() < Duration::from_millis(250))
                        .unwrap_or(false);
                let agent_busy = ai_speaking || freefall_running.load(Ordering::Acquire);

                if !recording {
                    if pre_speech.len() >= 18 {
                        pre_speech.pop_front();
                    }
                    pre_speech.push_back(vad_chunk);

                    let needed = if agent_busy { cli.barge_chunks } else { 2 };
                    let start_thresh = if agent_busy {
                        cli.vad_threshold
                    } else {
                        (cli.vad_threshold * 0.82).max(0.35)
                    };
                    if prob >= start_thresh {
                        speech_streak += 1;
                        if speech_streak >= needed {
                            if agent_busy {
                                abort_playback.store(true, Ordering::Release);
                                last_ai_audio_at = None;
                                let _ = turn_epoch.fetch_add(1, Ordering::AcqRel);
                                if freefall_running.load(Ordering::Acquire) {
                                    kill_active_freefall(&active_freefall, &freefall_running);
                                    println!("\n>>> BARGE-IN! (Freefall task aborted, vad={prob:.2}) <<<");
                                } else {
                                    println!("\n>>> BARGE-IN! (vad={prob:.2}) <<<");
                                }
                                let _ = utt_tx.send(PipelineEvent::PrewarmPiper);
                            } else {
                                // Cancel any in-flight LLM generation before playback even started
                                abort_playback.store(true, Ordering::Release);
                                let _ = turn_epoch.fetch_add(1, Ordering::AcqRel);
                                let _ = utt_tx.send(PipelineEvent::PrewarmPiper);
                                print!("\n[LISTENING...]");
                                let _ = std::io::stdout().flush();
                            }
                            recording = true;
                            started_via_barge = agent_busy;
                            silence_streak = 0;
                            utterance_16k.clear();
                            for pre in &pre_speech {
                                utterance_16k.extend_from_slice(pre);
                            }
                            pre_speech.clear();
                        }
                    } else {
                        speech_streak = 0;
                    }
                } else {
                    utterance_16k.extend_from_slice(&vad_chunk);
                    if prob < 0.30 {
                        silence_streak += 1;
                    } else {
                        silence_streak = 0;
                    }

                    // Give +320ms extra pause tolerance right after a short barge-in ("Wait, stop... <pause> tell me a joke")
                    let need_silence =
                        if started_via_barge && utterance_16k.len() < (VAD_RATE as usize * 2) {
                            silence_chunks_needed + 10
                        } else {
                            silence_chunks_needed
                        };

                    let too_long = utterance_16k.len() >= VAD_RATE as usize * 15;
                    if silence_streak >= need_silence || too_long {
                        recording = false;
                        started_via_barge = false;
                        speech_streak = 0;
                        silence_streak = 0;

                        // Minimum 250ms of audio to filter tiny clicks
                        if utterance_16k.len() >= (VAD_RATE as usize / 4) {
                            let new_epoch = turn_epoch.fetch_add(1, Ordering::AcqRel) + 1;
                            let payload = std::mem::take(&mut utterance_16k);
                            let _ = utt_tx.send(PipelineEvent::Utterance(
                                new_epoch,
                                payload,
                                Instant::now(),
                            ));
                        } else {
                            utterance_16k.clear();
                        }
                    }
                }
            }
        }

        std::thread::sleep(Duration::from_millis(5));
    }
}

#[allow(clippy::too_many_arguments)]
fn run_test_aec_mode<R, C>(
    cli: &Cli,
    out_rate: u32,
    in_rate: u32,
    pb_prod: Arc<Mutex<ringbuf::CachingProd<Arc<ringbuf::SharedRb<ringbuf::storage::Heap<f32>>>>>>,
    mut ref_cons: R,
    mut cap_cons: C,
    abort_playback: Arc<AtomicBool>,
    is_playing: Arc<AtomicBool>,
    playback_epoch: Arc<AtomicU64>,
    mut apm: AudioProcessing,
    mut vad: VoiceActivityDetector,
) -> Result<()>
where
    R: Consumer<Item = f32>,
    C: Consumer<Item = f32>,
{
    let speech_48k = if let Some(ref wav_path) = cli.wav {
        println!("  Test WAV: {}", wav_path.display());
        load_wav_48k_mono(wav_path)?
    } else {
        println!("  Test WAV: (synthetic speech-like modulated tone)");
        generate_fallback_signal(10)
    };
    let speech_out_rate = resample_linear(&speech_48k, ENGINE_RATE, out_rate);

    if cli.no_aec {
        println!(
            "  Engine  : RAW MIC (NO AEC3 — baseline) @ 48kHz | Silero VAD v5 (thresh={:.2}, chunks={})",
            cli.vad_threshold, cli.barge_chunks
        );
    } else {
        println!(
            "  Engine  : Sonora WebRTC AEC3 + NS({}) + HPF + AGC2 @ 48kHz | Silero VAD v5 (thresh={:.2}, chunks={})",
            cli.ns, cli.vad_threshold, cli.barge_chunks
        );
    }
    println!("----------------------------------------------------------------");

    let mut speech_cursor = 0usize;
    let start_time = Instant::now();
    let mut last_print = Instant::now();
    let mut barge_resume_at: Option<Instant> = None;

    let mut ref_acc: Vec<f32> = Vec::with_capacity(2048);
    let mut cap_acc: Vec<f32> = Vec::with_capacity(2048);
    let mut vad_buf_16k: Vec<f32> = Vec::with_capacity(2048);
    let mut render_out = vec![0.0f32; ENGINE_FRAME_SAMPLES];
    let mut capture_out = vec![0.0f32; ENGINE_FRAME_SAMPLES];

    let mut barge_streak = 0usize;
    let mut total_barge_ins = 0usize;
    let mut last_raw_db = -90.0f32;
    let mut last_aec_db = -90.0f32;
    let mut last_vad_prob = 0.0f32;

    loop {
        if cli.seconds > 0 && start_time.elapsed() >= Duration::from_secs(cli.seconds) {
            break;
        }
        if let Some(resume_t) = barge_resume_at {
            if Instant::now() >= resume_t {
                abort_playback.store(false, Ordering::Release);
                barge_resume_at = None;
                println!("\n[RESUMING AI SPEECH PLAYBACK]");
            }
        }
        if !abort_playback.load(Ordering::Acquire) {
            let mut prod = pb_prod.lock().unwrap();
            while prod.vacant_len() >= 1024 && !speech_out_rate.is_empty() {
                let take = 1024.min(speech_out_rate.len() - speech_cursor);
                prod.push_slice(&speech_out_rate[speech_cursor..speech_cursor + take]);
                speech_cursor = (speech_cursor + take) % speech_out_rate.len();
            }
        }
        while let Some(v) = ref_cons.try_pop() {
            ref_acc.push(v);
        }
        while let Some(v) = cap_cons.try_pop() {
            cap_acc.push(v);
        }

        let ref_need =
            ((ENGINE_FRAME_SAMPLES as f64) * (out_rate as f64 / ENGINE_RATE as f64)).ceil() as usize;
        let cap_need =
            ((ENGINE_FRAME_SAMPLES as f64) * (in_rate as f64 / ENGINE_RATE as f64)).ceil() as usize;
        if ref_acc.len() > ref_need * 10 {
            let drop_n = ref_acc.len() - ref_need * 4;
            ref_acc.drain(..drop_n);
        }
        if cap_acc.len() > cap_need * 10 {
            let drop_n = cap_acc.len() - cap_need * 4;
            cap_acc.drain(..drop_n);
        }

        while ref_acc.len() >= ref_need && cap_acc.len() >= cap_need {
            let ref_chunk: Vec<f32> = ref_acc.drain(..ref_need).collect();
            let cap_chunk: Vec<f32> = cap_acc.drain(..cap_need).collect();
            let mut ref_48k = if out_rate == ENGINE_RATE {
                ref_chunk
            } else {
                resample_linear(&ref_chunk, out_rate, ENGINE_RATE)
            };
            let mut cap_48k = if in_rate == ENGINE_RATE {
                cap_chunk
            } else {
                resample_linear(&cap_chunk, in_rate, ENGINE_RATE)
            };
            ref_48k.resize(ENGINE_FRAME_SAMPLES, 0.0);
            cap_48k.resize(ENGINE_FRAME_SAMPLES, 0.0);

            last_raw_db = rms_db(&cap_48k);
            if cli.no_aec {
                capture_out.copy_from_slice(&cap_48k);
            } else {
                let _ = apm.process_render_f32(&[&ref_48k], &mut [&mut render_out]);
                let _ = apm.process_capture_f32(&[&cap_48k], &mut [&mut capture_out]);
            }
            last_aec_db = rms_db(&capture_out);

            downsample_48k_to_16k(&capture_out, &mut vad_buf_16k);
            while vad_buf_16k.len() >= VAD_FRAME_SAMPLES {
                let vad_chunk: Vec<f32> = vad_buf_16k.drain(..VAD_FRAME_SAMPLES).collect();
                let prob = vad.predict(vad_chunk);
                last_vad_prob = prob;

                if is_playing.load(Ordering::Acquire) && prob >= cli.vad_threshold {
                    barge_streak += 1;
                    if barge_streak >= cli.barge_chunks {
                        let t_cut = Instant::now();
                        abort_playback.store(true, Ordering::Release);
                        let _ = playback_epoch.fetch_add(1, Ordering::AcqRel);
                        total_barge_ins += 1;
                        barge_streak = 0;
                        barge_resume_at = Some(Instant::now() + Duration::from_millis(2500));
                        println!(
                            "\n>>> BARGE-IN #{total_barge_ins} TRIGGERED! (vad={prob:.2}, raw={last_raw_db:.1}dB, aec={last_aec_db:.1}dB, signal_cut={:?}) <<<",
                            t_cut.elapsed()
                        );
                    }
                } else {
                    barge_streak = 0;
                }
            }
        }

        if last_print.elapsed() >= Duration::from_millis(250) {
            let erle = (last_raw_db - last_aec_db).max(0.0);
            let state = if abort_playback.load(Ordering::Acquire) {
                "PAUSED(BARGE)"
            } else if is_playing.load(Ordering::Acquire) {
                "AI_SPEAKING  "
            } else {
                "SILENCE      "
            };
            println!(
                "[{:4.1}s] {} | mic_raw={:6.1} dB | after_aec3={:6.1} dB | ERLE=+{:4.1} dB | vad={:.2} | streak={}/{}",
                start_time.elapsed().as_secs_f32(),
                state,
                last_raw_db,
                last_aec_db,
                erle,
                last_vad_prob,
                barge_streak,
                cli.barge_chunks
            );
            last_print = Instant::now();
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    println!("----------------------------------------------------------------");
    println!("Test finished. Total barge-in events triggered: {total_barge_ins}");
    Ok(())
}
