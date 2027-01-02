"""Audio analysis core: turns a sound into things a language model can read
(timed transcript, voice measurements, detected sounds, a spectrogram image).

Everything runs locally on CPU. No PyTorch: the sound classifier runs with
onnxruntime and its input features are computed with numpy, so this also works
on low-end PCs and on Windows machines where Smart App Control blocks
unsigned DLLs such as torch or PyAV.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SR = 16000
SOUND_MODEL = "onnx-community/ast-finetuned-audioset-10-10-0.4593-ONNX"
TRACKED_LABELS = ["Speech", "Speech synthesizer", "Narration, monologue", "Music",
                  "Breathing", "Laughter", "Sound effect", "Silence"]


def home() -> Path:
    """Working folder for downloads and images (OREILLE_HOME, else ~/.cache/oreille)."""
    base = Path(os.environ.get("OREILLE_HOME") or Path.home() / ".cache" / "oreille")
    for sub in ("audio", "images"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    return base


def _ffmpeg() -> str:
    exe = os.environ.get("OREILLE_FFMPEG") or shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError(
            "ffmpeg was not found on your PATH. Install ffmpeg (https://ffmpeg.org/download.html), "
            "or set OREILLE_FFMPEG to the full path of your ffmpeg executable."
        )
    return exe


@contextlib.contextmanager
def _quiet_stdout():
    """MCP talks over stdout: no library may print there."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


def hms(t: float) -> str:
    t = max(0.0, float(t))
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


# ---------------------------------------------------------------- source -> wav

def _download(url: str, track: str) -> tuple[Path, str]:
    import yt_dlp

    folder = home() / "audio"
    key = hashlib.sha1(f"{url}|{track}".encode()).hexdigest()[:12]
    title_file = folder / f"{key}.title"
    done = [p for p in folder.glob(f"{key}.*") if p.suffix not in (".wav", ".part", ".title")]
    if done:
        title = title_file.read_text(encoding="utf-8") if title_file.exists() else url
        return done[0], title

    if track == "original":
        fmt = "bestaudio[format_note*=original]/bestaudio/best"
    else:
        fmt = f"bestaudio[language^={track}]/bestaudio/best"
    opts = {
        "format": fmt,
        "outtmpl": str(folder / f"{key}.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
    }
    for attempt in range(3):  # YouTube sometimes answers a transient HTTP 403
        try:
            with _quiet_stdout(), yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
            break
        except yt_dlp.utils.DownloadError:
            if attempt == 2:
                raise
            time.sleep(3)
    title = info.get("title") or url
    title_file.write_text(title, encoding="utf-8")
    files = [p for p in folder.glob(f"{key}.*") if p.suffix not in (".wav", ".part", ".title")]
    if not files:
        raise RuntimeError(
            f"Download finished for {url} (track={track}), but no audio file was saved. "
            "Try confirming the URL is public and playable, or update yt-dlp."
        )
    return files[0], title


def prepare_wav(source: str, start: float = 0, duration: float | None = None,
                track: str = "original") -> tuple[Path, str]:
    """Return a mono 16 kHz WAV of the requested excerpt, and a readable name.

    source: URL (anything yt-dlp can read) or local audio/video file.
    track: "original" or a language code ("fr", "es"...) for dubbed audio tracks.
    """
    if source.startswith(("http://", "https://")):
        raw, title = _download(source, track)
    else:
        raw = Path(source).expanduser().resolve()
        if not raw.exists():
            raise FileNotFoundError(
                f"Audio file not found at {raw}. Check the path for typos, wrap spaces in quotes, "
                "or confirm the file exists before retrying."
            )
        title = raw.name

    key = hashlib.sha1(str(raw).encode()).hexdigest()[:8]
    wav = home() / "audio" / f"{raw.stem}_{key}_{int(start)}_{'end' if duration is None else int(duration)}.wav"
    if not wav.exists():
        cmd = [_ffmpeg(), "-y", "-loglevel", "error", "-ss", str(start), "-i", str(raw)]
        if duration is not None:
            cmd += ["-t", str(duration)]
        cmd += ["-vn", "-ac", "1", "-ar", str(SR), str(wav)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return wav, title


def load(wav: Path) -> np.ndarray:
    import soundfile as sf

    y, sr = sf.read(str(wav), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y


# ---------------------------------------------------------------- transcription

_WHISPER: dict[str, object] = {}


def _faster_whisper():
    # faster-whisper imports PyAV only to decode files. We hand it audio already
    # decoded by ffmpeg, so when PyAV cannot load (e.g. its DLL is blocked by
    # Windows Smart App Control) an empty stand-in module is enough.
    try:
        import av  # noqa: F401
    except ImportError:
        import types
        sys.modules["av"] = types.ModuleType("av")
    from faster_whisper import WhisperModel
    return WhisperModel


def transcribe(wav: Path, start: float = 0, model: str = "base",
               language: str | None = None) -> tuple[str, dict]:
    """Timed transcript. Also returns word and sentence timings for voice measures."""
    WhisperModel = _faster_whisper()
    if model not in _WHISPER:
        with _quiet_stdout():
            _WHISPER[model] = WhisperModel(model, device="cpu", compute_type="int8")
    with _quiet_stdout():
        segments, info = _WHISPER[model].transcribe(load(wav), word_timestamps=True,
                                                    vad_filter=False, language=language or None)
        segments = list(segments)

    lines, words, sentences = [], [], []
    for s in segments:
        lines.append(f"[{hms(start + s.start)}] {s.text.strip()}")
        sentences.append((s.start, s.end))
        words += [(w.start, w.end) for w in (s.words or [])]
    speaking = sum(e - b for b, e in words)
    stats = {
        "language": f"{info.language} ({info.language_probability:.0%})",
        "words": len(words),
        "words_per_second": round(len(words) / speaking, 2) if speaking else None,
        "_words": words,
        "_sentences": sentences,
    }
    return "\n".join(lines), stats


# ---------------------------------------------------------------- voice measures

_PITCH: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def pitch_track(wav: Path, y: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Fundamental frequency every 10 ms (NaN when unvoiced), with librosa pYIN."""
    import librosa

    k = str(wav)
    if k not in _PITCH:
        y = load(wav) if y is None else y
        f0, _, _ = librosa.pyin(y, fmin=65, fmax=400, sr=SR, frame_length=1024, hop_length=160)
        t = librosa.frames_to_time(np.arange(len(f0)), sr=SR, hop_length=160)
        _PITCH[k] = (t, f0)
    return _PITCH[k]


def measure_voice(wav: Path, words: list | None = None, sentences: list | None = None) -> dict:
    """Voice measurements. With word/sentence timings (from the transcript), pauses
    and melody are measured between words, which keeps working with background
    music. Without them, pauses come from loudness (only reliable on a quiet
    background)."""
    import librosa

    y = load(wav)
    dur = len(y) / SR
    res: dict = {"duration_s": round(dur, 1)}

    if not words:
        chunks = librosa.effects.split(y, top_db=35, frame_length=1024, hop_length=256)
        words = [(a / SR, b / SR) for a, b in chunks]
        sentences = words
        res["pauses_from"] = "loudness (no transcript)"
    else:
        res["pauses_from"] = "word timings"

    # Pitch, only while words are spoken
    t, f0 = pitch_track(wav, y)
    in_words = np.zeros(len(t), dtype=bool)
    for b, e in words:
        in_words |= (t >= b) & (t <= e)
    voiced = ~np.isnan(f0) & in_words
    if voiced.sum() > 20:
        st_all = 12 * np.log2(np.where(np.isnan(f0), 100.0, f0) / 100.0)
        med = np.median(st_all[voiced])
        voiced &= np.abs(st_all - med) < 12  # drop octave jumps
        st = st_all[voiced]
        res["pitch_median_hz"] = round(float(np.median(f0[voiced])), 1)
        res["pitch_std_semitones"] = round(float(np.std(st)), 2)
        res["pitch_range_p5_p95_semitones"] = round(float(np.percentile(st, 95) - np.percentile(st, 5)), 2)

    # Pauses between words
    speech = [y[int(b * SR):int(e * SR)] for b, e in words]
    speech_db = 20 * np.log10(np.sqrt(np.mean(np.concatenate(speech or [y]) ** 2)) + 1e-12)
    pauses, breaths, digital_silences = [], 0, 0
    for (_, e1), (b2, _) in zip(words[:-1], words[1:]):
        gap = b2 - e1
        if gap < 0.15:
            continue
        pauses.append(gap)
        seg = y[int(e1 * SR):int(b2 * SR)]
        if len(seg) < 256:
            continue
        rms_db = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-12)
        if rms_db < -80:
            digital_silences += 1
        elif gap <= 1.2 and speech_db - 45 < rms_db < speech_db - 12:
            if float(np.mean(librosa.feature.spectral_flatness(y=seg))) > 0.05:
                breaths += 1
    if pauses:
        p = np.array(pauses)
        res["pauses"] = len(p)
        res["pauses_per_minute"] = round(len(p) / dur * 60, 1)
        res["pause_mean_s"] = round(float(p.mean()), 2)
        res["pause_regularity_cv"] = round(float(p.std() / p.mean()), 2)
        res["likely_breaths"] = breaths
        res["digital_silence_pauses"] = digital_silences

    # Melody sentence by sentence: a "templated" voice repeats the same contour
    ranges, slopes = [], []
    for b, e in sentences or []:
        if e - b < 0.8:
            continue
        m = (t >= b) & (t <= e) & voiced
        if m.sum() < 15:
            continue
        s_ = 12 * np.log2(f0[m] / 100.0)
        ranges.append(np.percentile(s_, 90) - np.percentile(s_, 10))
        slopes.append(np.polyfit(t[m], s_, 1)[0])
    if len(ranges) >= 3 and np.mean(ranges) > 0:
        r = np.array(ranges)
        res["sentences_measured"] = len(r)
        res["sentence_range_mean_semitones"] = round(float(r.mean()), 2)
        res["sentence_range_cv"] = round(float(r.std() / r.mean()), 2)
        res["sentence_slope_std"] = round(float(np.std(slopes)), 2)
    return res


# ---------------------------------------------------------------- sound events

_AST: dict[str, object] = {}


def _kaldi_mel_filters(n_fft_bins: int = 257, n_mels: int = 128, fmin: float = 20.0,
                       fmax: float = SR / 2) -> np.ndarray:
    def mel(f):
        return 1127.0 * np.log(1.0 + np.asarray(f) / 700.0)

    fft_mels = mel(SR / ((n_fft_bins - 1) * 2) * np.arange(n_fft_bins))
    edges = np.linspace(mel(fmin), mel(fmax), n_mels + 2)
    diff = np.diff(edges)
    slopes = edges[None, :] - fft_mels[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    return np.maximum(0.0, np.minimum(down, up))  # (n_fft_bins, n_mels)


def ast_features(chunk: np.ndarray) -> np.ndarray:
    """Input of the AST AudioSet model: Kaldi-style log-mel fbank (25 ms / 10 ms,
    128 bands, pre-emphasis 0.97, Hann window), 1024 frames, AudioSet
    normalisation. Pure numpy, matches transformers' ASTFeatureExtractor."""
    if "mel" not in _AST:
        _AST["mel"] = _kaldi_mel_filters()
        _AST["win"] = np.hanning(400)
    x = chunk.astype(np.float64)
    n = 1 + max(0, (len(x) - 400) // 160)
    idx = np.arange(400)[None, :] + 160 * np.arange(n)[:, None]
    frames = x[np.clip(idx, 0, len(x) - 1)].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1].copy()
    frames[:, 0] *= 1 - 0.97
    power = np.abs(np.fft.rfft(frames * _AST["win"], n=512)) ** 2
    fb = np.log(np.maximum(1.192092955078125e-07, power @ _AST["mel"]))
    out = np.zeros((1024, 128))
    out[:min(1024, n)] = fb[:1024]
    out = (out + 4.2677393) / (4.5689974 * 2)
    return out[None].astype(np.float32)


def detect_sounds(wav: Path, start: float = 0) -> tuple[list, list]:
    """AudioSet sound tags (527 classes) per 10 s window and averaged."""
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    if "s" not in _AST:
        with _quiet_stdout():
            conf = json.loads(Path(hf_hub_download(SOUND_MODEL, "config.json")).read_text(encoding="utf-8"))
            _AST["labels"] = {int(k): v for k, v in conf["id2label"].items()}
            onnx = hf_hub_download(SOUND_MODEL, "onnx/model_quantized.onnx")
            _AST["s"] = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
    sess, labels = _AST["s"], _AST["labels"]
    inp = sess.get_inputs()[0].name

    y = load(wav)
    win = 10 * SR
    probs, per_window = [], []
    for i in range(0, max(len(y), 1), win):
        chunk = y[i:i + win]
        if len(chunk) < SR:
            break
        logits = sess.run(None, {inp: ast_features(chunk)})[0][0]
        p = 1 / (1 + np.exp(-logits))
        probs.append(p)
        top = np.argsort(p)[::-1][:3]
        per_window.append((start + i / SR, [(labels[int(k)], float(p[k])) for k in top]))
    if not probs:
        return [], []
    mean = np.mean(probs, axis=0)
    top = [(labels[int(k)], float(mean[k])) for k in np.argsort(mean)[::-1][:12]]
    by_name = {v: k for k, v in labels.items()}
    tracked = [(n, float(mean[by_name[n]])) for n in TRACKED_LABELS if n in by_name]
    return top + [("--- tracked ---", 0.0)] + tracked, per_window


# ---------------------------------------------------------------- spectrogram

def spectrogram(wav: Path, start: float = 0, name: str = "") -> Path:
    """PNG: loudness curve on top, mel spectrogram with the voice pitch below."""
    import librosa
    import librosa.display
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y = load(wav)
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_mels=128, fmax=8000), ref=np.max)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    t_rms = start + librosa.frames_to_time(np.arange(len(rms)), sr=SR, hop_length=256)
    t_f0, f0 = pitch_track(wav, y)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(16, 7), sharex=True, gridspec_kw={"height_ratios": [1, 3]})
    a1.plot(t_rms, 20 * np.log10(rms + 1e-9), lw=0.7, color="#333")
    a1.set_ylabel("loudness (dB)")
    a1.set_title(name[:110])
    librosa.display.specshow(S, sr=SR, x_axis="time", y_axis="mel", fmax=8000, ax=a2,
                             x_coords=start + librosa.frames_to_time(np.arange(S.shape[1]), sr=SR))
    a2.plot(start + t_f0, f0, color="cyan", lw=1.2, label="voice pitch (Hz)")
    a2.legend(loc="upper right")
    a2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x // 60)}:{int(x % 60):02d}"))
    a2.set_xlabel("time in source (m:ss)")
    fig.tight_layout()
    out = home() / "images" / f"{wav.stem}.png"
    fig.savefig(out, dpi=80)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- reports

GUIDE = ("How to read: pitch_std below ~2 semitones = flat voice; very regular pauses (low cv), "
         "no breaths and digital silences hint at synthetic speech or heavy editing. "
         "Background music makes fine voice measures less reliable. These are clues, never proof.")


def listen_report(source: str, start: float = 0, duration: float | None = 60, transcript: bool = True,
                  sounds: bool = True, whisper_model: str = "base", track: str = "original",
                  language: str | None = None) -> tuple[str, Path]:
    wav, title = prepare_wav(source, start, duration, track)
    out = [f"# Listening: {title}",
           f"Excerpt: {hms(start)} -> {'end' if duration is None else hms(start + duration)} | audio track: {track}"]
    st: dict = {}
    if transcript:
        text, st = transcribe(wav, start, whisper_model, language)
        out += ["\n## Transcript", f"language {st['language']} | {st['words']} words | "
                f"{st['words_per_second']} words/s", text]
    voice = measure_voice(wav, st.get("_words"), st.get("_sentences"))
    out += ["\n## Voice"] + [f"- {k}: {v}" for k, v in voice.items()]
    if sounds:
        top, per_window = detect_sounds(wav, start)
        out += ["\n## Sounds (mean over the excerpt)"]
        out += [f"- {n}: {p:.2f}" if not n.startswith("---") else n for n, p in top]
        out += ["\nPer 10 s window:"]
        out += [f"- {hms(t)}: " + ", ".join(f"{n} {p:.2f}" for n, p in lst) for t, lst in per_window]
    png = spectrogram(wav, start, title)
    out += ["\n## Spectrogram", str(png), "\n" + GUIDE]
    return "\n".join(out), png


def compare_report(sources: list[str], start: float = 60, duration: float = 60, track: str = "original",
                   whisper_model: str = "base", language: str | None = None) -> str:
    out = [f"# Voice comparison ({hms(start)}, {int(duration)} s)"]
    rows = []
    for s in sources:
        wav, title = prepare_wav(s, start, duration, track)
        _, st = transcribe(wav, start, whisper_model, language)
        v = measure_voice(wav, st["_words"], st["_sentences"])
        v["words_per_second"] = st["words_per_second"]
        rows.append((title, v))
    keys = sorted({k for _, v in rows for k in v})
    for title, v in rows:
        out.append(f"\n## {title}")
        out += [f"- {k}: {v.get(k, '-')}" for k in keys]
    out.append("\nNearly identical numbers across sources (median pitch, variation, pause rhythm) "
               "suggest the same voice with the same settings. " + GUIDE)
    return "\n".join(out)
