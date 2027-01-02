"""Offline tests: no network, no model download (except where marked)."""

import asyncio
import os

import numpy as np
import pytest
import soundfile as sf

from oreille_mcp import audio

SR = audio.SR


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("OREILLE_HOME", str(tmp_path / "home"))
    audio._PITCH.clear()


def _voice_like(path, f0=150.0, bursts=6, burst_s=0.8, gap_s=0.4):
    """Harmonic 'syllables' at a fixed pitch separated by silent gaps."""
    t = np.arange(int(burst_s * SR)) / SR
    tone = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 6)) * 0.2
    tone *= np.hanning(len(tone)) ** 0.2
    gap = np.zeros(int(gap_s * SR))
    y = np.concatenate([np.concatenate([tone, gap]) for _ in range(bursts)])
    sf.write(path, y.astype(np.float32), SR)
    words, pos = [], 0.0
    for _ in range(bursts):
        words.append((pos, pos + burst_s))
        pos += burst_s + gap_s
    return words


def test_prepare_wav_resamples_to_mono_16k(tmp_path):
    src = tmp_path / "stereo.wav"
    y = np.random.default_rng(0).normal(0, 0.1, (44100 * 2, 2)).astype(np.float32)
    sf.write(src, y, 44100)
    wav, title = audio.prepare_wav(str(src), start=0.5, duration=1.0)
    out, sr = sf.read(wav)
    assert sr == SR and out.ndim == 1 and abs(len(out) - SR) < 200
    assert title == "stereo.wav"


def test_prepare_wav_decodes_mp3(tmp_path):
    import subprocess

    src_wav = tmp_path / "src.wav"
    t = np.arange(44100 * 2) / 44100
    tone = (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    sf.write(src_wav, np.column_stack([tone, tone]), 44100)
    src_mp3 = tmp_path / "clip.mp3"
    subprocess.run(
        [audio._ffmpeg(), "-y", "-loglevel", "error", "-i", str(src_wav), str(src_mp3)],
        check=True,
    )
    wav, title = audio.prepare_wav(str(src_mp3), start=0.25, duration=1.0)
    out, sr = sf.read(wav)
    assert sr == SR and out.ndim == 1 and abs(len(out) - SR) < 1000
    assert title == "clip.mp3"


def test_measure_voice_pitch_and_pauses(tmp_path):
    path = tmp_path / "voice.wav"
    words = _voice_like(path)
    res = audio.measure_voice(path, words, words)
    assert res["pauses_from"] == "word timings"
    assert abs(res["pitch_median_hz"] - 150) < 5
    assert res["pauses"] == 5
    assert abs(res["pause_mean_s"] - 0.4) < 0.05
    assert res["digital_silence_pauses"] == 5  # gaps are exact zeros


def test_measure_voice_without_transcript(tmp_path):
    path = tmp_path / "voice.wav"
    _voice_like(path)
    res = audio.measure_voice(path)
    assert res["pauses_from"].startswith("loudness")
    assert res["pauses"] >= 4


def test_spectrogram_png(tmp_path):
    path = tmp_path / "voice.wav"
    _voice_like(path, bursts=3)
    png = audio.spectrogram(path, 0, "test")
    assert png.exists() and png.read_bytes()[:4] == b"\x89PNG"


def test_ast_features_shape_and_range():
    x = audio.ast_features(np.random.default_rng(1).normal(0, 0.1, 10 * SR))
    assert x.shape == (1, 1024, 128) and x.dtype == np.float32
    assert np.isfinite(x).all()


def test_ast_features_match_transformers():
    """Our numpy fbank must equal transformers' reference implementation."""
    au = pytest.importorskip("transformers.audio_utils")
    chunk = np.random.default_rng(2).normal(0, 0.1, 10 * SR)
    mel = au.mel_filter_bank(num_frequency_bins=257, num_mel_filters=128, min_frequency=20,
                             max_frequency=SR // 2, sampling_rate=SR, norm=None,
                             mel_scale="kaldi", triangularize_in_mel_space=True)
    fb = au.spectrogram(chunk, au.window_function(400, "hann", periodic=False), frame_length=400,
                        hop_length=160, fft_length=512, power=2.0, center=False, preemphasis=0.97,
                        mel_filters=mel, log_mel="log", mel_floor=1.192092955078125e-07,
                        remove_dc_offset=True).T
    ref = np.zeros((1024, 128))
    ref[:fb.shape[0]] = fb[:1024]
    ref = (ref + 4.2677393) / (4.5689974 * 2)
    np.testing.assert_allclose(audio.ast_features(chunk)[0], ref, atol=1e-4)


def test_mcp_server_lists_tools():
    from oreille_mcp.server import build_server

    names = {t.name for t in asyncio.run(build_server().list_tools())}
    assert names == {"listen", "transcribe", "compare_voices", "spectrogram"}


@pytest.mark.skipif(not os.environ.get("OREILLE_NETWORK_TESTS"), reason="downloads models")
def test_detect_sounds_on_tone(tmp_path):
    path = tmp_path / "voice.wav"
    _voice_like(path, bursts=10)
    top, per_window = audio.detect_sounds(path)
    assert per_window and top
