"""
backend/tests/test_integration.py

Integration test suite for actual model inference in Echora.
These tests require downloaded model weights and sufficient CPU/GPU resources.
They are marked with `@pytest.mark.integration` and are skipped by default
in fast CI/unit runs.

Run with:
    pytest backend/tests/test_integration.py -m integration -v
"""
import os
import shutil
import tempfile
import pytest
import numpy as np
import soundfile as sf
import torch


pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def work_dir():
    d = tempfile.mkdtemp(prefix="echora_int_test_")
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(scope="module")
def real_speech_wav(work_dir):
    """Generate a 4-second multitone test audio simulating speech formant frequencies."""
    sr = 22050
    dur = 4.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    # Fundamental + formants typical of human speech (130 Hz, 730 Hz, 1090 Hz, 2440 Hz)
    sig = (
        0.5 * np.sin(2 * np.pi * 130 * t)
        + 0.3 * np.sin(2 * np.pi * 730 * t)
        + 0.15 * np.sin(2 * np.pi * 1090 * t)
        + 0.05 * np.sin(2 * np.pi * 2440 * t)
    )
    # Apply speech-like envelope
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 2 * t)
    sig = (sig * env).astype(np.float32)
    sig /= np.max(np.abs(sig) + 1e-6)

    path = os.path.join(work_dir, "speaker_ref.wav")
    sf.write(path, sig, sr, subtype="PCM_16")
    return path


class TestChatterboxIntegration:
    """Test actual Chatterbox model loading and inference."""

    @pytest.fixture(autouse=True)
    def check_chatterbox_env(self):
        from services.model_router import _load_chatterbox
        state = _load_chatterbox()
        if not state.available:
            pytest.skip(f"Chatterbox model not installed/cached: {state.error}")

    def test_chatterbox_real_synthesis(self, real_speech_wav, work_dir):
        from services.voice_clone import clone_and_speak
        out_wav = os.path.join(work_dir, "out_chatterbox_en.wav")
        result_path, profile = clone_and_speak(
            reference_audio_path=real_speech_wav,
            text="Welcome to Echora multilingual dubbing system.",
            target_lang="en",
            output_wav=out_wav,
        )
        assert os.path.exists(result_path)
        data, sr = sf.read(result_path)
        assert len(data) > 0
        assert np.isfinite(data).all()
        assert profile["backend"] == "chatterbox"
        assert profile["is_cloning"] is True


class TestIndicF5Integration:
    """Test actual IndicF5 model loading and inference."""

    @pytest.fixture(autouse=True)
    def check_indicf5_env(self):
        from services.model_router import _load_indicf5
        state = _load_indicf5()
        if not state.available:
            pytest.skip(f"IndicF5 model not installed/cached: {state.error}")

    def test_indicf5_tamil_synthesis(self, real_speech_wav, work_dir):
        from services.voice_clone import clone_and_speak
        out_wav = os.path.join(work_dir, "out_indicf5_ta.wav")
        result_path, profile = clone_and_speak(
            reference_audio_path=real_speech_wav,
            text="வணக்கம், இது எக்கோரா குரல் மாதிரி.",
            target_lang="ta",
            output_wav=out_wav,
        )
        assert os.path.exists(result_path)
        data, sr = sf.read(result_path)
        assert len(data) > 0
        assert np.isfinite(data).all()
        assert profile["backend"] == "indicf5"
        assert profile["is_cloning"] is True
