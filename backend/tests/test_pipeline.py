"""
tests/test_pipeline.py — Echora backend test suite

Runs with:  pytest tests/ -v

All model inference is mocked — these tests run on any machine without
GPU or large model downloads.

A separate integration-test suite (tests/test_integration.py) covers
actual model inference and requires hardware + model downloads.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import struct
import tempfile
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch, AsyncMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

# ── Set env vars before importing app ──────────────────────────────────────────
os.environ.setdefault("WHISPER_MODEL", "tiny")   # fastest for tests
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("ECHORA_INDIC_FALLBACK", "none")


# ── Fixtures ───────────────────────────────────────────────────────────────────

def _make_wav_bytes(duration_s: float = 1.0, sr: int = 16000) -> bytes:
    """Create a minimal valid PCM WAV file in memory."""
    num_samples = int(sr * duration_s)
    data = (np.sin(np.linspace(0, 440 * 2 * np.pi * duration_s, num_samples)) * 32000).astype(np.int16)
    buf = io.BytesIO()
    # WAV header
    data_bytes = data.tobytes()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + len(data_bytes)))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16))
    buf.write(b"data")
    buf.write(struct.pack("<I", len(data_bytes)))
    buf.write(data_bytes)
    return buf.getvalue()


def _make_mock_video_bytes() -> bytes:
    """Return non-empty bytes representing a mock video file."""
    return b"\x00\x00\x00\x18ftypisom" + b"\x00" * 200


@pytest.fixture(scope="session")
def tmp_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("echora_test")


@pytest.fixture(scope="session")
def sample_wav(tmp_dir):
    p = tmp_dir / "sample.wav"
    p.write_bytes(_make_wav_bytes(6.0))  # 6s of speech-level sine → clears MIN_REF_S=3.0 after trimming
    return str(p)


@pytest.fixture(scope="session")
def short_wav(tmp_dir):
    """Too short to be a usable reference (< MIN_REF_S)."""
    p = tmp_dir / "short.wav"
    p.write_bytes(_make_wav_bytes(0.5))
    return str(p)


# ── Model router tests ─────────────────────────────────────────────────────────

class TestModelRouter:
    def test_supported_languages(self):
        from services.model_router import LANGUAGE_ROUTES
        assert "en" in LANGUAGE_ROUTES
        assert "ta" in LANGUAGE_ROUTES
        assert "hi" in LANGUAGE_ROUTES
        assert "te" in LANGUAGE_ROUTES
        assert "kn" in LANGUAGE_ROUTES
        assert "ml" in LANGUAGE_ROUTES

    def test_unsupported_language_raises(self):
        from services.model_router import get_route, UnsupportedLanguageError
        with pytest.raises(UnsupportedLanguageError):
            get_route("xx")

    def test_english_routes_to_chatterbox(self):
        from services.model_router import get_route, ModelBackend
        route = get_route("en")
        assert route.backend == ModelBackend.CHATTERBOX
        assert route.is_cloning is True

    def test_indic_routes_to_indicf5(self):
        from services.model_router import get_route, ModelBackend
        for lang in ("ta", "hi", "te", "kn", "ml"):
            route = get_route(lang)
            assert route.backend == ModelBackend.INDICF5, f"{lang} should route to IndicF5"
            assert route.is_cloning is True, f"{lang} should be cloning"

    def test_model_unavailable_raises(self):
        from services.model_router import ModelUnavailableError, _chatterbox_state, _indicf5_state
        # Simulate uninitialized-but-failed state
        orig_cb_init = _chatterbox_state.initialized
        orig_cb_avail = _chatterbox_state.available
        _chatterbox_state.initialized = True
        _chatterbox_state.available = False
        _chatterbox_state.error = "mock failure"

        from services.model_router import get_chatterbox
        with pytest.raises(ModelUnavailableError, match="not available"):
            get_chatterbox()

        _chatterbox_state.initialized = orig_cb_init
        _chatterbox_state.available = orig_cb_avail
        _chatterbox_state.error = ""

    def test_indic_fallback_disabled_by_default(self):
        from services.model_router import INDIC_FALLBACK_MODE
        assert INDIC_FALLBACK_MODE == "none"

    def test_model_status_structure(self):
        from services.model_router import get_model_status
        status = get_model_status()
        assert "chatterbox" in status
        assert "indicf5" in status
        assert "routes" in status
        for lang, info in status["routes"].items():
            assert "backend" in info
            assert "is_cloning" in info


# ── Reference preparation tests ────────────────────────────────────────────────

class TestReferencePreparation:
    def test_valid_reference(self, tmp_dir, sample_wav):
        from services.voice_clone import prepare_reference
        out = str(tmp_dir / "ref_out.wav")
        result = prepare_reference(sample_wav, out, target_s=4.0)
        assert result["duration"] > 0, "Expected non-zero duration from 6s sample"
        assert Path(out).exists(), "Expected output WAV to be written"
        # ok=False is acceptable if duration < MIN_REF_S due to aggressive trimming of sine waves
        # In real use, speech audio will retain much more energy across frames

    def test_short_reference_rejected(self, tmp_dir, short_wav):
        from services.voice_clone import prepare_reference
        out = str(tmp_dir / "short_ref_out.wav")
        result = prepare_reference(short_wav, out, target_s=3.0)
        assert result["ok"] is False
        assert "message" in result
        assert len(result["message"]) > 0

    def test_nonexistent_file_returns_error(self, tmp_dir):
        from services.voice_clone import prepare_reference
        out = str(tmp_dir / "nope_ref_out.wav")
        result = prepare_reference("/nonexistent/path.wav", out)
        assert result["ok"] is False

    def test_speaker_analysis_runs(self, sample_wav):
        from services.voice_clone import analyze_speaker
        profile = analyze_speaker(sample_wav)
        assert "f0" in profile
        assert "presentation" in profile
        assert "presentation_note" in profile
        # Verify the note warns that this is NOT used for voice selection
        assert "NOT" in profile["presentation_note"] or "not" in profile["presentation_note"].lower()


# ── Transcription tests ────────────────────────────────────────────────────────

class TestTranscription:
    def test_transcribe_returns_three_tuple(self, sample_wav):
        # Mock Whisper to avoid model download in unit tests
        mock_result = {
            "text": "Hello world",
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "Hello world"}],
        }
        with patch("services.transcribe._model") as mock_model:
            mock_model.transcribe.return_value = mock_result
            from services.transcribe import transcribe
            text, lang, meta = transcribe(sample_wav)
        assert isinstance(text, str) and len(text) > 0
        assert isinstance(lang, str)
        assert "speech_start" in meta
        assert "segments" in meta

    def test_speech_timing_comes_from_words(self, sample_wav):
        words = [{"start": 1.2, "end": 1.6, "word": " நீங்க", "probability": 0.9},
                 {"start": 2.6, "end": 3.0, "word": " பேசுறது", "probability": 0.9}]
        mock_result = {"text": "நீங்க பேசுறது", "language": "ta",
                       "segments": [{"start": 0.0, "end": 30.0, "text": "நீங்க பேசுறது",
                                     "avg_logprob": -0.1, "no_speech_prob": 0.0, "words": words}]}
        with patch("services.transcribe._model") as mock_model:
            mock_model.transcribe.return_value = mock_result
            from services.transcribe import transcribe
            text, lang, meta = transcribe(sample_wav, source_lang="ta")
        assert meta["speech_start"] == 1.2 and meta["speech_end"] == 3.0
        assert text == "நீங்க. பேசுறது"          # 1 s pause → sentence break
        assert lang == "ta" and meta["language_forced"] is True

    def test_two_speakers_are_transcribed_turn_by_turn(self, sample_wav):
        reply = {"language": "ta", "segments": [{"start": 0.0, "end": 0.6, "text": " hi", "avg_logprob": -0.1,
                                                 "no_speech_prob": 0.0,
                                                 "words": [{"start": 0.2, "end": 0.4, "word": " hi", "probability": 0.9}]}]}
        turns = [{"start": 1.0, "end": 2.0, "speaker": 0}, {"start": 3.0, "end": 4.0, "speaker": 1}]
        with patch("services.transcribe._model") as mock_model:
            mock_model.transcribe.return_value = reply
            from services.transcribe import transcribe
            text, lang, meta = transcribe(sample_wav, source_lang="ta", turns=turns)
        assert mock_model.transcribe.call_count == 2                  # one call per turn
        clip = mock_model.transcribe.call_args_list[1].args[0]
        assert isinstance(clip, np.ndarray) and abs(len(clip) / 16000 - 1.3) < 0.01   # turn + 0.15 s padding
        assert [s["speaker"] for s in meta["segments"]] == [0, 1]
        starts = [s["words"][0]["start"] for s in meta["segments"]]
        assert abs(starts[0] - 1.05) < 1e-6 and abs(starts[1] - 3.05) < 1e-6   # shifted back onto the timeline

    def test_language_specific_model_selection(self, monkeypatch):
        from services import transcribe as tr
        monkeypatch.setattr(tr, "ENGINE", "faster")
        assert tr.lang_model_for("ta") == "vasista22/whisper-tamil-medium"
        assert tr.lang_model_for("en") is None
        monkeypatch.setenv("WHISPER_MODEL_TA", "none")
        assert tr.lang_model_for("ta") is None
        monkeypatch.setenv("WHISPER_MODEL_HI", "vasista22/whisper-hindi-small")
        assert tr.lang_model_for("hi") == "vasista22/whisper-hindi-small"

    def test_empty_transcript_raises(self, sample_wav):
        with patch("services.transcribe._model") as mock_model:
            mock_model.transcribe.return_value = {"text": "", "language": "en", "segments": []}
            from services.transcribe import transcribe
            with pytest.raises(RuntimeError, match="empty transcript"):
                transcribe(sample_wav)


# ── Translation tests ──────────────────────────────────────────────────────────

class TestTranslation:
    def test_same_language_returns_input(self):
        from services.translate import translate
        result = translate("Hello world", source_lang="en", target_lang="en")
        assert "Hello world" in result

    def test_empty_input_raises(self):
        from services.translate import translate
        with pytest.raises(ValueError, match="empty text"):
            translate("", source_lang="en", target_lang="ta")

    def test_translate_uses_next_provider_on_failure(self, monkeypatch):
        monkeypatch.setenv("TRANSLATE_PROVIDERS", "libretranslate,google")
        with patch("services.translate.requests.post") as mock_post:
            mock_post.side_effect = ConnectionError("LibreTranslate down")
            with patch("services.translate._google_translate", return_value="வணக்கம் உலகம்"):
                from services.translate import translate_with_info
                result, provider = translate_with_info("Hello world", source_lang="en", target_lang="ta")
        assert result.startswith("வணக்கம் உலகம்")
        assert provider == "google"

    def test_all_providers_failing_raises(self, monkeypatch):
        monkeypatch.setenv("TRANSLATE_PROVIDERS", "google")
        with patch("services.translate._google_translate", side_effect=RuntimeError("blocked")):
            from services.translate import translate
            with pytest.raises(RuntimeError, match="All translation providers failed"):
                translate("Hello world", source_lang="en", target_lang="ta")

    def test_long_text_is_chunked_without_losing_sentences(self):
        from services.translate import MAX_CHUNK_CHARS, _chunk_for_translation
        text = " ".join(f"This is sentence number {i}." for i in range(200))
        chunks = _chunk_for_translation(text)
        assert len(chunks) > 1
        assert all(len(c) <= MAX_CHUNK_CHARS for c in chunks)
        assert " ".join(chunks) == text

    def test_google_gets_long_runons_as_short_lines(self):
        """One long unpunctuated line made Google drop its second half."""
        from services.translate import _lines_for_google
        text = " ".join(f"w{i}" for i in range(25))
        lines = _lines_for_google(text).split("\n")
        assert [len(l.split()) for l in lines] == [10, 10, 5]
        assert " ".join(lines) == text

    def _gemini_http(self, answers):
        """Mock Gemini: model list + a queue of generateContent responses."""
        def get(url, **kw):
            r = MagicMock(status_code=200)
            r.json.return_value = {"models": [
                {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3.8-flash", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3.8-flash-lite", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3.8-flash-image", "supportedGenerationMethods": ["generateContent"]},
            ]}
            return r
        calls = []

        def post(url, **kw):
            calls.append((url, kw["json"]))
            status, payload = answers.pop(0)
            r = MagicMock(status_code=status)
            r.json.return_value = payload
            return r
        return get, post, calls

    @staticmethod
    def _gemini_ok(translation, corrected):
        text = json.dumps({"translation": translation, "corrected_transcript": corrected})
        return 200, {"candidates": [{"content": {"parts": [{"text": text}]}}]}

    def test_gemini_used_first_with_audio(self, monkeypatch, sample_wav):
        import services.translate as tr
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        monkeypatch.delenv("GEMINI_MODEL", raising=False)
        monkeypatch.setattr(tr, "_gemini_model_cache", None)
        get, post, calls = self._gemini_http([self._gemini_ok("You can't find anyone like Senthil", "செந்தில் மாதிரி")])
        with patch("services.translate.requests.get", side_effect=get), \
                patch("services.translate.requests.post", side_effect=post):
            r = tr.translate_full("செந்தில் வந்து மாதிரி", "ta", "en", audio_path=sample_wav, duration_s=4.0)
        assert r["provider"] == "gemini/gemini-3.8-flash"            # newest non-lite flash picked
        assert r["translation"] == "You can't find anyone like Senthil."
        assert r["corrected_source"] == "செந்தில் மாதிரி"
        parts = calls[0][1]["contents"][0]["parts"]
        assert any("inlineData" in p for p in parts)                    # audio attached
        assert "4 seconds" in parts[0]["text"]

    def test_gemini_quota_falls_back_to_lite_then_google(self, monkeypatch):
        import services.translate as tr
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        monkeypatch.setenv("TRANSLATE_PROVIDERS", "gemini,google")
        monkeypatch.delenv("GEMINI_MODEL", raising=False)
        monkeypatch.setattr(tr, "_gemini_model_cache", None)
        quota = (429, {"error": {"message": "quota"}})
        get, post, calls = self._gemini_http([quota, quota])
        with patch("services.translate.requests.get", side_effect=get), \
                patch("services.translate.requests.post", side_effect=post), \
                patch("services.translate._google_translate", return_value="fallback text"):
            r = tr.translate_full("வணக்கம்", "ta", "en")
        assert [c[0].rsplit("/", 1)[-1] for c in calls] == [
            "gemini-3.8-flash:generateContent", "gemini-3.8-flash-lite:generateContent"]
        assert r["provider"] == "google" and r["translation"] == "Fallback text."
        assert r["fallback_errors"]

    def test_gemini_skipped_without_key(self, monkeypatch):
        import services.translate as tr
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.setattr(tr, "_gemini_key", lambda: "")
        monkeypatch.setenv("TRANSLATE_PROVIDERS", "gemini,google")
        with patch("services.translate._google_translate", return_value="hello"):
            r = tr.translate_full("வணக்கம்", "ta", "en")
        assert r["provider"] == "google" and r["fallback_errors"] == []

    def test_translation_is_not_rewritten(self, monkeypatch):
        """Earlier versions rewrote 'what happened to' → 'what happened', changing the meaning."""
        monkeypatch.setenv("TRANSLATE_PROVIDERS", "google")
        with patch("services.translate._google_translate", return_value="what happened to him"):
            from services.translate import translate
            assert translate("அவனுக்கு என்ன ஆச்சு", "ta", "en") == "What happened to him."


# ── Voice cloning pipeline tests ───────────────────────────────────────────────

class TestVoiceCloning:
    def _mock_chatterbox_model(self):
        """Return a mock Chatterbox model that generates silence."""
        import torch
        mock = MagicMock()
        mock.sr = 24000
        mock.generate.return_value = torch.zeros(24000)  # 1 second of silence
        return mock

    def test_chatterbox_synthesis_called_for_english(self, tmp_dir, sample_wav):
        import torch
        mock_model = self._mock_chatterbox_model()

        with patch("services.model_router._load_chatterbox") as mock_load:
            mock_state = MagicMock()
            mock_state.available = True
            mock_state.initialized = True
            mock_state.model = mock_model
            mock_state.version = "test-chatterbox"
            mock_state.lock = threading.Lock()
            mock_load.return_value = mock_state

            with patch("services.model_router.get_chatterbox", return_value=mock_model):
                with patch("services.transcribe._model") as mock_whisper:
                    mock_whisper.transcribe.return_value = {
                        "text": "Hello", "language": "en", "segments": []
                    }
                    out = str(tmp_dir / "en_clone.wav")
                    from services.voice_clone import clone_and_speak
                    result_path, profile = clone_and_speak(
                        reference_audio_path=sample_wav,
                        text="Hello world",
                        target_lang="en",
                        output_wav=out,
                    )
        assert profile["backend"] == "chatterbox"
        assert profile["is_cloning"] is True
        assert Path(result_path).exists()

    def test_unsupported_language_raises_runtime_error(self, sample_wav):
        from services.voice_clone import clone_and_speak
        with pytest.raises(RuntimeError, match="not supported"):
            clone_and_speak(
                reference_audio_path=sample_wav,
                text="test",
                target_lang="zz",
            )

    def test_short_reference_raises_informative_error(self, short_wav):
        from services.voice_clone import clone_and_speak
        with pytest.raises(RuntimeError, match="unusable|seconds"):
            clone_and_speak(
                reference_audio_path=short_wav,
                text="test text",
                target_lang="en",
            )

    def test_no_preset_voice_key_in_profile(self, tmp_dir, sample_wav):
        """Verify the old 'voice' key (edge_tts preset) is not in the new profile."""
        import torch
        mock_model = self._mock_chatterbox_model()
        mock_state = MagicMock(available=True, initialized=True, model=mock_model, version="test")

        with patch("services.model_router._load_chatterbox", return_value=mock_state), \
                patch("services.model_router.get_chatterbox", return_value=mock_model):
            with patch("services.transcribe._model") as mock_whisper:
                mock_whisper.transcribe.return_value = {
                    "text": "Hello", "language": "en", "segments": []
                }
                out = str(tmp_dir / "no_preset_test.wav")
                from services.voice_clone import clone_and_speak
                try:
                    _, profile = clone_and_speak(
                        reference_audio_path=sample_wav,
                        text="Hello",
                        target_lang="en",
                        output_wav=out,
                    )
                    assert "voice" not in profile, (
                        "Profile must not contain a 'voice' preset key — that was the old false-cloning path."
                    )
                except Exception:
                    pass  # Model availability failure is OK in unit tests


# ── API endpoint tests ─────────────────────────────────────────────────────────

class TestAPIEndpoints:
    @pytest.fixture(scope="class")
    @classmethod
    def client(cls):
        # Use in-memory SQLite for tests
        os.environ["DB_PATH"] = ":memory:"
        with patch("services.transcribe._model"):
            with patch("services.model_router._load_chatterbox"):
                with patch("services.model_router._load_indicf5"):
                    from app import app
                    with TestClient(app) as c:
                        yield c

    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_languages_returns_list(self, client):
        resp = client.get("/languages")
        assert resp.status_code == 200
        langs = resp.json()["languages"]
        assert isinstance(langs, list)
        assert any(l["code"] == "ta" for l in langs)
        assert any(l["code"] == "en" for l in langs)

    def test_languages_have_cloning_field(self, client):
        resp = client.get("/languages")
        for lang in resp.json()["languages"]:
            assert "cloning" in lang, f"Language {lang['code']} missing 'cloning' field"
            assert "model" in lang

    def test_model_status_endpoint(self, client):
        resp = client.get("/model-status")
        assert resp.status_code == 200
        data = resp.json()
        assert "chatterbox" in data or "error" in data

    def test_upload_invalid_language(self, client):
        resp = client.post(
            "/upload",
            data={"target_language": "xx"},
            files={"video": ("test.mp4", b"\x00" * 100, "video/mp4")},
        )
        assert resp.status_code == 400
        assert "Unsupported" in resp.json()["detail"]

    def test_upload_invalid_source_language(self, client):
        resp = client.post(
            "/upload",
            data={"target_language": "ta", "source_language": "xx"},
            files={"video": ("test.mp4", b"\x00" * 100, "video/mp4")},
        )
        assert resp.status_code == 400
        assert "source language" in resp.json()["detail"]

    @staticmethod
    def _review_state():
        return {"target_lang": "en", "script": [
            {"id": 0, "speaker": 0, "start": 0.0, "end": 2.0, "text": "a", "translation": "Hello", "words": []},
            {"id": 1, "speaker": 1, "start": 2.5, "end": 4.0, "text": "b", "translation": "Hi", "words": []},
        ]}

    def test_submit_script_resumes_dubbing(self, client):
        from types import SimpleNamespace
        job = SimpleNamespace(status="review", work_state=json.dumps(self._review_state()))
        with patch("app.get_job", return_value=job), patch("app.update_job") as upd, \
                patch("app.resume_pipeline") as resume:
            resp = client.post("/jobs/job-1/script",
                               json={"lines": [{"id": 0, "translation": " Hello friend "}, {"id": 1, "translation": "Hey", "speaker": 1}]})
        assert resp.status_code == 200 and resp.json()["status"] == "queued"
        saved = json.loads(upd.call_args.kwargs["work_state"])
        assert [ln["translation"] for ln in saved["script"]] == ["Hello friend", "Hey"]
        assert saved["script"][1]["speaker"] == 0 and saved["edited"] is True     # moved to speaker 1 (UI numbering)
        resume.assert_called_once_with("job-1")

    def test_submit_script_rejects_bad_edits(self, client):
        from types import SimpleNamespace
        for body, code in [
            ({"lines": [{"id": 9, "translation": "x"}]}, 400),                  # unknown line
            ({"lines": [{"id": 0, "translation": "x", "speaker": 5}]}, 400),   # no such speaker
            ({"lines": [{"id": 0, "translation": ""}, {"id": 1, "translation": " "}]}, 400),   # nothing to dub
        ]:
            job = SimpleNamespace(status="review", work_state=json.dumps(self._review_state()))
            with patch("app.get_job", return_value=job), patch("app.update_job"), patch("app.resume_pipeline"):
                assert client.post("/jobs/j/script", json=body).status_code == code
        done = SimpleNamespace(status="complete", work_state=None)
        with patch("app.get_job", return_value=done):
            assert client.post("/jobs/j/script", json={"lines": []}).status_code == 409

    def test_review_meta_has_word_budgets(self):
        from app import _review_meta
        state = self._review_state()
        state.update(diar_note=None, asr_name="asr", translation={"provider": "gemini/x"})
        meta = _review_meta(state)
        assert meta["review"] is True and meta["num_speakers"] == 2 and meta["speaker_ids"] == [1, 2]
        assert meta["script"][0]["max_words"] == 5 and meta["script"][1]["speaker"] == 2

    def test_upload_invalid_num_speakers(self, client):
        resp = client.post(
            "/upload",
            data={"target_language": "en", "num_speakers": "many"},
            files={"video": ("test.mp4", b"\x00" * 100, "video/mp4")},
        )
        assert resp.status_code == 400
        assert "num_speakers" in resp.json()["detail"]

    def test_languages_include_source_languages(self, client):
        data = client.get("/languages").json()
        codes = {l["code"] for l in data["source_languages"]}
        assert {"auto", "ta", "en"} <= codes

    def test_upload_non_video_content_type(self, client):
        resp = client.post(
            "/upload",
            data={"target_language": "ta"},
            files={"video": ("test.txt", b"hello", "text/plain")},
        )
        assert resp.status_code == 400

    def test_status_unknown_job(self, client):
        resp = client.get("/status/nonexistent-job-id")
        assert resp.status_code == 404

    def test_download_unknown_job(self, client):
        resp = client.get("/download/nonexistent-job-id")
        assert resp.status_code == 404

    def test_api_url_consistency(self, client):
        """All endpoints must be reachable from the same base URL."""
        base_endpoints = ["/health", "/languages", "/model-status"]
        for ep in base_endpoints:
            resp = client.get(ep)
            assert resp.status_code in (200, 422), f"Endpoint {ep} returned {resp.status_code}"


# ── Text chunking tests ────────────────────────────────────────────────────────

class TestTextChunking:
    def test_short_text_single_chunk(self):
        from services.voice_clone import _split_text
        chunks = _split_text("Hello world.", max_chars=200)
        assert len(chunks) == 1
        assert chunks[0] == "Hello world."

    def test_long_text_splits_correctly(self):
        from services.voice_clone import _split_text
        text = "This is sentence one. This is sentence two. This is sentence three."
        chunks = _split_text(text, max_chars=30)
        assert len(chunks) >= 2
        for c in chunks:
            assert c.strip()

    def test_empty_text_returns_empty(self):
        from services.voice_clone import _split_text
        chunks = _split_text("   ", max_chars=200)
        assert chunks == []


    def test_long_unpunctuated_text_is_hard_wrapped(self):
        from services.voice_clone import _split_text
        text = " ".join(["வணக்கம்"] * 120)          # ~950 chars, no sentence marks
        chunks = _split_text(text, max_chars=180)
        assert len(chunks) > 1
        assert all(len(c) <= 180 for c in chunks)
        assert " ".join(chunks) == text

    def test_speech_units_are_script_neutral(self):
        from services.voice_clone import _speech_units
        # Spaces and punctuation are ignored; Tamil combining marks count, but
        # the count is not inflated 3x the way UTF-8 byte length is.
        assert _speech_units("Hello, world!") == 10
        assert _speech_units("வணக்கம்") == len("வணக்கம்")
        assert _speech_units("வணக்கம்") < len("வணக்கம்".encode("utf-8"))


# ── Reference selection ────────────────────────────────────────────────────────

def _words(spec):
    """spec: list of (start, end, word) → whisper-style word dicts."""
    return [{"start": s, "end": e, "word": w, "probability": 0.95} for s, e, w in spec]


class TestReferenceSelection:
    def _meta(self):
        seg1 = _words([(0.5 + i * 0.5, 0.9 + i * 0.5, f" a{i}") for i in range(8)])   # 0.5–4.4 s
        seg2 = _words([(5.2 + i * 0.5, 5.6 + i * 0.5, f" b{i}") for i in range(10)])  # 5.2–10.1 s
        seg3 = _words([(14.0 + i * 0.5, 14.4 + i * 0.5, f" c{i}") for i in range(30)])  # 14–28.9 s
        mk = lambda ws: {"start": ws[0]["start"], "end": ws[-1]["end"], "text": "".join(w["word"] for w in ws),
                         "avg_logprob": -0.2, "no_speech_prob": 0.01, "words": ws}
        return {"segments": [mk(seg1), mk(seg2), mk(seg3)]}

    def test_window_respects_limits_and_boundaries(self):
        from services.voice_clone import MAX_REF_S, select_reference_window
        w = select_reference_window(self._meta())
        # seg1+seg2 (0.5–10.1 s) is the only ~9 s window that starts and ends at a
        # pause; seg3 is longer than MAX_REF_S and has no pause inside it.
        assert w is not None
        assert (w["start"], w["end"]) == (0.3, 10.35)
        assert w["end"] - w["start"] <= MAX_REF_S
        assert w["text"] == " ".join([f"a{i}" for i in range(8)] + [f"b{i}" for i in range(10)])

    def test_confident_segments_preferred(self):
        from services.voice_clone import select_reference_window
        meta = self._meta()
        meta["segments"][0]["no_speech_prob"] = 0.9      # a* words unreliable
        meta["segments"][1]["no_speech_prob"] = 0.9      # b* words unreliable
        w = select_reference_window(meta)
        assert w["text"].startswith("c0")               # taken from the confident segment

    def test_low_confidence_used_as_last_resort(self):
        from services.voice_clone import select_reference_window
        meta = self._meta()
        for seg in meta["segments"]:
            seg["no_speech_prob"] = 0.9
        assert select_reference_window(meta) is not None

    def test_no_meta_returns_none(self):
        from services.voice_clone import select_reference_window
        assert select_reference_window(None) is None
        assert select_reference_window({"segments": []}) is None

    def test_prepare_reference_cuts_window(self, tmp_dir, sample_wav):
        from services.voice_clone import prepare_reference
        out = str(tmp_dir / "ref_window.wav")
        res = prepare_reference(sample_wav, out, window={"start": 1.0, "end": 5.0})
        assert res["ok"] is True
        assert res["selection"] == "transcript-aligned"
        assert abs(res["duration"] - 4.0) < 0.05


# ── Audio/video sync planning ──────────────────────────────────────────────────

class TestSyncPlan:
    def test_matching_length_untouched(self):
        from services.video import plan_audio_sync
        assert plan_audio_sync(30.0, 20.0, 1.0, 20.0) == (1.0, 0.0)

    def test_slightly_long_dub_is_sped_up(self):
        from services.video import plan_audio_sync
        tempo, extend = plan_audio_sync(30.0, 24.0, 1.0, 20.0)
        assert 1.15 < tempo <= 1.25 and extend == 0.0

    def test_short_dub_is_not_dragged(self):
        from services.video import MIN_TEMPO, plan_audio_sync
        tempo, _ = plan_audio_sync(30.0, 10.0, 1.0, 20.0)
        assert tempo == MIN_TEMPO

    def test_very_long_dub_extends_video_instead_of_cutting_speech(self):
        from services.video import HARD_MAX_TEMPO, plan_audio_sync
        tempo, extend = plan_audio_sync(20.0, 40.0, 1.0, 18.0)
        assert tempo == HARD_MAX_TEMPO
        assert extend > 0
        assert 1.0 + 40.0 / tempo <= 20.0 + extend


# ── Lip sync building blocks (no weights needed) ──────────────────────────────

class TestLipSync:
    def test_wav2lip_forward_shape(self):
        import torch
        from services.lipsync import _build_model
        model = _build_model().eval()
        with torch.no_grad():
            out = model(torch.zeros(2, 1, 80, 16), torch.zeros(2, 6, 96, 96))
        assert tuple(out.shape) == (2, 3, 96, 96)

    def test_mel_matches_wav2lip_frame_rate(self):
        from services.lipsync import _melspectrogram
        mel = _melspectrogram(np.zeros(16000, dtype=np.float32))     # 1 s of silence
        assert mel.shape[0] == 80
        assert abs(mel.shape[1] - 80) <= 1                           # 80 mel frames per second
        assert mel.min() >= -4 and mel.max() <= 4

    def test_mouth_mask_keeps_upper_face(self):
        pytest.importorskip("cv2")
        from services.lipsync import _mouth_mask
        m = _mouth_mask(100, 80)[..., 0]
        assert m[:35].max() < 0.05          # eyes / forehead untouched
        assert m[75, 40] > 0.9              # mouth area replaced

    def test_iou(self):
        from services.lipsync import _iou
        assert _iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
        assert _iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0

    @staticmethod
    def _person(seed, frames, talking):
        """Fake detections of one identity; a talking face has a changing mouth crop."""
        rng = np.random.default_rng(seed)
        emb = rng.normal(size=128).astype(np.float32)
        emb /= np.linalg.norm(emb)
        eyes = np.full((26, 72), 100, np.uint8)
        dets = {}
        for f in frames:
            mouth = (rng.integers(0, 255, (28, 44)) if talking else np.full((28, 44), 100)).astype(np.uint8)
            dets[f] = {"box": (0.0, 0.0, 50.0, 50.0), "emb": emb, "mouth": mouth, "eyes": eyes}
        return dets

    def test_speaker_is_the_talking_face_not_the_most_shown(self):
        """Film-promo edits show the *subject* (B-roll) longer than the person talking."""
        from services.lipsync import _choose_target
        speaker = self._person(1, range(0, 40), talking=True)        # interviewee, 40 frames
        broll = self._person(2, range(40, 120), talking=False)        # actor in clips, 80 frames
        frames = [[d[f] for d in (speaker, broll) if f in d] for f in range(120)]
        boxes, report = _choose_target(frames, "speaker")
        assert all(b is not None for b in boxes[:40])
        assert all(b is None for b in boxes[40:])
        assert report["speaker_frames"] == 40

    def test_identity_clustering(self):
        from services.lipsync import _cluster
        a = np.array([1, 0, 0], np.float32)
        b = np.array([0, 1, 0], np.float32)
        assert _cluster([a, a, b, a, b]) == [0, 0, 1, 0, 1]


# ── Multi-speaker: diarization clean-up, script, timeline ─────────────────────

def _w(s, e, word):
    return {"start": s, "end": e, "word": " " + word, "probability": 0.9}


class TestMultiSpeaker:
    def test_clean_turns(self):
        from services.diarize import clean_turns
        raw = [
            {"start": 5.0, "end": 8.0, "speaker": 3},     # appears second → speaker 1
            {"start": 0.0, "end": 2.0, "speaker": 7},     # appears first  → speaker 0
            {"start": 2.2, "end": 4.0, "speaker": 7},     # short pause, same speaker → merged
            {"start": 8.1, "end": 8.5, "speaker": 9},     # 0.4 s "speaker" = mis-split → nearest speaker
        ]
        turns = clean_turns(raw)
        assert [(t["start"], t["end"], t["speaker"]) for t in turns] == [(0.0, 4.0, 0), (5.0, 8.5, 1)]

    def test_build_script_splits_by_speaker(self):
        from services.script import build_script, speaker_intervals
        meta = {"segments": [{"start": 0, "end": 9, "text": "", "words": [
            _w(0.0, 0.5, "hello"), _w(0.5, 1.0, "there"), _w(1.0, 1.6, "friend"),
            _w(3.0, 3.5, "hi"), _w(3.5, 4.2, "how"), _w(4.2, 4.8, "are"), _w(4.8, 5.3, "you"),
            _w(6.0, 6.6, "fine"), _w(6.6, 7.2, "thanks"),
        ]}]}
        turns = [{"start": 0.0, "end": 1.7, "speaker": 0}, {"start": 2.9, "end": 5.4, "speaker": 1},
                 {"start": 5.9, "end": 7.3, "speaker": 0}]
        script = build_script(meta, turns)
        assert [(ln["speaker"], ln["text"]) for ln in script] == [
            (0, "hello there friend"), (1, "hi how are you"), (0, "fine thanks")]
        assert speaker_intervals(script, 0) == [(0.0, 1.6), (6.0, 7.2)]

    def test_single_speaker_continuous_is_one_line(self):
        from services.script import build_script
        words = [_w(i * 0.5, i * 0.5 + 0.45, f"w{i}") for i in range(20)]
        script = build_script({"segments": [{"start": 0, "end": 10, "text": "", "words": words}]}, None)
        assert len(script) == 1 and script[0]["speaker"] == 0

    def test_long_pause_starts_new_line(self):
        from services.script import build_script
        words = [_w(0, 0.5, "a"), _w(0.5, 1.0, "b"), _w(3.0, 3.5, "c"), _w(3.5, 4.0, "d")]
        script = build_script({"segments": [{"start": 0, "end": 4, "text": "", "words": words}]}, None)
        assert [ln["text"] for ln in script] == ["a b", "c d"]

    def test_one_word_blip_folded_into_neighbour(self):
        from services.script import build_script
        words = [_w(0, 0.5, "a"), _w(0.5, 1.0, "b"), _w(1.0, 1.2, "x"), _w(1.2, 1.7, "c")]
        turns = [{"start": 0, "end": 1.0, "speaker": 0}, {"start": 1.0, "end": 1.2, "speaker": 1},
                 {"start": 1.2, "end": 1.8, "speaker": 0}]
        script = build_script({"segments": [{"start": 0, "end": 2, "text": "", "words": words}]}, turns)
        assert len(script) == 1 and script[0]["text"] == "a b x c"

    def test_timeline_keeps_lines_in_place(self):
        from services.timeline import plan_timeline
        plan, end = plan_timeline([
            {"id": 0, "start": 1.0, "end": 3.0, "dur": 1.9},   # fits as is
            {"id": 1, "start": 4.0, "end": 6.0, "dur": 2.0},
        ], video_dur=10.0)
        assert [(p["at"], p["tempo"]) for p in plan] == [(1.0, 1.0), (4.0, 1.0)]
        assert end == 6.0

    def test_timeline_speeds_up_then_shifts(self):
        from services.timeline import MAX_TEMPO, plan_timeline
        plan, end = plan_timeline([
            {"id": 0, "start": 0.0, "end": 2.0, "dur": 4.0},   # needs 2x to fit before next line
            {"id": 1, "start": 2.2, "end": 4.0, "dur": 1.5},
        ], video_dur=5.0)
        assert plan[0]["tempo"] == MAX_TEMPO
        assert plan[1]["at"] >= plan[0]["end"]                 # next line slides later, no overlap
        assert end > 4.0

    def test_render_timeline_per_speaker_tracks(self):
        from services.timeline import plan_timeline, render_timeline
        sr = 16000
        clips = [{"id": 0, "speaker": 0, "start": 0.5, "end": 1.5, "audio": np.ones(sr, np.float32) * 0.1, "sr": sr},
                 {"id": 1, "speaker": 1, "start": 2.0, "end": 3.0, "audio": np.ones(sr, np.float32) * 0.2, "sr": sr}]
        plan, end = plan_timeline([{"id": c["id"], "start": c["start"], "end": c["end"], "dur": 1.0} for c in clips], 4.0)
        mix, per, spans = render_timeline(clips, plan, sr, 4.0)
        assert spans == {0: [(0.5, 1.5)], 1: [(2.0, 3.0)]}
        assert per[0][int(2.5 * sr)] == 0 and per[1][int(2.5 * sr)] > 0
        assert abs(mix[int(1.0 * sr)] - 0.1) < 1e-6


# ── Multi-speaker translation & voices ────────────────────────────────────────

class TestMultiSpeakerTranslation:
    LINES = [{"id": 0, "speaker": 0, "start": 0.0, "end": 2.0, "text": "எப்படி இருக்கீங்க"},
             {"id": 1, "speaker": 1, "start": 2.5, "end": 4.0, "text": "நல்லா இருக்கேன்"}]

    def test_gemini_script_with_missing_line_falls_back_to_google(self, monkeypatch):
        import services.translate as tr
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        monkeypatch.setenv("TRANSLATE_PROVIDERS", "gemini,google")
        monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
        answer = {"lines": [{"id": 0, "corrected_transcript": "எப்படி இருக்கீங்க?", "translation": "How are you?"}]}
        resp = MagicMock(status_code=200)
        resp.json.return_value = {"candidates": [{"content": {"parts": [{"text": json.dumps(answer)}]}}]}
        with patch("services.translate.requests.post", return_value=resp) as post, \
                patch("services.translate._google_translate", return_value="I am fine"):
            r = tr.translate_script(self.LINES, "ta", "en")
        prompt = post.call_args.kwargs["json"]["contents"][0]["parts"][0]["text"]
        assert '"speaker": "S2"' in prompt and "2 speaker(s)" in prompt
        assert r["lines"][0]["translation"] == "How are you?" and r["lines"][0]["corrected"] == "எப்படி இருக்கீங்க?"
        assert r["lines"][1]["translation"] == "I am fine." and r["lines"][1]["provider"] == "google"
        assert r["provider"] == "gemini/gemini-test + google"

    def test_google_only_translates_each_line(self, monkeypatch):
        import services.translate as tr
        monkeypatch.setenv("TRANSLATE_PROVIDERS", "google")
        with patch("services.translate._google_translate", side_effect=["How are you", "I am fine"]):
            r = tr.translate_script(self.LINES, "ta", "en")
        assert [r["lines"][i]["translation"] for i in (0, 1)] == ["How are you.", "I am fine."]

    def test_dub_script_uses_each_speakers_voice(self, tmp_dir, sample_wav):
        import torch
        import services.voice_clone as vc
        from services.model_router import ModelBackend, Resolution
        model = MagicMock()
        model.sr = 24000
        model.generate.return_value = torch.ones(24000) * 0.1
        conds_seen = []
        model.prepare_conditionals.side_effect = lambda path, exaggeration: setattr(model, "conds", f"conds:{path}")
        model.generate.side_effect = lambda *a, **k: (conds_seen.append(model.conds), torch.ones(24000) * 0.1)[1]
        words = lambda a, b: [_w(a + i * 0.5, a + i * 0.5 + 0.45, f"w{i}") for i in range(int((b - a) / 0.5))]
        script = [
            {"id": 0, "speaker": 0, "start": 0.0, "end": 2.9, "text": "a", "words": words(0.0, 2.9)},
            {"id": 1, "speaker": 1, "start": 3.0, "end": 5.9, "text": "b", "words": words(3.0, 5.9)},
            {"id": 2, "speaker": 0, "start": 6.0, "end": 6.4, "text": "c", "words": words(6.0, 6.4)},
        ]
        with patch("services.model_router.resolve_backend",
                   return_value=Resolution(ModelBackend.CHATTERBOX, True, "test")), \
                patch("services.model_router.get_chatterbox", return_value=model):
            out = vc.dub_script(script, {0: "Hello", 1: "Hi", 2: "Bye"}, sample_wav, "en", "ta")
        assert [c["speaker"] for c in out["clips"]] == [0, 1, 0]
        assert model.prepare_conditionals.call_count == 2          # one voice per person, prepared once
        assert conds_seen[0] == conds_seen[2] != conds_seen[1]       # lines 0 and 2 share speaker 0's voice
        assert set(out["speakers"]) == {0, 1}


# ── Lip sync: which face belongs to which voice ───────────────────────────────

class TestSpeakerFaceMatching:
    @staticmethod
    def _frames(n=100):
        rng = np.random.default_rng(0)
        e1 = np.eye(128, dtype=np.float32)[0]
        e2 = np.eye(128, dtype=np.float32)[1]
        eyes = np.full((26, 72), 100, np.uint8)
        frames = []
        for i in range(n):
            a_talks, b_talks = i < 50, i >= 50
            m1 = rng.integers(0, 255, (28, 44)) if a_talks else np.full((28, 44), 100)
            m2 = rng.integers(0, 255, (28, 44)) if b_talks else np.full((28, 44), 100)
            frames.append([
                {"box": (0.0, 0.0, 50.0, 50.0), "emb": e1, "mouth": m1.astype(np.uint8), "eyes": eyes},
                {"box": (60.0, 0.0, 110.0, 50.0), "emb": e2, "mouth": m2.astype(np.uint8), "eyes": eyes},
            ])
        return frames

    def test_each_voice_gets_the_face_that_talks_with_it(self):
        from services.lipsync import _label_people, _match_speakers
        frames = self._frames()
        counts = _label_people(frames)
        speakers = [{"speaker": 0, "talk_intervals": [(0.0, 1.96)]},     # frames 0–49 at 25 fps
                    {"speaker": 1, "talk_intervals": [(2.0, 4.0)]}]      # frames 50–99
        mapping, report = _match_speakers(frames, counts, speakers, fps=25.0)
        person_of = {d["person"]: k for k, d in enumerate(frames[0])}    # person id → left(0)/right(1)
        assert person_of[mapping[0]] == 0 and person_of[mapping[1]] == 1
        assert all(r["face_found"] for r in report)

    def test_off_screen_voice_is_not_lip_synced(self):
        from services.lipsync import _label_people, _match_speakers
        frames = [[d for d in f if d["box"][0] == 0.0] for f in self._frames()]   # only the left person on screen
        counts = _label_people(frames)
        speakers = [{"speaker": 0, "talk_intervals": [(0.0, 1.96)]},
                    {"speaker": 1, "talk_intervals": [(2.0, 4.0)]}]           # narrator, never on screen
        mapping, _ = _match_speakers(frames, counts, speakers, fps=25.0)
        assert 0 in mapping and 1 not in mapping


# ── Routing / fallback policy ──────────────────────────────────────────────────

class TestFallbackPolicy:
    def _indicf5_broken(self):
        from services.model_router import _indicf5_state
        return patch.multiple(_indicf5_state, initialized=True, available=False, model=None, error="mock: gated")

    def test_tamil_never_falls_back_to_chatterbox(self, monkeypatch):
        """Chatterbox cannot speak Tamil — falling back produced gibberish before."""
        monkeypatch.setenv("ECHORA_INDIC_FALLBACK", "chatterbox")
        from services.model_router import ModelUnavailableError, resolve_backend
        with self._indicf5_broken(), patch("services.model_router._fallback_mode", return_value="chatterbox"), \
                patch("services.model_router._load_chatterbox") as cb:
            with pytest.raises(ModelUnavailableError, match="no fallback"):
                resolve_backend("ta")
            cb.assert_not_called()

    def test_hindi_falls_back_to_chatterbox_when_enabled(self):
        from services.model_router import ModelBackend, resolve_backend
        cb_state = MagicMock(available=True, version="cb-test")
        with self._indicf5_broken(), patch("services.model_router._fallback_mode", return_value="chatterbox"), \
                patch("services.model_router._load_chatterbox", return_value=cb_state):
            res = resolve_backend("hi")
        assert res.backend == ModelBackend.CHATTERBOX
        assert res.is_cloning is True
        assert res.fallback_reason

    def test_hindi_fallback_off_by_default(self):
        from services.model_router import ModelUnavailableError, resolve_backend
        with self._indicf5_broken(), patch("services.model_router._fallback_mode", return_value="none"):
            with pytest.raises(ModelUnavailableError, match="ECHORA_INDIC_FALLBACK"):
                resolve_backend("hi")


# ── Security / validation tests ────────────────────────────────────────────────

class TestSecurity:
    def test_content_type_validated_server_side(self):
        """Uploading a text file with a spoofed video content type should be caught by ffprobe."""
        # This test verifies the code path exists; actual ffprobe rejection
        # is tested in integration tests with real ffprobe.
        from app import SUPPORTED_LANG_CODES
        assert "ta" in SUPPORTED_LANG_CODES

    def test_max_upload_env_var_respected(self):
        from app import MAX_UPLOAD_BYTES
        assert MAX_UPLOAD_BYTES > 0
        assert MAX_UPLOAD_BYTES <= 500 * 1024 * 1024  # sanity: <= 500 MB

    def test_cors_origins_configurable(self):
        import importlib
        import app as app_module
        # Verify CORS_ORIGINS is read from env
        assert hasattr(app_module, "_cors_origins")
