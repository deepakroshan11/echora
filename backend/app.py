"""
app.py — Echora FastAPI backend (v2)

Endpoints:
  POST /upload            — accept video + target_language, queue job
  GET  /status/{job_id}  — poll job status (with pipeline-stage reporting)
  GET  /download/{job_id} — stream completed output.mp4
  GET  /languages         — list of supported target languages
  GET  /model-status      — model readiness info
  GET  /health            — liveness probe
"""
import logging
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path
import sys
from dotenv import load_dotenv
load_dotenv()

# Transcripts are in Tamil/Hindi/…; on Windows the console defaults to cp1252,
# and a library print() of such text would raise UnicodeEncodeError mid-job.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    except Exception:
        pass

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import torch
torch.set_num_threads(4)

import aiofiles
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from models import Job, create_job, get_db, get_job, init_db, update_job

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("echora")

# ── Directories ────────────────────────────────────────────────────────────────
UPLOADS_DIR = os.environ.get("UPLOADS_DIR", "uploads")
OUTPUTS_DIR = os.environ.get("OUTPUTS_DIR", "outputs")
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# ── Limits ─────────────────────────────────────────────────────────────────────
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "200")) * 1024 * 1024   # 200 MB default
MAX_VIDEO_DURATION_S = int(os.environ.get("MAX_VIDEO_DURATION_S", "300"))        # 5 min default

# ── Supported languages (must match model_router.LANGUAGE_ROUTES) ──────────────
SUPPORTED_LANGUAGES = [
    {"code": "en", "name": "English",    "cloning": True,  "model": "Chatterbox Multilingual"},
    {"code": "ta", "name": "Tamil",      "cloning": True,  "model": "IndicF5"},
    {"code": "hi", "name": "Hindi",      "cloning": True,  "model": "IndicF5"},
    {"code": "te", "name": "Telugu",     "cloning": True,  "model": "IndicF5"},
    {"code": "kn", "name": "Kannada",    "cloning": True,  "model": "IndicF5"},
    {"code": "ml", "name": "Malayalam",  "cloning": True,  "model": "IndicF5"},
    {"code": "mr", "name": "Marathi",    "cloning": True,  "model": "IndicF5"},
]
SUPPORTED_LANG_CODES = {lang["code"] for lang in SUPPORTED_LANGUAGES}

# Spoken (source) languages the user may pick; "auto" lets Whisper detect it.
from services.transcribe import SOURCE_LANGUAGES, SOURCE_LANG_CODES  # noqa: E402

# One job at a time by default: Whisper + a TTS model + Demucs already use
# most of an 8 GB machine; parallel jobs would swap or crash.
MAX_CONCURRENT_JOBS = max(1, int(os.environ.get("ECHORA_MAX_CONCURRENT_JOBS", "1")))
_job_slots = threading.BoundedSemaphore(MAX_CONCURRENT_JOBS)

# Low-memory mode: keep only one big model in RAM at a time (ASR is freed before TTS).
LOW_MEMORY = os.environ.get("ECHORA_LOW_MEMORY", "1").strip() not in ("0", "false", "off")

# What to load at startup: comma list of whisper, chatterbox, indicf5 (or "none").
# Low-memory mode loads nothing up front, so an idle server stays small.
PRELOAD = {p.strip().lower() for p in os.environ.get(
    "ECHORA_PRELOAD", "none" if LOW_MEMORY else "whisper").split(",") if p.strip()}

# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Echora API",
    description="Dub short videos into other languages using AI voice cloning.",
    version="2.0.0",
)

# CORS — tighten CORS_ORIGINS env var in production
_cors_origins_raw = os.environ.get("CORS_ORIGINS", "*")
_cors_origins = [o.strip() for o in _cors_origins_raw.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# ── Startup ────────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    logger.info("=== Echora v2 startup ===")
    init_db()
    logger.info("Database initialised.")

    if "whisper" in PRELOAD:
        try:
            from services.transcribe import get_model
            get_model()
        except Exception as exc:
            logger.error("Whisper load failed: %s", exc)

    # TTS models load on first use by default (set ECHORA_PRELOAD to change).
    try:
        from services.model_router import _load_chatterbox, _load_indicf5
        for name, loader in (("chatterbox", _load_chatterbox), ("indicf5", _load_indicf5)):
            if name in PRELOAD:
                st = loader()
                logger.info("%s: %s", name, "ready" if st.available else f"UNAVAILABLE ({st.error})")
    except Exception as exc:
        logger.error("Model pre-load failed: %s", exc)

    logger.info("=== Startup complete ===")


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "version": "2.0.0"}


@app.get("/languages")
async def get_languages():
    """Return supported target languages and selectable spoken (source) languages."""
    from services.lipsync import is_available as lipsync_available
    return {
        "languages": SUPPORTED_LANGUAGES,
        "source_languages": SOURCE_LANGUAGES,
        "lip_sync_available": lipsync_available(),
    }


@app.get("/model-status")
async def model_status():
    """Return current model readiness information."""
    try:
        from services.model_router import get_model_status
        return get_model_status()
    except Exception as exc:
        return {"error": str(exc)}


@app.post("/upload")
async def upload_video(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    target_language: str = Form(...),
    source_language: str = Form("auto"),   # spoken language; "auto" = let Whisper detect it
    lip_sync: bool = Form(False),          # re-render the speakers' mouths with Wav2Lip (slower)
    num_speakers: str = Form("auto"),      # how many people talk: "auto" or 1–6
    review_script: bool = Form(False),     # pause after translation so the user can edit the script
    gender: str = Form("auto"),   # kept for API compatibility; not used for voice selection
    db: Session = Depends(get_db),
):
    """
    Accept a video file + target language, save the file, create a job,
    and kick off background processing.

    Returns: { job_id: str, warning: str | null }
    """
    # Validate language
    if target_language not in SUPPORTED_LANG_CODES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported target language '{target_language}'. "
                f"Supported: {sorted(SUPPORTED_LANG_CODES)}"
            ),
        )

    source_language = (source_language or "auto").strip().lower()
    if source_language not in SOURCE_LANG_CODES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported source language '{source_language}'. Supported: {sorted(SOURCE_LANG_CODES)}",
        )

    speakers_raw = (num_speakers or "auto").strip().lower()
    if speakers_raw not in ("auto", "1", "2", "3", "4", "5", "6"):
        raise HTTPException(status_code=400, detail="num_speakers must be 'auto' or a number from 1 to 6.")
    n_speakers = None if speakers_raw == "auto" else int(speakers_raw)

    # Validate content type (server-side — do not trust client MIME alone)
    ct = (video.content_type or "").lower()
    if ct and not (ct.startswith("video/") or ct.startswith("audio/")):
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded file does not appear to be a video (content_type={ct}).",
        )

    # Save uploaded video (streaming to avoid memory exhaustion)
    job_id = str(uuid.uuid4())
    ext = Path(video.filename).suffix.lower() if video.filename and Path(video.filename).suffix else ""
    if not ext:
        if "webm" in ct:
            ext = ".webm"
        elif "quicktime" in ct or "mov" in ct:
            ext = ".mov"
        else:
            ext = ".mp4"

    video_filename = f"{job_id}_input{ext}"
    video_path = os.path.join(UPLOADS_DIR, video_filename)

    logger.info("Saving upload → '%s'", video_path)
    total_bytes = 0
    async with aiofiles.open(video_path, "wb") as f:
        while True:
            chunk = await video.read(1024 * 1024)  # 1 MB chunks
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_BYTES:
                await f.close()
                os.remove(video_path)
                raise HTTPException(
                    status_code=413,
                    detail=f"Upload exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024*1024)} MB.",
                )
            await f.write(chunk)
    logger.info("Upload saved (%d bytes).", total_bytes)

    # Server-side media validation via ffprobe
    try:
        import ffmpeg
        probe = ffmpeg.probe(video_path)
        duration = float(probe.get("format", {}).get("duration", 0))
        streams = probe.get("streams", [])
        has_video = any(s.get("codec_type") == "video" for s in streams)
        has_audio = any(s.get("codec_type") == "audio" for s in streams)

        if not has_audio:
            os.remove(video_path)
            raise HTTPException(
                status_code=422,
                detail="Uploaded file has no audio stream. Voice dubbing requires audio.",
            )
        if duration > MAX_VIDEO_DURATION_S:
            os.remove(video_path)
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Video duration ({duration:.0f}s) exceeds the maximum "
                    f"allowed duration of {MAX_VIDEO_DURATION_S}s."
                ),
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("ffprobe validation warning: %s", exc)
        # Continue — don't block if ffprobe fails on an unusual format

    norm_gender = (gender or "auto").strip().lower()
    if norm_gender not in ("auto", "male", "female"):
        norm_gender = "auto"

    # Create job record
    job = create_job(
        db,
        target_lang=target_language,
        video_path=video_path,
        target_gender=norm_gender,
        source_lang=source_language,
    )
    job_id = job.id
    logger.info("Job created: %s (%s → %s)", job_id, source_language, target_language)

    # Kick off pipeline
    background_tasks.add_task(
        run_pipeline, job_id, video_path, target_language, norm_gender, source_language, bool(lip_sync), n_speakers,
        bool(review_script))

    warning = None
    if norm_gender in ("male", "female"):
        warning = (
            "The gender preference you selected is noted, but voice identity is now determined "
            "directly from the original speaker's audio — not from a gender-matched preset voice."
        )

    return {"job_id": job_id, "warning": warning}


@app.get("/status/{job_id}")
async def get_status(job_id: str, db: Session = Depends(get_db)):
    """Poll the status of a dubbing job."""
    import json
    job = get_job(db, job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    acoustic_meta_obj = None
    if getattr(job, "acoustic_meta", None):
        try:
            acoustic_meta_obj = json.loads(job.acoustic_meta)
        except Exception:
            acoustic_meta_obj = None

    return {
        "job_id": job.id,
        "status": job.status,           # queued | processing | review | complete | error
        "stage": getattr(job, "stage", None),
        "error_message": job.error_message,
        "acoustic_meta": acoustic_meta_obj,
        "source_lang": job.source_lang,
        "target_lang": job.target_lang,
        "transcript": getattr(job, "transcript", None),
        "translated_text": getattr(job, "translated_text", None),
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
    }


class LineEdit(BaseModel):
    id: int
    translation: str
    speaker: int | None = None     # 1-based, as shown in the UI


class ScriptEdit(BaseModel):
    lines: list[LineEdit]


@app.post("/jobs/{job_id}/script")
async def submit_script(job_id: str, edit: ScriptEdit, background_tasks: BackgroundTasks,
                        db: Session = Depends(get_db)):
    """
    Save the user's reviewed script (edited translations / speaker fixes) for a
    job waiting in status "review", and continue dubbing with it.
    """
    import json
    job = get_job(db, job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    if job.status != "review" or not getattr(job, "work_state", None):
        raise HTTPException(status_code=409, detail=f"Job is not waiting for review (status='{job.status}').")
    try:
        state = apply_script_edits(json.loads(job.work_state), [e.model_dump() for e in edit.lines])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    update_job(db, job_id, work_state=json.dumps(state, ensure_ascii=False), status="queued", stage="queued")
    background_tasks.add_task(resume_pipeline, job_id)
    return {"job_id": job_id, "status": "queued"}


@app.get("/download/{job_id}")
async def download_video(job_id: str, db: Session = Depends(get_db)):
    """Stream the completed dubbed video."""
    job = get_job(db, job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    if job.status != "complete":
        raise HTTPException(
            status_code=400,
            detail=f"Job is not complete yet (status='{job.status}'). Keep polling /status/{job_id}.",
        )

    if not job.output_path or not os.path.exists(job.output_path):
        raise HTTPException(
            status_code=500,
            detail="Output file is missing — server-side error. Please try submitting again.",
        )

    return FileResponse(
        job.output_path,
        media_type="video/mp4",
        filename=f"echora_{job_id}.mp4",
    )


# ── Background pipeline ────────────────────────────────────────────────────────

def _set_stage(db, job_id: str, stage: str):
    """Update the pipeline stage label in the DB (best-effort)."""
    try:
        update_job(db, job_id, stage=stage)
    except Exception:
        pass


def _fail_job(db, job_id: str, exc: Exception) -> None:
    job = get_job(db, job_id)
    stage = getattr(job, "stage", "") if job else ""
    logger.exception("[%s] Pipeline error @ %s", job_id, stage)
    message = str(exc)
    if any(m in message.lower() for m in ("not enough memory", "out of memory", "paging file", "mkl_malloc",
                                          "defaultcpuallocator", "memoryerror")):
        message = ("The computer ran out of memory. Close other programs (especially web browsers) and "
                   "try again — the model will be reloaded. Details: " + message)
    try:
        update_job(db, job_id, status="error", error_message=message[:2000], stage=stage)
    except Exception:
        pass


def run_pipeline(
    job_id: str, video_path: str, target_lang: str, gender: str = "auto", source_lang: str = "auto",
    lip_sync: bool = False,
    num_speakers: int | None = None,
    review: bool = False,
):
    """
    Full dubbing pipeline — runs in a worker thread via FastAPI BackgroundTasks.

      1. Extract audio      16 kHz mono (ASR) + 44.1 kHz stereo (separation / references)
      2. Separate vocals    Demucs → clean voices stem + background stem
      3. Who speaks when    sherpa-onnx diarization (pyannote segmentation + WeSpeaker)
      4. Transcribe         Whisper (Tamil fine-tune / large-v3-turbo) → per-speaker timed script
      5. Translate          Gemini (whole conversation, line by line) → Google → LibreTranslate
         ── review=True: the job pauses here (status "review") so the user can edit
            the script; POST /jobs/{id}/script resumes it (resume_pipeline) ──
      6. Voice cloning      one cloned voice per speaker (Chatterbox Multilingual / IndicF5)
      7. Timeline + remux   every line placed where it was said; background mixed back in
      8. Lip sync           (optional) each speaker's face follows that speaker's dubbed voice
    """
    import json
    from models import SessionLocal

    db = SessionLocal()
    try:
        with _job_slots:   # jobs beyond the limit wait here with stage="queued"
            state = _prepare_script(db, job_id, video_path, target_lang, source_lang, lip_sync, num_speakers)
            if review:
                update_job(
                    db, job_id, status="review", stage="awaiting_review",
                    work_state=json.dumps(state, ensure_ascii=False),
                    acoustic_meta=json.dumps(_review_meta(state), ensure_ascii=False),
                )
                logger.info("[%s] Script ready — waiting for the user's review.", job_id)
                return
            _dub_and_render(db, job_id, state)
    except Exception as exc:
        _fail_job(db, job_id, exc)
    finally:
        db.close()


def resume_pipeline(job_id: str):
    """Continue a reviewed job from voice cloning, using the (edited) saved script."""
    import json
    from models import SessionLocal

    db = SessionLocal()
    try:
        with _job_slots:
            job = get_job(db, job_id)
            state = json.loads(job.work_state)
            update_job(db, job_id, status="processing")
            _dub_and_render(db, job_id, state)
    except Exception as exc:
        _fail_job(db, job_id, exc)
    finally:
        db.close()


def _merge_intervals(spans) -> list:
    out: list[list[float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + 0.05:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(round(a, 3), round(b, 3)) for a, b in out]


def _review_meta(state: dict) -> dict:
    """What the script editor shows while a job waits for review."""
    from services.translate import max_words

    speakers = sorted({ln["speaker"] for ln in state["script"]})
    return {
        "review": True,
        "diarization": state["diar_note"] or f"{len(speakers)} speaker(s) found",
        "num_speakers": len(speakers),
        "speaker_ids": [s + 1 for s in speakers],
        "asr_model": state["asr_name"],
        "translation_provider": state["translation"]["provider"],
        "script": [
            {"id": ln["id"], "speaker": ln["speaker"] + 1, "start": ln["start"], "end": ln["end"],
             "text": ln["text"], "corrected": ln.get("corrected"), "translation": ln.get("translation", ""),
             "max_words": max_words(ln["end"] - ln["start"], state["target_lang"])}
            for ln in state["script"]
        ],
    }


def apply_script_edits(state: dict, edits: list[dict]) -> dict:
    """
    Apply the user's script edits: new translation text and, optionally, a
    different speaker (1-based, as shown in the UI) for a line. An empty
    translation leaves that line silent.
    """
    lines = {ln["id"]: ln for ln in state["script"]}
    speakers = {ln["speaker"] for ln in state["script"]}
    for e in edits:
        ln = lines.get(e.get("id"))
        if ln is None:
            raise ValueError(f"Unknown line id {e.get('id')}.")
        text = (e.get("translation") or "").strip()
        if len(text) > 1000:
            raise ValueError(f"Line {e['id']} is too long (max 1000 characters).")
        ln["translation"] = text
        if e.get("speaker") is not None:
            spk = int(e["speaker"]) - 1
            if spk not in speakers:
                raise ValueError(f"Line {e['id']}: speaker {e['speaker']} does not exist in this video.")
            ln["speaker"] = spk
    if not any(ln.get("translation", "").strip() for ln in state["script"]):
        raise ValueError("Every line is empty — there is nothing to dub.")
    state["edited"] = True
    return state


def _prepare_script(db, job_id, video_path, target_lang, source_lang, lip_sync=False, num_speakers=None) -> dict:
    """Steps 1–5: audio → who speaks when → transcript → per-speaker translated script."""
    from services.diarize import diarize, is_enabled as diarization_enabled
    from services.script import build_script
    from services.separate import separate_vocals
    from services.transcribe import model_name as asr_model_name, release_model as release_asr_model, transcribe
    from services.translate import translate_script
    from services.video import extract_audio

    update_job(db, job_id, status="processing", stage="starting")
    logger.info("[%s] Pipeline started (%s → %s, speakers=%s).", job_id, source_lang, target_lang,
                num_speakers or "auto")

    # 1 — Extract audio
    _set_stage(db, job_id, "extracting_audio")
    asr_wav = extract_audio(video_path)
    hq_wav = extract_audio(video_path, sample_rate=44100, channels=2)

    # 2 — Separate the voices from music / ambience
    _set_stage(db, job_id, "separating_vocals")
    stems = separate_vocals(hq_wav, UPLOADS_DIR, stem=Path(video_path).stem)
    voice_wav = stems["vocals"] if stems else hq_wav
    background_wav = stems["background"] if stems else None
    if stems:   # Whisper and diarization are also more accurate on the clean vocal stem
        asr_wav = extract_audio(stems["vocals"], output_wav=os.path.splitext(stems["vocals"])[0] + "_16k.wav")

    # 3 — Who speaks when
    _set_stage(db, job_id, "identifying_speakers")
    turns, diar_note = [], None
    if num_speakers == 1:
        diar_note = "1 speaker (set by user)"
    elif diarization_enabled():
        try:
            turns = diarize(asr_wav, num_speakers)
        except Exception as exc:
            logger.exception("[%s] Speaker diarization failed — treating the video as one speaker.", job_id)
            diar_note = f"failed: {str(exc)[:200]}"
    else:
        diar_note = "unavailable (pip install sherpa-onnx)"

    # 4 — Transcribe and build the per-speaker script
    _set_stage(db, job_id, "transcribing")
    if LOW_MEMORY:
        from services.model_router import release_all as release_tts_models
        release_tts_models()   # a TTS model left over from the previous job
    original_text, detected_lang, speech_meta = transcribe(asr_wav, source_lang=source_lang, turns=turns)
    asr_name = asr_model_name()
    script = build_script(speech_meta, turns)
    if not script:
        raise RuntimeError("No speech was found in the video.")
    update_job(db, job_id, source_lang=detected_lang, transcript=original_text)
    if LOW_MEMORY:
        release_asr_model()   # Whisper + a TTS model do not fit together in ~8 GB RAM
    logger.info("[%s] %s, %d speaker(s), %d line(s): %s…", job_id, detected_lang,
                len({ln["speaker"] for ln in script}), len(script), original_text[:80])

    # 5 — Translate line by line (the whole conversation as context)
    _set_stage(db, job_id, "translating")
    tr = translate_script(script, detected_lang, target_lang, audio_path=asr_wav)
    for ln in script:
        got = tr["lines"].get(ln["id"]) or {}
        ln["translation"] = got.get("translation", "")
        ln["corrected"] = got.get("corrected")
    translated_text = " ".join(ln["translation"] for ln in script if ln["translation"])
    update_job(db, job_id, translated_text=translated_text)
    logger.info("[%s] Translation (%s): %s…", job_id, tr["provider"], translated_text[:80])

    return {
        "version": 1,
        "video_path": video_path, "voice_wav": voice_wav, "asr_wav": asr_wav,
        "background_wav": background_wav, "stems_model": stems["model"] if stems else None,
        "target_lang": target_lang, "detected_lang": detected_lang, "lip_sync": bool(lip_sync),
        "asr_name": asr_name, "diar_note": diar_note,
        "translation": {"provider": tr["provider"], "fallback_errors": tr.get("fallback_errors") or None},
        "speech": {k: speech_meta.get(k) for k in
                   ("speech_start", "speech_duration", "language_probability", "language_forced")},
        "script": script,
    }


def _dub_and_render(db, job_id, state: dict):
    """Steps 6–8: one cloned voice per speaker → timeline → remux → optional lip sync."""
    import json
    import tempfile

    import librosa
    import numpy as np
    import soundfile as sf

    from services.script import speaker_intervals
    from services.timeline import plan_timeline, render_timeline
    from services.video import get_duration, replace_audio
    from services.voice_clone import conservative_post_process, dub_script

    script = state["script"]
    target_lang, detected_lang = state["target_lang"], state["detected_lang"]
    video_path, background_wav = state["video_path"], state["background_wav"]
    tmp_files: list[str] = []
    if state.get("edited"):
        update_job(db, job_id, translated_text=" ".join(ln["translation"] for ln in script if ln.get("translation")))

    # 6 — One cloned voice per speaker
    _set_stage(db, job_id, "synthesizing")
    dub = dub_script(script, {ln["id"]: ln.get("translation", "") for ln in script}, state["voice_wav"],
                     target_lang, detected_lang)
    if LOW_MEMORY:
        # Free the TTS model now, so the server does not sit on ~3–6 GB between jobs.
        from services.model_router import release_all as release_tts_models
        release_tts_models()
    if not dub["clips"]:
        raise RuntimeError("Nothing to dub: every translated line was empty.")

    # 7 — Put each line back where it was said, then remux
    _set_stage(db, job_id, "assembling_video")
    video_dur = get_duration(video_path)
    sr = dub["sr"]
    plan, end_s = plan_timeline(
        [{"id": c["id"], "start": c["start"], "end": c["end"], "dur": len(c["audio"]) / c["sr"]} for c in dub["clips"]],
        video_dur,
    )
    total_s = max(video_dur, end_s + 0.05)
    mix, per_speaker, dub_spans = render_timeline(dub["clips"], plan, sr, total_s)
    rms_before = float(np.sqrt(np.mean(mix ** 2))) + 1e-9
    mix = conservative_post_process(mix, sr)
    gain = float(np.sqrt(np.mean(mix ** 2))) / rms_before
    fd, dubbed_wav = tempfile.mkstemp(suffix="_dub.wav", dir=OUTPUTS_DIR)
    os.close(fd)
    tmp_files.append(dubbed_wav)
    sf.write(dubbed_wav, mix, sr, subtype="PCM_16")
    output_path = replace_audio(video_path=video_path, new_audio_path=dubbed_wav,
                                background_path=background_wav, prealigned=True)

    # 8 — Lip sync (optional). A failure keeps the un-synced dub instead of failing the job.
    lip_info = None
    if state.get("lip_sync"):
        _set_stage(db, job_id, "lip_syncing")
        from services.lipsync import lip_sync as run_lip_sync
        synced_path = os.path.splitext(output_path)[0] + "_lipsync.mp4"
        try:
            speakers_in = []
            for spk, track in per_speaker.items():
                fd, p16 = tempfile.mkstemp(suffix=f"_s{spk}_16k.wav", dir=OUTPUTS_DIR)
                os.close(fd)
                tmp_files.append(p16)
                sf.write(p16, librosa.resample(track * gain, orig_sr=sr, target_sr=16000), 16000, subtype="PCM_16")
                original = speaker_intervals(script, spk)
                speakers_in.append({"speaker": spk, "voice_wav": p16, "talk_intervals": original,
                                    "active_intervals": _merge_intervals(original + dub_spans.get(spk, []))})
            lip_info = run_lip_sync(output_path, synced_path, speakers_in)
            os.replace(synced_path, output_path)
        except Exception as exc:
            logger.exception("[%s] Lip sync failed — keeping the dub without it.", job_id)
            lip_info = {"error": str(exc)[:500]}
            if os.path.exists(synced_path):
                try:
                    os.remove(synced_path)
                except OSError:
                    pass

    for p in tmp_files:
        try:
            os.remove(p)
        except OSError:
            pass

    profiles = dub["speakers"]
    main = max(profiles, key=lambda s: profiles[s].get("talk_seconds", 0))
    profile = profiles[main]
    placed = {p["id"]: p for p in plan}
    n_speakers = len({ln["speaker"] for ln in script})
    meta = {k: profile.get(k) for k in (
        "f0", "pitch_range", "voiced_fraction", "presentation", "presentation_confidence",
        "presentation_note", "ref_duration", "ref_selection", "ref_window", "ref_confidence",
    )}
    meta.update({
        "backend": dub["backend"], "is_cloning": dub["is_cloning"], "model_version": dub["model_version"],
        "fallback_used": bool(dub["fallback_reason"]), "fallback_reason": dub["fallback_reason"],
        "synthesis_params": dub["synthesis_params"],
        **state["speech"],
        "asr_model": state["asr_name"],
        "translation_provider": state["translation"]["provider"] + (" · edited by you" if state.get("edited") else ""),
        "corrected_transcript": " ".join(ln["corrected"] for ln in script if ln.get("corrected")) or None,
        "translation_fallback_errors": state["translation"]["fallback_errors"],
        "vocal_separation": state["stems_model"],
        "diarization": state["diar_note"] or f"{n_speakers} speaker(s) found",
        "num_speakers": n_speakers,
        "script_edited": bool(state.get("edited")),
        "speakers": [
            {"speaker": s + 1, "talk_seconds": p.get("talk_seconds"), "voice": p.get("voice"),
             "presentation": p.get("presentation"), "f0": p.get("f0"), "ref_duration": p.get("ref_duration")}
            for s, p in sorted(profiles.items())
        ],
        "script": [
            {"id": ln["id"], "speaker": ln["speaker"] + 1, "start": ln["start"], "end": ln["end"],
             "text": ln["text"], "corrected": ln.get("corrected"), "translation": ln.get("translation", ""),
             "dub_at": placed.get(ln["id"], {}).get("at"), "tempo": placed.get(ln["id"], {}).get("tempo")}
            for ln in script
        ],
        "lip_sync": lip_info,
    })

    update_job(
        db, job_id,
        status="complete", stage="complete", output_path=output_path, work_state=None,
        acoustic_meta=json.dumps(meta, ensure_ascii=False), completed_at=datetime.utcnow(),
    )
    logger.info("[%s] Pipeline complete → '%s'.", job_id, output_path)
