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
import asyncio
import logging
import os
import uuid
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import torch
torch.set_num_threads(4)

import aiofiles
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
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
    {"code": "en", "name": "English",    "cloning": True,  "model": "Chatterbox"},
    {"code": "ta", "name": "Tamil",      "cloning": True,  "model": "IndicF5"},
    {"code": "hi", "name": "Hindi",      "cloning": True,  "model": "IndicF5"},
    {"code": "te", "name": "Telugu",     "cloning": True,  "model": "IndicF5"},
    {"code": "kn", "name": "Kannada",    "cloning": True,  "model": "IndicF5"},
    {"code": "ml", "name": "Malayalam",  "cloning": True,  "model": "IndicF5"},
    {"code": "mr", "name": "Marathi",    "cloning": True,  "model": "IndicF5"},
]
SUPPORTED_LANG_CODES = {lang["code"] for lang in SUPPORTED_LANGUAGES}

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

    logger.info("Loading Whisper model…")
    try:
        import services.transcribe  # noqa: F401 — loads Whisper at import
        logger.info("Whisper ready.")
    except Exception as exc:
        logger.error("Whisper load failed: %s", exc)

    logger.info("Pre-loading synthesis models…")
    try:
        from services.model_router import _load_chatterbox, _load_indicf5
        cb = _load_chatterbox()
        ind = _load_indicf5()
        logger.info(
            "Model status — Chatterbox: %s | IndicF5: %s",
            "ready" if cb.available else f"UNAVAILABLE ({cb.error})",
            "ready" if ind.available else f"UNAVAILABLE ({ind.error})",
        )
    except Exception as exc:
        logger.error("Model pre-load failed: %s", exc)

    logger.info("=== Startup complete ===")


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "version": "2.0.0"}


@app.get("/languages")
async def get_languages():
    """Return the list of supported target languages."""
    return {"languages": SUPPORTED_LANGUAGES}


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
    )
    job_id = job.id
    logger.info("Job created: %s (target_lang=%s)", job_id, target_language)

    # Kick off pipeline
    background_tasks.add_task(run_pipeline, job_id, video_path, target_language, norm_gender)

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
        "status": job.status,           # queued | processing | complete | error
        "stage": getattr(job, "stage", None),
        "error_message": job.error_message,
        "acoustic_meta": acoustic_meta_obj,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
    }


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


def run_pipeline(job_id: str, video_path: str, target_lang: str, gender: str = "auto"):
    """
    Full dubbing pipeline — runs in a background thread via FastAPI BackgroundTasks.

    Steps:
      1. Extract audio (ffmpeg → 16 kHz mono WAV)
      2. Transcribe (Whisper → text + timestamps)
      3. Translate (LibreTranslate / Google fallback)
      4. Voice cloning (Chatterbox or IndicF5 conditioned on reference)
      5. Remux (ffmpeg — tempo-adjust + onset delay + apad)
    """
    from models import SessionLocal
    db = SessionLocal()

    def _fail(msg: str, stage: str = ""):
        logger.error("[%s] Pipeline error @ %s: %s", job_id, stage, msg)
        update_job(db, job_id, status="error", error_message=msg[:2000], stage=stage)
        db.close()

    try:
        update_job(db, job_id, status="processing", stage="starting")
        logger.info("[%s] Pipeline started (target_lang=%s).", job_id, target_lang)

        # Step 1 — Extract audio
        from services.video import extract_audio, replace_audio
        _set_stage(db, job_id, "extracting_audio")
        logger.info("[%s] Step 1/5: Extracting audio…", job_id)
        audio_path = extract_audio(video_path)

        # Step 2 — Transcribe
        from services.transcribe import transcribe
        _set_stage(db, job_id, "transcribing")
        logger.info("[%s] Step 2/5: Transcribing…", job_id)
        transcribe_res = transcribe(audio_path, source_lang="auto")
        if len(transcribe_res) == 3:
            original_text, detected_lang, speech_meta = transcribe_res
        else:
            original_text, detected_lang = transcribe_res
            speech_meta = {"speech_start": 0.0, "speech_end": 0.0, "speech_duration": 0.0, "segments": []}

        # Update detected source language in DB
        update_job(db, job_id, source_lang=detected_lang)
        logger.info("[%s] Detected language: %s | Transcript: %s…", job_id, detected_lang, original_text[:80])

        # Step 3 — Translate
        from services.translate import translate
        _set_stage(db, job_id, "translating")
        logger.info("[%s] Step 3/5: Translating %s → %s…", job_id, detected_lang, target_lang)
        translated_text = translate(original_text, source_lang=detected_lang, target_lang=target_lang)
        logger.info("[%s] Translation: %s…", job_id, translated_text[:80])

        # Step 4 — Voice cloning
        from services.voice_clone import clone_and_speak
        _set_stage(db, job_id, "synthesizing")
        logger.info("[%s] Step 4/5: Synthesizing cloned audio…", job_id)
        dubbed_wav, profile = clone_and_speak(
            reference_audio_path=audio_path,
            text=translated_text,
            target_lang=target_lang,
            requested_gender=gender,
            speech_meta=speech_meta,
        )

        logger.info(
            "[%s] Synthesis complete — backend=%s, is_cloning=%s, model=%s",
            job_id, profile.get("backend"), profile.get("is_cloning"), profile.get("model_version"),
        )

        # Step 5 — Remux
        _set_stage(db, job_id, "assembling_video")
        logger.info("[%s] Step 5/5: Remuxing video + dubbed audio…", job_id)
        output_path = replace_audio(
            video_path=video_path,
            new_audio_path=dubbed_wav,
            speech_start=speech_meta.get("speech_start", 0.0),
            speech_dur=speech_meta.get("speech_duration", 0.0),
        )

        import json
        acoustic_meta_str = json.dumps({
            "f0": profile.get("f0"),
            "pitch_range": profile.get("pitch_range"),
            "voiced_fraction": profile.get("voiced_fraction"),
            "presentation": profile.get("presentation"),
            "presentation_confidence": profile.get("presentation_confidence"),
            "presentation_note": profile.get("presentation_note"),
            "ref_duration": profile.get("ref_duration"),
            "backend": profile.get("backend"),
            "is_cloning": profile.get("is_cloning"),
            "model_version": profile.get("model_version"),
            "fallback_used": profile.get("fallback_used"),
            "fallback_reason": profile.get("fallback_reason"),
            "speech_start": speech_meta.get("speech_start", 0.0),
            "speech_duration": speech_meta.get("speech_duration", 0.0),
        })

        update_job(
            db,
            job_id,
            status="complete",
            stage="complete",
            output_path=output_path,
            acoustic_meta=acoustic_meta_str,
            completed_at=datetime.utcnow(),
        )
        logger.info("[%s] Pipeline complete → '%s'.", job_id, output_path)

    except Exception as exc:
        _fail(str(exc))
        return

    finally:
        db.close()
