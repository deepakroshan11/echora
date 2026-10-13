# ── Echora Backend Dockerfile (v2) ────────────────────────────────────────────
# Target: Hugging Face Spaces (Docker SDK), free tier — CPU-only, ~16 GB RAM
# Port 7860 is HF Spaces' expected default port.
#
# Model download policy:
#   - Whisper "base" is baked into the image at build time (~150 MB).
#   - Chatterbox and IndicF5 are downloaded at FIRST RUN and cached in a volume.
#     This avoids bloating the image with multi-GB model weights.
#   - Set CHATTERBOX_LOCAL / INDICF5_LOCAL env vars to override cache paths.

FROM python:3.10-slim

# ── System dependencies ────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    curl \
    build-essential \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Python dependencies (cached layer — only rebuilds if requirements change) ──
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Application code ───────────────────────────────────────────────────────────
COPY . .

# ── Pre-download Whisper "base" at build time ──────────────────────────────────
# Saves 30-60 s on every cold start. Does NOT download Chatterbox or IndicF5.
RUN python -c "import whisper; whisper.load_model('base')"

# ── Directories ────────────────────────────────────────────────────────────────
RUN mkdir -p uploads outputs

# ── Port ───────────────────────────────────────────────────────────────────────
EXPOSE 7860

# ── Environment defaults (override in HF Spaces Settings → Variables) ──────────
ENV TRANSLATE_URL=http://localhost:5000/translate
ENV WHISPER_MODEL=base
ENV UPLOADS_DIR=uploads
ENV OUTPUTS_DIR=outputs
ENV MAX_UPLOAD_MB=200
ENV MAX_VIDEO_DURATION_S=300
# CORS_ORIGINS: comma-separated list of allowed origins, or * for dev
ENV CORS_ORIGINS=*
# ECHORA_INDIC_FALLBACK: set to "chatterbox" to allow Chatterbox as labelled fallback
# when IndicF5 is unavailable. Leave unset (or "none") to disable fallback.
ENV ECHORA_INDIC_FALLBACK=none
# ECHORA_MASTERING: set to "1" to enable legacy 7-stage DSP mastering (for A/B testing)
ENV ECHORA_MASTERING=0

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
