# Echora 🎙️

> AI-powered multilingual video dubbing and voice cloning — using the original speaker's cloned voice.
> **Total cost: $0/month.** Fully open-source stack.

---

## Tech Stack

| Layer | Tool | License |
|---|---|---|
| Transcription | faster-whisper (int8, CPU): `vasista22/whisper-tamil-medium` for Tamil, `large-v3-turbo` for other languages and language ID | MIT / Apache-2.0 |
| Voice / background split | Demucs `htdemucs` | MIT |
| Who speaks when | sherpa-onnx: pyannote segmentation-3.0 + WeSpeaker ResNet34-LM | MIT / Apache-2.0 |
| Translation | Gemini API free tier (LLM; also listens to the audio to fix misheard words) → Google Translate → LibreTranslate | — / — / AGPL-3.0 |
| Voice cloning — English | Chatterbox Multilingual (ResembleAI) | MIT |
| Voice cloning — Indian languages | IndicF5 (AI4Bharat) on `f5-tts` | MIT (model gated on HF) |
| Lip sync (optional) | Wav2Lip + GAN on CPU; OpenCV YuNet (faces) + SFace (who is who) | **non-commercial** / MIT / Apache-2.0 |
| Audio/Video | FFmpeg | GPL (tool use) |
| Backend | FastAPI + Uvicorn | BSD |
| Frontend | Vite + React | MIT |
| Database | SQLite (SQLAlchemy) | Public domain |

---

## Quick Start — Local Dev (3 terminals)

### Prerequisites
- Python 3.10+
- Node.js 18+
- Docker + Docker Compose (for LibreTranslate)
- ffmpeg on PATH (`choco install ffmpeg` / `apt install ffmpeg` / `brew install ffmpeg`)

### 1. Install backend dependencies

```bash
cd backend
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
pip install --no-deps f5-tts==1.2.0   # IndicF5 runtime; --no-deps avoids gradio/wandb and a torch upgrade
```

> **Models (first run downloads, cached in `~/.cache`):** Whisper large-v3-turbo ≈ 1.6 GB,
> Tamil Whisper medium ≈ 3.1 GB download (converted once to a ≈0.8 GB int8 model, the download is then deleted),
> Chatterbox Multilingual ≈ 3.2 GB, IndicF5 ≈ 1.4 GB, Demucs ≈ 80 MB.
>
> **IndicF5 is gated.** Accept the licence at https://huggingface.co/ai4bharat/IndicF5 and put
> `HF_TOKEN=hf_...` in `backend/.env`, otherwise Tamil/Telugu/Kannada/Malayalam/Marathi/Hindi
> dubs fail with a clear error (they are never sent to a model that cannot speak them).

### 2. Start LibreTranslate (Terminal 1)

```bash
# Option A — Docker (recommended)
docker-compose up libretranslate

# Option B — pip (installs globally)
pip install libretranslate
libretranslate --port 5000 --load-only en,hi,te,kn,ml,ta
```

Wait for the message: `Running on http://0.0.0.0:5000`

Test it works:
```bash
curl -X POST http://localhost:5000/translate \
  -H "Content-Type: application/json" \
  -d '{"q":"வணக்கம்","source":"ta","target":"en"}'
# Expected: {"translatedText": "Hello"}
```

### 3. Start the backend (Terminal 2)

```bash
cd backend
uvicorn app:app --reload --port 8000
```

Models load on first use (low-memory mode frees each one after its step), so the first job takes a few minutes longer.

### 4. Start the frontend (Terminal 3)

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 and upload a Tamil video!

---

## Full Docker Dev (single command)

```bash
docker-compose up --build
```

Then run the frontend separately:
```bash
cd frontend && npm run dev
```

---

## Deployment

### Backend → Hugging Face Spaces (Docker SDK, free tier)

1. Create a Space at https://huggingface.co/new-space
   - SDK: **Docker** · Visibility: **Public**
2. Push the `backend/` directory to the Space's git repo:
   ```bash
   git remote add hf https://huggingface.co/spaces/<your-username>/<space-name>
   # Copy backend contents to repo root then push
   git subtree push --prefix backend hf main
   ```
3. Set environment variables in the Space's **Settings → Variables**:
   - `TRANSLATE_URL` = URL of your LibreTranslate deployment (see below)
   - `WHISPER_MODEL` = `large-v3-turbo`
   - `HF_TOKEN` = a Hugging Face token that has accepted the IndicF5 licence

**Expected first build time:** 5–15 minutes (downloading models).

### LibreTranslate → Second HF Space (free tier)

1. Create another Space with SDK: **Docker**
2. Use this `Dockerfile` in that Space's root:
   ```dockerfile
   FROM libretranslate/libretranslate:latest
   ENV LT_LOAD_ONLY=en,hi,te,kn,ml,ta
   CMD ["libretranslate", "--host", "0.0.0.0", "--port", "7860"]
   ```
3. Its public URL will be `https://<username>-<space-name>.hf.space`
4. Set this as `TRANSLATE_URL` on your backend Space.

### Frontend → Vercel (free tier)

1. Import this repo at https://vercel.com/new
2. Set **Root Directory** = `frontend`
3. Set environment variable: `VITE_API_URL` = `https://<your-hf-space>.hf.space`
4. Deploy — Vercel auto-deploys on every push to `main`.

---

## Multiple speakers

Like Instagram/Facebook (Meta AI translations), YouTube auto-dubbing and ElevenLabs, a video with several people is
dubbed **per speaker**:

1. **Who speaks when** — speaker diarization (pyannote segmentation + WeSpeaker embeddings via sherpa-onnx, CPU, no
   gated models). The number of people is detected, or set in the UI.
2. **Script** — transcript words are assigned to speakers and grouped into timed lines.
3. **Translation** — Gemini translates the whole conversation at once (so replies make sense) but returns one line per
   original line; each must fit the time the original line took.
4. **One voice per person** — every speaker gets a voice clone built only from *their* clean speech (best 4–11 s
   stretch, or several short lines joined).
5. **Timeline** — each dubbed line is placed where it was said (speed-up ≤ 1.35x if needed, later lines slide rather
   than overlap).
6. **Lip sync per person** — each voice is matched to the face whose mouth moves while that voice talks; listeners,
   B-roll and off-screen voices are left untouched.

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `WHISPER_MODEL` | `large-v3-turbo` | General ASR model, also used for language detection |
| `WHISPER_MODEL_<LANG>` | `WHISPER_MODEL_TA=vasista22/whisper-tamil-medium` | Language-specific fine-tuned Whisper (HF checkpoints are converted to CTranslate2 once). `none` disables it |
| `WHISPER_VAD` | `0` | Silero VAD pre-filter (off: it clipped words on short clips) |
| `WHISPER_ENGINE` | `faster` | `faster` (faster-whisper) or `openai` (openai-whisper) |
| `TRANSLATE_PROVIDERS` | `gemini,google,libretranslate` | Order of translators. `gemini` is skipped when no key is set. `libretranslate` alone keeps text on your machine (lower quality) |
| `GEMINI_API_KEY` | — | Free key from https://aistudio.google.com/apikey — enables LLM translation (best for colloquial speech) |
| `GEMINI_MODEL` | auto | Model ids to try; default = newest `gemini-*-flash`, then `gemini-*-flash-lite` |
| `ECHORA_LLM_AUDIO` | `1` | Send the speech audio to Gemini so it can correct misheard words |
| `TRANSLATE_URL` | `http://localhost:5000/translate` | LibreTranslate endpoint |
| `ECHORA_SEPARATE_VOCALS` | `auto` | Demucs voice/background separation: `auto` (if installed), `1`, `0` |
| `ECHORA_BACKGROUND_GAIN_DB` | `0` | Gain applied to the music/ambience stem in the final mix |
| `ECHORA_LOW_MEMORY` | `1` | Keep only one TTS model in RAM (needed on 8 GB machines) |
| `ECHORA_MAX_CONCURRENT_JOBS` | `1` | Jobs processed in parallel; others wait in the queue |
| `ECHORA_PRELOAD` | `none` (low-memory) / `whisper` | Models to load at startup: `whisper`, `chatterbox`, `indicf5`, `none` |
| `ECHORA_INDIC_FALLBACK` | `none` | `chatterbox` lets **Hindi** fall back to Chatterbox Multilingual if IndicF5 fails |
| `HF_TOKEN` | — | Hugging Face token for the gated IndicF5 model |
| `CHATTERBOX_CFG_WEIGHT` / `CHATTERBOX_CROSS_LINGUAL_CFG` | `0.5` / `0.3` | Lower cross-lingual value = less source-language accent |
| `CHATTERBOX_EXAGGERATION` | `0.5` | Expressiveness |
| `INDICF5_NFE_STEPS` | `32` | Diffusion steps; `16` is ~2× faster with slightly lower quality |
| `ECHORA_LIPSYNC_TARGET` | `speaker` | `speaker` = the person visibly talking; `largest` = biggest face |
| `ECHORA_LIPSYNC_MIN_FACE` | `0.08` | Lip sync ignores faces smaller than this fraction of the frame height |
| `WAV2LIP_CHECKPOINT` | — | Use a local `wav2lip_gan.pth` instead of downloading (downloads are SHA-256 verified) |
| `ECHORA_DIARIZATION` | `auto` | Speaker diarization on/off (`0` = always one speaker) |
| `ECHORA_DIAR_THRESHOLD` | `0.25` | Lower → more speakers (0.5 merged two different men, 0.2 split one man in two) |
| `ECHORA_LIPSYNC_TALK_MIN` | `5.0` | Minimum mouth-activity score for a face to count as the one talking |
| `UPLOADS_DIR` / `OUTPUTS_DIR` | `uploads` / `outputs` | Where uploaded / dubbed videos are saved |
| `DB_PATH` | `shortsdub.db` | SQLite database path |

---

## Pipeline (what happens when you click "Dub")

```
Video upload (+ spoken language, or auto-detect)
    ↓ ffmpeg
Audio extraction — 16 kHz mono (ASR) + 44.1 kHz stereo (separation / voice reference)
    ↓ Demucs
Vocals stem + background (music/ambience) stem
    ↓ Whisper on the vocals stem, word timestamps
      (language ID with large-v3-turbo → Tamil fine-tune for Tamil, turbo otherwise)
Transcript
    ↓ Gemini (free tier; hears the audio, fixes misheard words) → Google Translate → LibreTranslate
Translation
    ↓ reference = 4–11 s of clean speech cut on word boundaries + its exact transcript
    ↓ Chatterbox Multilingual (en) | IndicF5 (ta, hi, te, kn, ml, mr)
Dubbed speech in the original speaker's voice
    ↓ ffmpeg: onset delay, tempo fit (≤1.25×, ≤1.5× if needed), background mixed back,
      video extended with a frozen last frame instead of cutting speech
    ↓ (optional) Wav2Lip redraws the main face's mouth to follow the new speech
Download dubbed MP4 — the UI shows the transcript and translation so you can check the meaning
```

---

## Known Limitations

- **Overlapping speech** — like Instagram/YouTube auto-dubbing, people talking *at the same time* are not separated;
  the overlap goes to whoever talks longer there. Turn-taking conversations work.
- **Similar voices** — two similar-sounding people may be merged; set *How many people speak?* in the UI.
- **Very short speakers** — someone with under ~2 s of speech borrows the main speaker's voice.
- **Lip sync is basic** — Wav2Lip regenerates a 96×96 mouth region, so it looks soft on large close-ups. The face to
  sync is chosen automatically: faces are grouped by identity and the person whose mouth moves most (the one talking)
  is synced; film clips / B-roll / listeners are left untouched. If several people talk on camera, only one is synced. Sharper GPU models (LatentSync, MuseTalk) need an
  NVIDIA GPU — e.g. a free Google Colab / Kaggle notebook — and cannot run on CPU in reasonable time.
- **Wav2Lip licence** — personal / research / non-commercial use only
- **Whole-transcript timing** — the dub is fitted to the overall speech span, not per sentence
- **Machine translation** — check the "Heard / Dubbed as" panel; pick the spoken language explicitly if auto-detect is wrong
- **CPU speed** — a 30 s clip takes a few minutes on CPU (IndicF5 diffusion is the slowest step)

---

## License

- Application code: MIT
- Whisper: MIT
- LibreTranslate: AGPL-3.0
- Chatterbox: MIT (output carries ResembleAI's Perth watermark when available)
- IndicF5: MIT (gated download on Hugging Face)
- Demucs: MIT
- Google Translate web endpoint: not an official API — use `TRANSLATE_PROVIDERS=libretranslate` for a fully local setup
- FFmpeg: GPL (tool use only, not linked into product)
