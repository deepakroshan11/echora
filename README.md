# Echora 🎙️

**Dub a short video into another language — in the speaker's own voice.**
Upload a reel, pick a language, and Echora transcribes it, translates it, clones every speaker's voice,
puts each line back where it was said and (optionally) lip-syncs the faces. Runs fully on a CPU laptop with
free/open models.

Built for Indian languages: **Tamil · Hindi · Telugu · Kannada · Malayalam · Marathi · English**.

**Live UI:** https://echora-eosin.vercel.app — the interface only; dubbing needs the Python backend running
locally (see [Quick start](#quick-start)).

<p align="center">
  <img src="docs/screenshot-home.png" width="380" alt="Echora start screen" />
  &nbsp;
  <img src="docs/screenshot-dubbing.png" width="380" alt="Echora while dubbing, with the language quiz" />
</p>

---

## Features

- **Your own voice in another language** — zero-shot voice cloning (Chatterbox Multilingual for English,
  IndicF5 for Indian languages); no preset voices.
- **Multiple speakers** — speaker diarization gives every person their own cloned voice, like
  Instagram/YouTube auto-dubbing.
- **Meaning first** — a Tamil-tuned Whisper model for colloquial speech, and an LLM translator (Gemini free tier)
  that hears the audio, fixes misheard words and keeps each line within a word budget so it fits the original
  timing.
- **Review & edit the script** — the job pauses after translation; fix a name, slang or the speaker of a line
  before any voice is generated (something the platform tools don't allow).
- **Lip sync** — Wav2Lip re-renders only the mouths of the people actually talking; listeners, B-roll and
  off-screen voices are left untouched.
- **Background kept** — Demucs separates voices from music, so the music stays in the dubbed video.
- **Runs on 8 GB RAM, CPU only** — models are loaded one at a time and released after each step.

## How it works

```mermaid
flowchart LR
    V[Video] --> A[Extract audio<br/>FFmpeg]
    A --> S[Voices / music<br/>Demucs]
    S --> D[Who speaks when<br/>pyannote seg + WeSpeaker]
    D --> T[Transcribe each turn<br/>Whisper · Tamil fine-tune]
    T --> L[Translate line by line<br/>Gemini → Google]
    L --> R{Review script?}
    R -->|edit| L2[User edits lines]
    R -->|no| C
    L2 --> C[Clone each speaker's voice<br/>Chatterbox / IndicF5]
    C --> TL[Place lines on the timeline]
    TL --> M[Remux + background music]
    M --> LS[Lip sync per speaker<br/>Wav2Lip + face ID]
    LS --> O[Dubbed MP4]
```

| Step | What it does | Model / tool |
|---|---|---|
| Separation | Splits voices from music/ambience | Demucs `htdemucs` |
| Diarization | Finds speaker turns (2+ people) | sherpa-onnx: pyannote segmentation-3.0 + WeSpeaker ResNet34 |
| Transcription | Word-timed transcript, per speaker turn | faster-whisper: `whisper-tamil-medium` (CTranslate2 int8), `large-v3-turbo` |
| Translation | Whole conversation as context, one line per original line, word budget per line | Gemini (free tier) → Google Translate → LibreTranslate |
| Voice cloning | One clone per speaker from their own clean speech | Chatterbox Multilingual · IndicF5 (F5-TTS) |
| Timeline | Each line placed at its original time (≤ 1.35× speed-up) | FFmpeg `atempo` |
| Lip sync | Matches each voice to the face that talks with it, mouth-only blend | Wav2Lip-GAN · OpenCV YuNet + SFace |

## Results (measured on real Tamil clips)

| Problem | Before | After |
|---|---|---|
| Transcript of colloquial Tamil | Garbled, stray English words (Whisper base/turbo) | Clean — Tamil fine-tune, avg log-prob −0.9 → −0.06 |
| Translation | "Senthil can't come and see the model…" (half the sentence dropped) | "You can't find an actor like Kishore sir… standing next to him gives you energy…" |
| Speaker similarity (cosine, dub vs original) | 0.59 (wrong model for Malayalam) | **0.955** Malayalam · **0.939** English |
| 2-person reel | One voice for everyone | 2 speakers detected, separate clones, turns within ±0.4 s |
| Lip sync on edited reels | Every face's mouth moved, incl. film clips | Only the talking person (0 of 5 B-roll shots touched) |
| Synthesis speed on 8 GB RAM | 0.26 tokens/s (swapping) | 3.5 tokens/s — 13× (one model in memory at a time) |

84 unit tests (`pytest backend/tests/test_pipeline.py`).

## Tech stack

**Backend:** Python · FastAPI · SQLite/SQLAlchemy · PyTorch · faster-whisper · Chatterbox · F5-TTS (IndicF5) ·
Demucs · sherpa-onnx · OpenCV · Wav2Lip · FFmpeg
**Frontend:** React 19 · Vite · hand-written CSS (animated stage illustrations, script editor, language quiz)
**AI services:** Gemini API (free tier) for translation

## Quick start

Requirements: Python 3.10/3.11, Node 18+, FFmpeg on PATH.

```bash
# backend
cd backend
python -m venv venv && venv\Scripts\activate      # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
pip install --no-deps f5-tts==1.2.0
uvicorn app:app --port 8000

# frontend (second terminal)
cd frontend
npm install && npm run dev                          # http://localhost:5173
```

Optional, in `backend/.env`:
- `GEMINI_API_KEY` — free key from https://aistudio.google.com/apikey (much better translations)
- `HF_TOKEN` — needed to download the gated IndicF5 model (dubbing *into* Indian languages)

Models (~10 GB) download on first use.

<details>
<summary>Configuration</summary>

| Variable | Default | Description |
|---|---|---|
| `WHISPER_MODEL` / `WHISPER_MODEL_TA` | `large-v3-turbo` / `vasista22/whisper-tamil-medium` | General and Tamil speech-recognition models |
| `TRANSLATE_PROVIDERS` | `gemini,google,libretranslate` | Translator order (`libretranslate` = fully local) |
| `ECHORA_DIARIZATION` / `ECHORA_DIAR_THRESHOLD` | `auto` / `0.25` | Speaker detection on/off; lower threshold → more speakers |
| `ECHORA_SEPARATE_VOCALS` | `auto` | Demucs voice/music separation |
| `ECHORA_LOW_MEMORY` | `1` | One big model in RAM at a time |
| `INDICF5_NFE_STEPS` | `32` | `16` ≈ 2× faster Indian-language voices |
| `ECHORA_LIPSYNC_TALK_MIN` / `_TALK_RATIO` | `4.0` / `0.8` | How clearly a face must be talking to be lip-synced |

</details>

## Limitations

- CPU only: a 15-second clip takes ~5–20 minutes on a laptop (a GPU would take ~2–4 minutes).
- Overlapping speech isn't separated (same as Instagram/YouTube auto-dubbing); similar voices may need the
  speaker count set manually.
- Wav2Lip redraws a 96×96 mouth, so close-ups look slightly soft.

## Responsible use & licences

Clone only voices you have permission to use, and label AI-dubbed videos when you post them.
Application code: MIT · Chatterbox: MIT · IndicF5: MIT (gated) · Demucs: MIT ·
**Wav2Lip: personal/research/non-commercial only** · LibreTranslate: AGPL-3.0 · FFmpeg: GPL (used as a tool).
