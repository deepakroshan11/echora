"""
services/translate.py — translation with an ordered provider chain.

Providers
  gemini          Google Gemini API (free tier with a free API key from
                  https://aistudio.google.com/apikey). An LLM understands
                  colloquial speech, fixes words the speech recogniser misheard
                  (it also listens to the original audio), and keeps the
                  translation about as long as the original line so the dub
                  fits the video. Skipped automatically when no key is set.
  google          Google Translate public web endpoint (no key). Literal; weak
                  on colloquial Tamil. Used as the fallback.
  libretranslate  Self-hosted LibreTranslate. Fully local, lowest quality for
                  Indian languages.

Environment
  TRANSLATE_PROVIDERS   order (default: gemini,google,libretranslate)
  GEMINI_API_KEY        free key from Google AI Studio (enables the gemini provider)
  GEMINI_MODEL          comma list of model ids to try; default = newest
                        "gemini-X-flash" then "gemini-X-flash-lite" available to the key
  ECHORA_LLM_AUDIO      1 = send the original speech audio to Gemini (default 1)
  TRANSLATE_URL         LibreTranslate endpoint
  TRANSLATE_TIMEOUT     per-request timeout in seconds (default 30; Gemini gets 4x)

Privacy: gemini and google send the transcript (and, for gemini, the speech
audio) to Google. On the Gemini free tier Google may use that data to improve
its products. Use TRANSLATE_PROVIDERS=libretranslate to keep everything local.
"""
from __future__ import annotations

import base64
import html
import json
import logging
import os
import re
import threading
import urllib.parse

import requests

logger = logging.getLogger(__name__)

TRANSLATE_URL = os.environ.get("TRANSLATE_URL", "http://localhost:5000/translate")
REQUEST_TIMEOUT = int(os.environ.get("TRANSLATE_TIMEOUT", "30"))
MAX_CHUNK_CHARS = 900
GOOGLE_LINE_WORDS = 10          # Google drops the tail of long unpunctuated sentences
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_MAX_AUDIO_BYTES = 14 * 1024 * 1024   # inline request limit is 20 MB (base64 adds 33 %)

_UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
}

LANG_NAMES = {
    "en": "English", "ta": "Tamil", "hi": "Hindi", "te": "Telugu", "kn": "Kannada",
    "ml": "Malayalam", "mr": "Marathi", "bn": "Bengali", "gu": "Gujarati",
    "pa": "Punjabi", "ur": "Urdu",
}


class ProviderUnavailable(RuntimeError):
    """Provider not configured (e.g. no API key) — skipped quietly."""


def _providers() -> list[str]:
    raw = os.environ.get("TRANSLATE_PROVIDERS", "gemini,google,libretranslate")
    names = [p.strip().lower() for p in raw.split(",") if p.strip()]
    return [n for n in names if n in _PROVIDERS] or ["google", "libretranslate"]


# ── Text helpers ──────────────────────────────────────────────────────────────

def _normalize_input(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _chunk_for_translation(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split at sentence ends (., !, ?, ।) without breaking sentences when possible."""
    sentences = re.split(r"(?<=[.!?।॥])\s+", text)
    chunks, cur = [], ""
    for s in sentences:
        while len(s) > max_chars:                      # pathological: no punctuation at all
            cut = s.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(s[:cut].strip())
            s = s[cut:].strip()
        if cur and len(cur) + 1 + len(s) > max_chars:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip() if cur else s
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c]


def _lines_for_google(chunk: str, max_words: int = GOOGLE_LINE_WORDS) -> str:
    """
    Put long unpunctuated sentences on separate lines of ≤ max_words words.
    Given one long run-on line, Google Translate silently drops its second
    half; newline-separated lines are each translated and all content survives.
    """
    lines = []
    for sent in re.split(r"(?<=[.!?।॥])\s+", chunk):
        words = sent.split()
        for i in range(0, len(words), max_words):
            lines.append(" ".join(words[i: i + max_words]))
    return "\n".join(l for l in lines if l)


def _postprocess(translated: str, target_lang: str) -> str:
    """Whitespace tidy + terminal punctuation (gives TTS a natural sentence ending)."""
    text = re.sub(r"\s+", " ", translated).strip()
    text = re.sub(r"\s+([,.!?;:।])", r"\1", text)
    if not text:
        return text
    if target_lang == "en":
        text = text[0].upper() + text[1:]
    if not text.endswith((".", "!", "?", ";", "।", "॥")):
        text += "।" if target_lang in ("hi", "mr") else "."
    return text


# ── Gemini (LLM) ──────────────────────────────────────────────────────────────

_gemini_model_cache: list[str] | None = None
_gemini_lock = threading.Lock()


def _gemini_key() -> str:
    try:   # pick up a key added to .env without restarting the server
        from dotenv import load_dotenv
        load_dotenv(override=False)
    except Exception:
        pass
    return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()


def _version(name: str) -> tuple:
    m = re.match(r"gemini-(\d+)(?:\.(\d+))?", name)
    return (int(m.group(1)), int(m.group(2) or 0)) if m else (0, 0)


def _gemini_models(key: str) -> list[str]:
    """Models to try, best first: GEMINI_MODEL, else newest flash then flash-lite."""
    global _gemini_model_cache
    env = os.environ.get("GEMINI_MODEL", "").strip()
    if env:
        return [m.strip() for m in env.split(",") if m.strip()]
    with _gemini_lock:
        if _gemini_model_cache is None:
            models: list[str] = []
            try:
                r = requests.get(f"{GEMINI_BASE}/models", params={"pageSize": 1000},
                                 headers={"x-goog-api-key": key}, timeout=REQUEST_TIMEOUT)
                r.raise_for_status()
                names = [m["name"].split("/", 1)[-1] for m in r.json().get("models", [])
                         if "generateContent" in m.get("supportedGenerationMethods", [])]
                flash = sorted((n for n in names if re.fullmatch(r"gemini-\d+(\.\d+)?-flash", n)),
                               key=_version, reverse=True)
                lite = sorted((n for n in names if re.fullmatch(r"gemini-\d+(\.\d+)?-flash-lite", n)),
                              key=_version, reverse=True)
                models = flash[:1] + lite[:1]
            except Exception as exc:
                logger.warning("Could not list Gemini models (%s) — using aliases.", exc)
            _gemini_model_cache = models or ["gemini-flash-latest", "gemini-flash-lite-latest"]
            logger.info("Gemini models: %s", _gemini_model_cache)
        return list(_gemini_model_cache)


def _gemini_prompt(text: str, src: str, tgt: str, duration_s: float | None, with_audio: bool) -> str:
    src_name, tgt_name = LANG_NAMES.get(src, src), LANG_NAMES.get(tgt, tgt)
    timing = ""
    if duration_s and duration_s > 0:
        timing = (f"\n- The original line lasts about {duration_s:.0f} seconds and the dubbed line must "
                  f"fit the same time when spoken at a natural pace: keep it about as long as the "
                  f"original — never pad, and never drop meaning to make it shorter.")
    audio = ("\nThe original speech audio is attached. Listen to it to correct any words the "
             "automatic transcript got wrong." if with_audio else "")
    return f"""Automatic {src_name} transcript of a short video (it may contain speech-recognition errors and has little or no punctuation):
<<<{text}>>>{audio}

Task:
1. corrected_transcript: the {src_name} transcript with recognition errors fixed (use context{' and the audio' if with_audio else ''}). Keep the speaker's own colloquial words; only fix what was misheard; add punctuation.
2. translation: a {tgt_name} dubbing script with the same meaning as the corrected transcript.
Rules:
- Translate meaning, not word by word. Colloquial / slang / film-industry talk must become natural spoken {tgt_name} with the same tone.
- Keep names of people and places. Do not add explanations, notes or anything that is not said.
- Write {tgt_name} in its native script, as it would be spoken by a native speaker.{timing}"""


_GEMINI_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "corrected_transcript": {"type": "STRING"},
        "translation": {"type": "STRING"},
    },
    "required": ["corrected_transcript", "translation"],
}


def _gemini_call(key: str, model: str, prompt: str, audio_b64: str | None, schema: dict | None = None) -> dict:
    parts: list[dict] = [{"text": prompt}]
    if audio_b64:
        parts.append({"inlineData": {"mimeType": "audio/wav", "data": audio_b64}})
    body = {
        "systemInstruction": {"parts": [{"text":
            "You are an expert subtitle and dubbing translator for Indian-language video, "
            "fluent in colloquial Tamil, Hindi, Telugu, Kannada, Malayalam, Marathi and English."}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
            "responseSchema": schema or _GEMINI_SCHEMA,
        },
    }
    r = requests.post(f"{GEMINI_BASE}/models/{model}:generateContent",
                      headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                      json=body, timeout=REQUEST_TIMEOUT * 4)
    if r.status_code != 200:
        msg = ""
        try:
            msg = r.json().get("error", {}).get("message", "")
        except Exception:
            msg = r.text[:200]
        raise RuntimeError(f"{model}: HTTP {r.status_code} {msg[:200]}")
    data = r.json()
    cands = data.get("candidates") or []
    if not cands:
        raise RuntimeError(f"{model}: no answer ({data.get('promptFeedback', {}).get('blockReason', 'empty')})")
    text = "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", []))
    out = json.loads(text)
    if schema is None and not (out.get("translation") or "").strip():
        raise RuntimeError(f"{model}: empty translation")
    return out


def _gemini_translate(text: str, source_lang: str, target_lang: str,
                      audio_path: str | None = None, duration_s: float | None = None) -> dict:
    key = _gemini_key()
    if not key:
        raise ProviderUnavailable("GEMINI_API_KEY not set")

    audio_b64 = None
    if audio_path and os.environ.get("ECHORA_LLM_AUDIO", "1").strip() != "0" and os.path.exists(audio_path):
        if os.path.getsize(audio_path) <= GEMINI_MAX_AUDIO_BYTES:
            with open(audio_path, "rb") as f:
                audio_b64 = base64.b64encode(f.read()).decode("ascii")
        else:
            logger.info("Speech audio too large to attach inline — sending transcript only.")

    errors = []
    for model in _gemini_models(key):
        for attach in ((True, False) if audio_b64 else (False,)):
            prompt = _gemini_prompt(text, source_lang, target_lang, duration_s, attach)
            try:
                out = _gemini_call(key, model, prompt, audio_b64 if attach else None)
                return {"translation": out["translation"].strip(),
                        "corrected_source": (out.get("corrected_transcript") or "").strip() or None,
                        "model": model, "used_audio": attach}
            except Exception as exc:
                errors.append(str(exc))
                logger.warning("Gemini attempt failed: %s", exc)
                if re.search(r"HTTP (429|404|5\d\d)", str(exc)):
                    break          # quota / unknown model / overloaded → next model, not a text-only retry
    raise RuntimeError("Gemini failed: " + " | ".join(errors))


# ── Gemini: whole multi-speaker script in one request ─────────────────────────

_GEMINI_SCRIPT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "lines": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "INTEGER"},
                    "corrected_transcript": {"type": "STRING"},
                    "translation": {"type": "STRING"},
                },
                "required": ["id", "corrected_transcript", "translation"],
            },
        },
    },
    "required": ["lines"],
}


# Natural dubbing speed (words per second) — turns a line's duration into a word
# budget, which an LLM follows far better than "fit N seconds". Agglutinative
# Dravidian languages pack more into each (longer) word.
WORDS_PER_SECOND = {"en": 2.5, "hi": 2.4, "mr": 2.0, "bn": 2.1, "gu": 2.1, "pa": 2.3, "ur": 2.4,
                    "te": 1.7, "kn": 1.6, "ta": 1.6, "ml": 1.4}


def max_words(seconds: float, lang: str) -> int:
    return max(2, round(seconds * WORDS_PER_SECOND.get(lang, 2.2) * 1.05))


def _gemini_script_prompt(lines: list[dict], src: str, tgt: str, with_audio: bool) -> str:
    src_name, tgt_name = LANG_NAMES.get(src, src), LANG_NAMES.get(tgt, tgt)
    n_spk = len({ln["speaker"] for ln in lines})
    payload = json.dumps([
        {"id": ln["id"], "speaker": f"S{ln['speaker'] + 1}", "start": round(ln["start"], 1),
         "seconds": round(ln["end"] - ln["start"], 1), "max_words": max_words(ln["end"] - ln["start"], tgt),
         "text": ln["text"]}
        for ln in lines
    ], ensure_ascii=False)
    audio = ("\nThe original speech audio is attached. Listen to it to correct words the automatic "
             "transcript got wrong." if with_audio else "")
    return f"""Automatic {src_name} transcript of a short video with {n_spk} speaker(s), as timed lines (it may contain speech-recognition errors and has little or no punctuation):
{payload}{audio}

For EVERY line return its id with:
1. corrected_transcript: that line in {src_name} with recognition errors fixed (use the whole conversation{' and the audio' if with_audio else ''} as context). Keep the speaker's own colloquial words; only fix what was misheard; add punctuation.
2. translation: the {tgt_name} dubbing line for that same id, said by the same speaker.
Rules:
- Read the whole conversation first so questions and replies make sense together.
- Translate meaning, not word by word. Colloquial / slang / film-industry talk becomes natural spoken {tgt_name} with the same tone.
- Keep each line's content in that line (each dubbed line is played exactly when the original line was said). Never merge or split lines.
- Each translation is spoken in exactly its line's "seconds": use AT MOST "max_words" words. Keep the full meaning but say it concisely, the way a dubbing writer would; drop filler sounds ("umm", "ah") and repeated words rather than content. Never pad.
- Keep names of people and places. No notes or explanations. Write {tgt_name} in its native script."""


def _gemini_translate_script(lines: list[dict], source_lang: str, target_lang: str,
                             audio_path: str | None = None) -> tuple[dict, str]:
    """Returns ({id: {"translation", "corrected"}}, model)."""
    key = _gemini_key()
    if not key:
        raise ProviderUnavailable("GEMINI_API_KEY not set")
    audio_b64 = None
    if audio_path and os.environ.get("ECHORA_LLM_AUDIO", "1").strip() != "0" and os.path.exists(audio_path) \
            and os.path.getsize(audio_path) <= GEMINI_MAX_AUDIO_BYTES:
        with open(audio_path, "rb") as f:
            audio_b64 = base64.b64encode(f.read()).decode("ascii")

    wanted = {ln["id"] for ln in lines}
    errors = []
    for model in _gemini_models(key):
        for attach in ((True, False) if audio_b64 else (False,)):
            try:
                out = _gemini_call(key, model, _gemini_script_prompt(lines, source_lang, target_lang, attach),
                                   audio_b64 if attach else None, schema=_GEMINI_SCRIPT_SCHEMA)
                got = {}
                for item in out.get("lines") or []:
                    if item.get("id") in wanted and (item.get("translation") or "").strip():
                        got[item["id"]] = {"translation": item["translation"].strip(),
                                           "corrected": (item.get("corrected_transcript") or "").strip() or None}
                if not got:
                    raise RuntimeError(f"{model}: no usable lines in the answer")
                return got, model
            except Exception as exc:
                errors.append(str(exc))
                logger.warning("Gemini script attempt failed: %s", exc)
                if re.search(r"HTTP (429|404|5\d\d)", str(exc)):
                    break
    raise RuntimeError("Gemini failed: " + " | ".join(errors))


def translate_script(lines: list[dict], source_lang: str, target_lang: str,
                     audio_path: str | None = None) -> dict:
    """
    Translate a timed, multi-speaker script line by line.

    lines: [{"id", "speaker", "start", "end", "text"}]
    Returns {"lines": {id: {"translation", "corrected", "provider"}}, "provider", "fallback_errors"}.
    Gemini translates the whole conversation at once (context!); any line it
    did not return is translated on its own by the next provider.
    """
    if not lines:
        raise ValueError("translate_script() received an empty script.")
    if source_lang == target_lang:
        return {"lines": {ln["id"]: {"translation": _postprocess(ln["text"], target_lang), "corrected": None,
                                     "provider": "none"} for ln in lines},
                "provider": "none", "fallback_errors": []}

    results: dict[int, dict] = {}
    errors: list[str] = []
    used: list[str] = []
    for name in _providers():
        todo = [ln for ln in lines if ln["id"] not in results]
        if not todo:
            break
        try:
            if name == "gemini":
                got, model = _gemini_translate_script(todo, source_lang, target_lang, audio_path)
                label = f"gemini/{model}"
            else:
                label = name
                got = {}
                for ln in todo:
                    if not ln["text"].strip():
                        continue
                    got[ln["id"]] = {"translation": _PROVIDERS[name](_normalize_input(ln["text"]), source_lang,
                                                                     target_lang)["translation"], "corrected": None}
        except ProviderUnavailable as exc:
            logger.info("Translation provider '%s' skipped: %s", name, exc)
            continue
        except Exception as exc:
            logger.warning("Translation provider '%s' failed: %s", name, exc)
            errors.append(f"{name}: {exc}")
            continue
        for lid, r in got.items():
            results[lid] = {"translation": _postprocess(r["translation"], target_lang),
                            "corrected": r.get("corrected"), "provider": label}
        if got:
            used.append(label)

    missing = [ln["id"] for ln in lines if ln["id"] not in results and ln["text"].strip()]
    if missing:
        raise RuntimeError(f"Could not translate line(s) {missing}: " + " | ".join(errors))
    logger.info("Translated %d line(s) %s→%s via %s.", len(lines), source_lang, target_lang, ", ".join(used))
    return {"lines": results, "provider": " + ".join(used) or "none", "fallback_errors": errors}


# ── Google Translate / LibreTranslate ─────────────────────────────────────────

def _libretranslate(text: str, source_lang: str, target_lang: str) -> str:
    resp = requests.post(
        TRANSLATE_URL,
        json={"q": text, "source": source_lang, "target": target_lang, "format": "text"},
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    out = (resp.json().get("translatedText") or "").strip()
    if not out:
        raise RuntimeError("LibreTranslate returned an empty translation.")
    return out


def _google_translate(text: str, source_lang: str, target_lang: str) -> str:
    """Google Translate public endpoints (tried in order)."""
    q = urllib.parse.quote(text)
    errors = []

    try:
        url = ("https://translate.googleapis.com/translate_a/single"
               f"?client=gtx&sl={source_lang}&tl={target_lang}&dt=t&q={q}")
        resp = requests.get(url, headers=_UA, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        if data and isinstance(data[0], list):
            out = "".join(seg[0] for seg in data[0] if seg and seg[0])
            if out.strip():
                return out.strip()
    except Exception as exc:
        errors.append(f"googleapis: {exc}")

    try:
        url = ("https://clients5.google.com/translate_a/t"
               f"?client=dict-chrome-ex&sl={source_lang}&tl={target_lang}&q={q}")
        resp = requests.get(url, headers=_UA, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list) and data:
            first = data[0]
            out = first if isinstance(first, str) else (first[0] if isinstance(first, list) and first else "")
            if out and out.strip():
                return out.strip()
    except Exception as exc:
        errors.append(f"clients5: {exc}")

    try:
        url = f"https://translate.google.com/m?sl={source_lang}&tl={target_lang}&q={q}"
        resp = requests.get(url, headers=_UA, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        m = re.search(r'class="result-container">(.*?)</div>', resp.text, re.DOTALL)
        if m and m.group(1).strip():
            return html.unescape(m.group(1).strip())
    except Exception as exc:
        errors.append(f"web: {exc}")

    raise RuntimeError("Google Translate failed: " + "; ".join(errors))


def _chunked(fn_name: str, google_lines: bool):
    def run(text: str, source_lang: str, target_lang: str, **_ctx) -> dict:
        fn = globals()[fn_name]          # looked up at call time so tests can patch it
        parts = []
        for chunk in _chunk_for_translation(text):
            payload = _lines_for_google(chunk) if google_lines else chunk
            parts.append(re.sub(r"\s*\n\s*", " ", fn(payload, source_lang, target_lang)))
        return {"translation": " ".join(parts)}
    return run


_PROVIDERS = {
    "gemini": lambda text, s, t, **ctx: globals()["_gemini_translate"](text, s, t, **ctx),
    "google": _chunked("_google_translate", google_lines=True),
    "libretranslate": _chunked("_libretranslate", google_lines=False),
}


# ── Public API ────────────────────────────────────────────────────────────────

def translate_full(
    text: str,
    source_lang: str,
    target_lang: str,
    audio_path: str | None = None,
    duration_s: float | None = None,
) -> dict:
    """
    Translate text with the first working provider.

    Returns {"translation", "provider", "corrected_source" (LLM only, may be None),
             "model" (LLM only), "fallback_errors"}.
    """
    if not text or not text.strip():
        raise ValueError("translate() received empty text — nothing to translate.")

    clean = _normalize_input(text)
    if source_lang == target_lang:
        logger.info("Source and target language are identical (%s); keeping text.", source_lang)
        return {"translation": _postprocess(clean, target_lang), "provider": "none",
                "corrected_source": None, "fallback_errors": []}

    errors = []
    for name in _providers():
        try:
            out = _PROVIDERS[name](clean, source_lang, target_lang,
                                   audio_path=audio_path, duration_s=duration_s)
        except ProviderUnavailable as exc:
            logger.info("Translation provider '%s' skipped: %s", name, exc)
            continue
        except Exception as exc:
            logger.warning("Translation provider '%s' failed: %s", name, exc)
            errors.append(f"{name}: {exc}")
            continue
        result = {
            "translation": _postprocess(out["translation"], target_lang),
            "provider": name if not out.get("model") else f"{name}/{out['model']}",
            "corrected_source": out.get("corrected_source"),
            "fallback_errors": errors,
        }
        logger.info("Translated %d chars %s→%s via %s.", len(clean), source_lang, target_lang, result["provider"])
        return result

    raise RuntimeError(f"All translation providers failed for {source_lang} → {target_lang}: " + " | ".join(errors))


def translate_with_info(text: str, source_lang: str, target_lang: str, **ctx) -> tuple[str, str]:
    """Translate text and return (translation, provider_name)."""
    r = translate_full(text, source_lang, target_lang, **ctx)
    return r["translation"], r["provider"]


def translate(text: str, source_lang: str, target_lang: str) -> str:
    """Translate text (see translate_full)."""
    return translate_full(text, source_lang, target_lang)["translation"]
