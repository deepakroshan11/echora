"""
services/script.py — build the dubbing script: timed lines, each said by one person.

Transcript words (with timestamps) are assigned to the speaker whose turn
they fall in. A new line starts when the speaker changes or after a long
pause, so each line can be translated, voiced with *that* speaker's cloned
voice, and placed back exactly where it was said — the way YouTube/Meta
auto-dubbing and dubbing studios keep timing and speakers apart.

A single person talking without long pauses gives a single line, i.e. the
same result as dubbing the whole transcript at once.
"""
from __future__ import annotations

import re

PAUSE_SPLIT_S = 1.0      # a pause at least this long starts a new line (same speaker)
MAX_LINE_S = 20.0        # longer lines are split at their largest pause
MIN_LINE_S = 0.5         # one-word blips shorter than this are folded into a neighbour line


def _words(speech_meta: dict) -> list[dict]:
    """Flatten Whisper words; a segment without word timings becomes one pseudo-word."""
    out = []
    for seg in (speech_meta or {}).get("segments") or []:
        words = [w for w in seg.get("words") or [] if w.get("end", 0) >= w.get("start", 0) and w.get("word", "").strip()]
        if words:
            out.extend({"start": float(w["start"]), "end": float(w["end"]), "word": w["word"]} for w in words)
        elif (seg.get("text") or "").strip():
            out.append({"start": float(seg["start"]), "end": float(seg["end"]), "word": " " + seg["text"].strip()})
    return sorted(out, key=lambda w: w["start"])


def _turn_of(w: dict, turns: list[dict]) -> int:
    """Index of the speaker turn a word belongs to (largest overlap, else nearest in time)."""
    best, best_ov = -1, 0.0
    for i, t in enumerate(turns):
        ov = min(w["end"], t["end"]) - max(w["start"], t["start"])
        if ov > best_ov:
            best, best_ov = i, ov
    if best >= 0:
        return best
    mid = (w["start"] + w["end"]) / 2
    return min(range(len(turns)), key=lambda i: max(0.0, turns[i]["start"] - mid, mid - turns[i]["end"]))


def _join(words: list[dict]) -> str:
    return re.sub(r"\s+", " ", "".join(w["word"] if w["word"][:1].isspace() else " " + w["word"] for w in words)).strip()


def _split_long(line: dict) -> list[dict]:
    words = line["words"]
    if line["end"] - line["start"] <= MAX_LINE_S or len(words) < 4:
        return [line]
    # split before the word that follows the largest pause (or the middle word)
    gaps = [(words[i + 1]["start"] - words[i]["end"], i + 1) for i in range(len(words) - 1)]
    lo, hi = len(words) // 4, 3 * len(words) // 4
    cut = max((g for g in gaps if lo <= g[1] <= hi), default=(0.0, len(words) // 2))[1]
    parts = []
    for ws in (words[:cut], words[cut:]):
        parts += _split_long({"speaker": line["speaker"], "start": ws[0]["start"], "end": ws[-1]["end"], "words": ws})
    return parts


def build_script(speech_meta: dict, turns: list[dict] | None) -> list[dict]:
    """
    Returns [{"id", "speaker", "start", "end", "text", "words"}] in time order.
    turns: diarization output [{"start", "end", "speaker"}] (empty/None = one speaker).
    """
    words = _words(speech_meta)
    if not words:
        return []
    if not turns:
        turns = [{"start": words[0]["start"], "end": words[-1]["end"], "speaker": 0}]
    turns = sorted(turns, key=lambda t: t["start"])

    lines: list[dict] = []
    cur = None
    for w in words:
        ti = _turn_of(w, turns)
        spk = turns[ti]["speaker"]
        new = (
            cur is None
            or spk != cur["speaker"]
            or w["start"] - cur["words"][-1]["end"] >= PAUSE_SPLIT_S
            or (ti != cur["turn"] and turns[ti]["start"] - turns[cur["turn"]]["end"] >= PAUSE_SPLIT_S)
        )
        if new:
            cur = {"speaker": spk, "turn": ti, "words": []}
            lines.append(cur)
        cur["words"].append(w)
        cur["turn"] = ti

    # Fold one-word blips (usually a word mis-assigned at a speaker change) into a neighbour
    i = 0
    while len(lines) > 1 and i < len(lines):
        ln = lines[i]
        dur = ln["words"][-1]["end"] - ln["words"][0]["start"]
        if len(ln["words"]) == 1 and dur < MIN_LINE_S:
            target = lines[i - 1] if i > 0 else lines[i + 1]
            target["words"] = sorted(target["words"] + ln["words"], key=lambda w: w["start"])
            lines.pop(i)
            continue
        i += 1

    # Re-join neighbouring lines of the same speaker that a removed blip had split
    joined: list[dict] = []
    for ln in lines:
        if joined and joined[-1]["speaker"] == ln["speaker"] \
                and ln["words"][0]["start"] - joined[-1]["words"][-1]["end"] < PAUSE_SPLIT_S:
            joined[-1]["words"] += ln["words"]
        else:
            joined.append(ln)
    lines = joined

    out: list[dict] = []
    for ln in lines:
        ws = ln["words"]
        base = {"speaker": ln["speaker"], "start": ws[0]["start"], "end": ws[-1]["end"], "words": ws}
        out.extend(_split_long(base))

    script = []
    for k, ln in enumerate(out):
        script.append({
            "id": k,
            "speaker": int(ln["speaker"]),
            "start": round(ln["start"], 3),
            "end": round(max(ln["end"], ln["start"] + 0.2), 3),
            "text": _join(ln["words"]),
            "words": ln["words"],
        })
    return script


def speakers_in(script: list[dict]) -> list[int]:
    return sorted({ln["speaker"] for ln in script})


def speaker_intervals(script: list[dict], speaker: int, pad: float = 0.0) -> list[tuple[float, float]]:
    """Merged [start, end] intervals where speaker talks in the script."""
    spans = sorted((max(0.0, ln["start"] - pad), ln["end"] + pad) for ln in script if ln["speaker"] == speaker)
    merged: list[list[float]] = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]
