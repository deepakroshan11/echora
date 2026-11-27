import { useState } from "react";

export const fmtTime = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const countWords = (t) => (t.trim() ? t.trim().split(/\s+/).length : 0);

/** Speakers alternate forest / coral / dark tones so turns are easy to follow. */
export function SpeakerTag({ n }) {
  return <span className={`tag tag-${((n - 1) % 4) + 1}`}>Speaker {n}</span>;
}

/**
 * Review the translated script before any voice is generated: who says each
 * line, what was said, and the editable dub line with a word budget (the dub
 * must fit the time the original line took).
 */
export default function ScriptEditor({ meta, submitting, onSubmit, onCancel }) {
  const [lines, setLines] = useState(() => meta.script.map((l) => ({ ...l })));
  const speakers = meta.speaker_ids?.length
    ? meta.speaker_ids
    : [...new Set(meta.script.map((l) => l.speaker))].sort((a, b) => a - b);
  const update = (id, patch) => setLines((ls) => ls.map((l) => (l.id === id ? { ...l, ...patch } : l)));
  const empty = lines.every((l) => !l.translation.trim());

  return (
    <div className="editor">
      {lines.map((l) => {
        const n = countWords(l.translation);
        const ratio = l.max_words ? n / l.max_words : 0;
        const fit = ratio > 1.25 ? "over" : ratio > 1 ? "tight" : "ok";
        return (
          <div key={l.id} className="line">
            <div className="line-head">
              {speakers.length > 1 ? (
                <select
                  className="tag-select"
                  value={l.speaker}
                  onChange={(e) => update(l.id, { speaker: Number(e.target.value) })}
                  aria-label={`Speaker for line ${l.id + 1}`}
                >
                  {speakers.map((s) => <option key={s} value={s}>Speaker {s}</option>)}
                </select>
              ) : (
                <SpeakerTag n={l.speaker} />
              )}
              <span className="muted small">{fmtTime(l.start)}–{fmtTime(l.end)}</span>
              {l.max_words ? (
                <span className={`fit fit-${fit}`} title="Words that fit the time of the original line">
                  {n}/{l.max_words} words
                </span>
              ) : null}
            </div>
            <p className="line-src">{l.corrected || l.text}</p>
            <textarea
              value={l.translation}
              rows={2}
              onChange={(e) => update(l.id, { translation: e.target.value })}
              aria-label={`Dub line ${l.id + 1}`}
            />
          </div>
        );
      })}
      <div className="row">
        <button type="button" className="btn btn-coral" disabled={submitting || empty} onClick={() => onSubmit(lines)}>
          {submitting ? "Starting…" : "Dub this script"}
        </button>
        <button type="button" className="btn btn-ghost" onClick={onCancel} disabled={submitting}>
          Start over
        </button>
      </div>
    </div>
  );
}
