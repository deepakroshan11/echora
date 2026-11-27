import { useCallback, useEffect, useRef, useState } from "react";
import { fetchLanguages, getDownloadUrl, getJobStatus, submitScript, uploadVideo } from "./api";
import CameraRecorder from "./components/CameraRecorder";
import ScriptEditor, { SpeakerTag, fmtTime } from "./components/ScriptEditor";
import { Greeting, Logo } from "./components/Brand";
import Splash from "./components/Splash";
import StageArt from "./components/StageArt";
import LanguageQuiz from "./components/LanguageQuiz";

const STEPS = [
  { id: "extracting_audio", label: "Reading audio" },
  { id: "separating_vocals", label: "Separating voices from music" },
  { id: "identifying_speakers", label: "Finding who speaks" },
  { id: "transcribing", label: "Transcribing" },
  { id: "translating", label: "Translating" },
  { id: "synthesizing", label: "Cloning voices" },
  { id: "assembling_video", label: "Building the video" },
  { id: "lip_syncing", label: "Lip sync" },
];

const FALLBACK_TARGETS = [
  { code: "en", name: "English" }, { code: "ta", name: "Tamil" }, { code: "hi", name: "Hindi" },
  { code: "te", name: "Telugu" }, { code: "kn", name: "Kannada" }, { code: "ml", name: "Malayalam" },
  { code: "mr", name: "Marathi" },
];
const FALLBACK_SOURCES = [{ code: "auto", name: "Detect automatically" }, ...FALLBACK_TARGETS];

function Toggle({ id, checked, onChange, label, hint }) {
  return (
    <label className="toggle" htmlFor={id}>
      <input id={id} type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span className="toggle-track" aria-hidden="true"><span className="toggle-thumb" /></span>
      <span className="toggle-text">
        <span className="toggle-label">{label}</span>
        {hint && <span className="toggle-hint">{hint}</span>}
      </span>
    </label>
  );
}

export default function App() {
  // Cinematic opening: once per browser session, skipped for reduced motion
  const [splash, setSplash] = useState(() => {
    try {
      return !sessionStorage.getItem("echora-intro") && !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    } catch { return false; }
  });
  const endSplash = useCallback(() => {
    try { sessionStorage.setItem("echora-intro", "1"); } catch { /* private mode */ }
    setSplash(false);
  }, []);
  // options
  const [targets, setTargets] = useState(FALLBACK_TARGETS);
  const [sources, setSources] = useState(FALLBACK_SOURCES);
  const [lipSyncAvailable, setLipSyncAvailable] = useState(false);
  const [sourceLang, setSourceLang] = useState("auto");
  const [targetLang, setTargetLang] = useState("en");
  const [numSpeakers, setNumSpeakers] = useState("auto");
  const [reviewScript, setReviewScript] = useState(true);
  const [lipSync, setLipSync] = useState(false);

  // video
  const [videoFile, setVideoFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [recording, setRecording] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef(null);

  // job
  const [phase, setPhase] = useState("idle"); // idle | uploading | processing | review | done | error
  const [jobId, setJobId] = useState(null);
  const [job, setJob] = useState(null);
  const [stage, setStage] = useState(null);
  const [error, setError] = useState(null);
  const [elapsed, setElapsed] = useState(0);
  const [submittingScript, setSubmittingScript] = useState(false);
  const pollRef = useRef(null);

  useEffect(() => {
    fetchLanguages()
      .then(({ languages, sourceLanguages, lipSyncAvailable: canSync }) => {
        if (languages?.length) setTargets(languages);
        if (sourceLanguages?.length) {
          setSources(sourceLanguages.map((l) => (l.code === "auto" ? { ...l, name: "Detect automatically" } : l)));
        }
        setLipSyncAvailable(canSync);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!videoFile) return undefined;
    const url = URL.createObjectURL(videoFile);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [videoFile]);

  useEffect(() => {
    if (phase !== "uploading" && phase !== "processing") return undefined;
    const t = setInterval(() => setElapsed((s) => s + 1), 1000);
    return () => clearInterval(t);
  }, [phase]);

  useEffect(() => () => clearInterval(pollRef.current), []);

  const pickFile = useCallback((file) => {
    if (!file) return;
    if (!file.type.startsWith("video/")) {
      setError("That file is not a video. Use MP4, MOV or WebM.");
      return;
    }
    setError(null);
    setVideoFile(file);
  }, []);

  const poll = useCallback((id) => {
    clearInterval(pollRef.current);
    pollRef.current = setInterval(async () => {
      try {
        const data = await getJobStatus(id);
        if (data.stage) setStage(data.stage);
        if (data.status === "complete") {
          clearInterval(pollRef.current);
          setJob(data);
          setPhase("done");
        } else if (data.status === "review") {
          clearInterval(pollRef.current);
          setJob(data);
          setPhase("review");
        } else if (data.status === "error") {
          clearInterval(pollRef.current);
          setError(data.error_message || "Something went wrong while dubbing.");
          setPhase("error");
        }
      } catch {
        /* server busy — keep polling */
      }
    }, 2500);
  }, []);

  const start = useCallback(async () => {
    if (!videoFile) return;
    setPhase("uploading");
    setError(null);
    setElapsed(0);
    setStage(null);
    try {
      const res = await uploadVideo(videoFile, targetLang, sourceLang, lipSync && lipSyncAvailable, numSpeakers, reviewScript);
      setJobId(res.job_id);
      setPhase("processing");
      poll(res.job_id);
    } catch (err) {
      setError(err.message);
      setPhase("error");
    }
  }, [videoFile, targetLang, sourceLang, lipSync, lipSyncAvailable, numSpeakers, reviewScript, poll]);

  const dubScript = useCallback(async (lines) => {
    setSubmittingScript(true);
    try {
      await submitScript(jobId, lines.map((l) => ({ id: l.id, translation: l.translation, speaker: l.speaker })));
      setJob(null);
      setStage("synthesizing");
      setPhase("processing");
      poll(jobId);
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmittingScript(false);
    }
  }, [jobId, poll]);

  const reset = useCallback(() => {
    clearInterval(pollRef.current);
    setVideoFile(null);
    setPreviewUrl(null);
    setJobId(null);
    setJob(null);
    setStage(null);
    setError(null);
    setElapsed(0);
    setPhase("idle");
    if (fileInputRef.current) fileInputRef.current.value = "";
  }, []);

  const steps = STEPS.filter((s) => s.id !== "lip_syncing" || lipSync);
  const activeIndex = Math.max(0, steps.findIndex((s) => s.id === stage));
  const meta = job?.acoustic_meta;
  const targetName = targets.find((l) => l.code === targetLang)?.name || targetLang;
  const mins = `${Math.floor(elapsed / 60)}:${String(elapsed % 60).padStart(2, "0")}`;

  return (
    <div className={`page ${splash ? "is-intro" : "is-ready"}`}>
      {splash && <Splash onDone={endSplash} />}
      <header className="intro">
        <div className="brand">
          <Logo />
          <span className="brand-name">Echora</span>
        </div>
        <h1 className="headline">
          <span>Your voice</span>
          <span className="outline">every</span>
          <span className="accent">language</span>
        </h1>
        <Greeting />
        <ul className="intro-points">
          <li><b>Your own voice</b> cloned into 7 languages</li>
          <li><b>Every speaker</b> keeps their own voice</li>
          <li><b>Edit the script</b> before it is spoken</li>
        </ul>
      </header>

      <main className="panel">
        {/* ── New dub ── */}
        {phase === "idle" && (
          <>
            {recording ? (
              <CameraRecorder
                onRecordingComplete={(file) => { setRecording(false); pickFile(file); }}
                onCancel={() => setRecording(false)}
              />
            ) : videoFile ? (
              <div className="preview">
                <video src={previewUrl} controls playsInline />
                <button type="button" className="link" onClick={() => setVideoFile(null)}>Change video</button>
              </div>
            ) : (
              <div
                className={`drop ${dragOver ? "is-over" : ""}`}
                onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
                onDragLeave={() => setDragOver(false)}
                onDrop={(e) => { e.preventDefault(); setDragOver(false); pickFile(e.dataTransfer.files?.[0]); }}
              >
                <p className="drop-title">Drop a video here</p>
                <div className="drop-actions">
                  <button type="button" className="btn btn-forest" onClick={() => fileInputRef.current?.click()}>
                    Choose file
                  </button>
                  <button type="button" className="btn btn-ghost" onClick={() => setRecording(true)}>
                    Record
                  </button>
                </div>
                <p className="muted small">MP4 · MOV · WebM · up to 5 min</p>
                <input ref={fileInputRef} type="file" accept="video/*" hidden onChange={(e) => pickFile(e.target.files?.[0])} />
              </div>
            )}

            <div className="langs">
              <label className="field">
                <span className="field-label">Spoken in</span>
                <select value={sourceLang} onChange={(e) => setSourceLang(e.target.value)}>
                  {sources.map((l) => <option key={l.code} value={l.code}>{l.name}</option>)}
                </select>
              </label>
              <span className="arrow" aria-hidden="true">→</span>
              <label className="field">
                <span className="field-label">Dub into</span>
                <select value={targetLang} onChange={(e) => setTargetLang(e.target.value)}>
                  {targets.map((l) => <option key={l.code} value={l.code}>{l.name}</option>)}
                </select>
              </label>
            </div>

            <div className="options">
              <div className="field">
                <span className="field-label">People speaking</span>
                <div className="segmented" role="radiogroup" aria-label="People speaking">
                  {["auto", "1", "2", "3", "4"].map((n) => (
                    <button
                      key={n}
                      type="button"
                      role="radio"
                      aria-checked={numSpeakers === n}
                      className={numSpeakers === n ? "on" : ""}
                      onClick={() => setNumSpeakers(n)}
                    >
                      {n === "auto" ? "Auto" : n}
                    </button>
                  ))}
                </div>
              </div>
              <Toggle id="opt-review" checked={reviewScript} onChange={setReviewScript}
                label="Review script first" hint="Check and edit every line before voices are made" />
              {lipSyncAvailable && (
                <Toggle id="opt-lips" checked={lipSync} onChange={setLipSync}
                  label="Lip sync" hint="Match mouths to the new voice · slower" />
              )}
            </div>

            {error && <p className="note note-coral">{error}</p>}

            <button type="button" className="btn btn-coral btn-big" disabled={!videoFile || recording} onClick={start}>
              Dub into {targetName}
            </button>
          </>
        )}

        {/* ── Working ── */}
        {(phase === "uploading" || phase === "processing") && (
          <div className="working">
            <StageArt stage={phase === "uploading" ? "uploading" : stage} />
            <h2 key={stage} className="title fade-in">
              {phase === "uploading" ? "Uploading…" : steps[activeIndex]?.label || "Starting…"}
            </h2>
            <p className="muted">{mins} elapsed · a short clip takes 5–20 min on this computer</p>
            <div className="progress" aria-hidden="true">
              <span style={{ width: `${phase === "processing" && stage ? ((activeIndex + 0.5) / steps.length) * 100 : 3}%` }} />
            </div>
            <ol className="steps">
              {steps.map((s, i) => (
                <li key={s.id} className={phase === "processing" && stage ? (i < activeIndex ? "done" : i === activeIndex ? "now" : "") : ""}>
                  {s.label}
                </li>
              ))}
            </ol>
            <LanguageQuiz />
          </div>
        )}

        {/* ── Review the script ── */}
        {phase === "review" && meta?.script && (
          <>
            <h2 className="title">Check the script</h2>
            <p className="muted">Nothing is voiced yet. Edit any line, then dub.</p>
            {error && <p className="note note-coral">{error}</p>}
            <ScriptEditor meta={meta} submitting={submittingScript} onSubmit={dubScript} onCancel={reset} />
          </>
        )}

        {/* ── Done ── */}
        {phase === "done" && (
          <div className="done">
            <video className="result" src={getDownloadUrl(jobId)} controls autoPlay playsInline />
            <div className="row">
              <a className="btn btn-coral" href={getDownloadUrl(jobId)} download={`echora_${jobId?.slice(0, 8)}.mp4`}>
                Download
              </a>
              <button type="button" className="btn btn-ghost" onClick={reset}>Dub another</button>
            </div>

            {meta?.lip_sync?.error && <p className="note">Lip sync skipped: {meta.lip_sync.error}</p>}
            {meta?.fallback_reason && <p className="note">{meta.fallback_reason}</p>}
            {meta?.translation_provider && !String(meta.translation_provider).startsWith("gemini") && (
              <p className="note">Tip: add a free <code>GEMINI_API_KEY</code> to <code>backend/.env</code> for better translations.</p>
            )}

            {meta?.script?.length > 0 && (
              <details className="script-view">
                <summary>
                  Script · {meta.num_speakers} {meta.num_speakers === 1 ? "speaker" : "speakers"} · {meta.script.length} lines
                </summary>
                {meta.script.map((ln) => (
                  <div key={ln.id} className="line">
                    <div className="line-head">
                      <SpeakerTag n={ln.speaker} />
                      <span className="muted small">{fmtTime(ln.start)}–{fmtTime(ln.end)}</span>
                    </div>
                    <p className="line-src">{ln.corrected || ln.text}</p>
                    <p className="line-dub">{ln.translation || "—"}</p>
                  </div>
                ))}
              </details>
            )}
          </div>
        )}

        {/* ── Error ── */}
        {phase === "error" && (
          <div className="working">
            <h2 className="title">That didn’t work</h2>
            <p className="note note-coral">{error}</p>
            <button type="button" className="btn btn-forest" onClick={reset}>Try again</button>
          </div>
        )}
      </main>

      <footer className="foot muted small">Runs on your computer · voices are cloned from the video</footer>
    </div>
  );
}
