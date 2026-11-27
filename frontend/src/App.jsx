import { useState, useEffect, useRef, useCallback } from "react";
import { fetchLanguages, fetchModelStatus, uploadVideo, getJobStatus, getDownloadUrl } from "./api";
import CameraRecorder from "./components/CameraRecorder";
import {
  Video,
  UploadCloud,
  Globe,
  Mic,
  Wand2,
  Film,
  CheckCircle2,
  AlertCircle,
  Download,
  RotateCcw,
  Trash2,
  ShieldCheck,
  Cpu,
  Sparkles,
  FileVideo,
  Layers,
  ArrowRight,
  Camera,
  User,
  Users,
} from "lucide-react";

const SPEAKER_COLORS = ["#1d4ed8", "#b45309", "#047857", "#7c3aed", "#be123c", "#0e7490"];
const fmtTime = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

// Pipeline steps — keyed to actual backend stage labels
const PIPELINE_STEPS = [
  { id: "extracting_audio",   icon: Film,   label: "Audio Extraction",               detail: "Demuxing the soundtrack from the source video" },
  { id: "separating_vocals",  icon: Layers, label: "Voice / Background Separation",  detail: "Isolating the voices from music and ambience (Demucs)" },
  { id: "identifying_speakers", icon: Users, label: "Speaker Detection",            detail: "Finding who speaks when, so each person keeps their own voice" },
  { id: "transcribing",       icon: Mic,    label: "Speech Recognition (Whisper)",   detail: "Word-timed transcript of the original speech" },
  { id: "translating",        icon: Globe,  label: "Translation",                    detail: "Translating the transcript into the target language" },
  { id: "synthesizing",       icon: Wand2,  label: "Voice Cloning & Synthesis",      detail: "Synthesizing target audio conditioned on original speaker" },
  { id: "assembling_video",   icon: Video,  label: "Final Audio/Video Remuxing",     detail: "Rebuilding container with synced speech" },
  { id: "lip_syncing",        icon: User,   label: "Lip Sync (optional)",            detail: "Redrawing the speaker's mouth to match the new speech (Wav2Lip)" },
];

// Spoken-language choices used if the backend can't be reached
const DEFAULT_SOURCE_LANGUAGES = [
  { code: "auto", name: "Auto-detect" },
  { code: "ta", name: "Tamil" },
  { code: "en", name: "English" },
  { code: "hi", name: "Hindi" },
  { code: "te", name: "Telugu" },
  { code: "kn", name: "Kannada" },
  { code: "ml", name: "Malayalam" },
  { code: "mr", name: "Marathi" },
];

// Map backend stage string to step index
const STAGE_TO_STEP = Object.fromEntries(
  PIPELINE_STEPS.map((s, i) => [s.id, i])
);

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function App() {
  // Languages
  const [languages, setLanguages] = useState([]);
  const [langsError, setLangsError] = useState(null);

  // Form state
  const [inputMode, setInputMode] = useState("upload"); // 'upload' | 'camera'
  const [videoFile, setVideoFile] = useState(null);
  const [isRecordedClip, setIsRecordedClip] = useState(false);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [targetLang, setTargetLang] = useState("");
  const [sourceLanguages, setSourceLanguages] = useState(DEFAULT_SOURCE_LANGUAGES);
  const [sourceLang, setSourceLang] = useState("auto");
  const [lipSync, setLipSync] = useState(false);
  const [numSpeakers, setNumSpeakers] = useState("auto");
  const [lipSyncAvailable, setLipSyncAvailable] = useState(false);
  const [dragOver, setDragOver] = useState(false);

  // Job state
  const [jobId, setJobId] = useState(null);
  const [jobDetails, setJobDetails] = useState(null);
  const [jobStatus, setJobStatus] = useState("idle"); // idle | uploading | processing | complete | error
  const [errorMsg, setErrorMsg] = useState(null);
  const [uploadWarning, setUploadWarning] = useState(null);
  const [slowWarning, setSlowWarning] = useState(false);
  const [activeStep, setActiveStep] = useState(0);
  const [modelStatus, setModelStatus] = useState(null);

  const fileInputRef = useRef(null);
  const pollIntervalRef = useRef(null);
  const slowTimerRef = useRef(null);

  // Fetch languages and model status on mount
  useEffect(() => {
    fetchLanguages()
      .then(({ languages: langs, sourceLanguages: srcLangs, lipSyncAvailable: canLipSync }) => {
        setLanguages(langs);
        if (srcLangs.length > 0) setSourceLanguages(srcLangs);
        setLipSyncAvailable(canLipSync);
        if (langs.length > 0) setTargetLang(langs[0].code);
      })
      .catch((err) => {
        setLangsError(err.message);
        const fallback = [
          { code: "en",  name: "English",   cloning: true,  model: "Chatterbox Multilingual" },
          { code: "ta",  name: "Tamil",     cloning: true,  model: "IndicF5" },
          { code: "hi",  name: "Hindi",     cloning: true,  model: "IndicF5" },
          { code: "te",  name: "Telugu",    cloning: true,  model: "IndicF5" },
          { code: "kn",  name: "Kannada",   cloning: true,  model: "IndicF5" },
          { code: "ml",  name: "Malayalam", cloning: true,  model: "IndicF5" },
          { code: "mr",  name: "Marathi",   cloning: true,  model: "IndicF5" },
        ];
        setLanguages(fallback);
        setTargetLang("en");
      });

    fetchModelStatus()
      .then(setModelStatus)
      .catch(() => setModelStatus(null));
  }, []);

  // Manage preview URL cleanup
  useEffect(() => {
    if (!videoFile) {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
        setPreviewUrl(null);
      }
      return;
    }
    const url = URL.createObjectURL(videoFile);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [videoFile]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      clearInterval(pollIntervalRef.current);
      clearTimeout(slowTimerRef.current);
    };
  }, []);

  // File handling
  const handleFileSelect = useCallback((file) => {
    if (!file) return;
    if (!file.type.startsWith("video/")) {
      alert("Please upload a valid video file (MP4, MOV, WebM).");
      return;
    }
    setIsRecordedClip(false);
    setVideoFile(file);
  }, []);

  const handleRecordingComplete = useCallback((file) => {
    setIsRecordedClip(true);
    setVideoFile(file);
    setInputMode("upload");
  }, []);

  const handleDrop = useCallback(
    (e) => {
      e.preventDefault();
      setDragOver(false);
      const file = e.dataTransfer.files?.[0];
      handleFileSelect(file);
    },
    [handleFileSelect]
  );

  const handleDragOver = (e) => {
    e.preventDefault();
    setDragOver(true);
  };
  const handleDragLeave = () => setDragOver(false);

  // Poll job status — uses real stage from backend
  const startPolling = useCallback((id) => {
    slowTimerRef.current = setTimeout(() => setSlowWarning(true), 20000);

    pollIntervalRef.current = setInterval(async () => {
      try {
        const data = await getJobStatus(id);
        // Advance step indicator based on actual backend stage
        if (data.stage && STAGE_TO_STEP[data.stage] !== undefined) {
          setActiveStep(STAGE_TO_STEP[data.stage]);
        }
        if (data.status === "complete") {
          clearInterval(pollIntervalRef.current);
          clearTimeout(slowTimerRef.current);
          setJobDetails(data);
          setJobStatus("complete");
          setActiveStep(PIPELINE_STEPS.length - 1);
          setSlowWarning(false);
        } else if (data.status === "error") {
          clearInterval(pollIntervalRef.current);
          clearTimeout(slowTimerRef.current);
          setJobStatus("error");
          setErrorMsg(data.error_message || "An unexpected error occurred during synthesis.");
          setSlowWarning(false);
        }
      } catch (err) {
        console.warn("Polling warning:", err.message);
      }
    }, 2500);
  }, []);

  // Submit
  const handleSubmit = useCallback(async () => {
    if (!videoFile || !targetLang) return;

    setJobStatus("uploading");
    setErrorMsg(null);
    setUploadWarning(null);
    setSlowWarning(false);
    setActiveStep(0);

    try {
      const result = await uploadVideo(videoFile, targetLang, sourceLang, lipSync && lipSyncAvailable, numSpeakers);
      const id = result.job_id || result; // handle both old and new response shapes
      if (result.warning) setUploadWarning(result.warning);
      setJobId(id);
      setJobStatus("processing");
      startPolling(id);
    } catch (err) {
      setJobStatus("error");
      setErrorMsg(err.message);
    }
  }, [videoFile, targetLang, sourceLang, lipSync, lipSyncAvailable, numSpeakers, startPolling]);

  // Reset form
  const handleReset = useCallback(() => {
    clearInterval(pollIntervalRef.current);
    clearTimeout(slowTimerRef.current);
    setVideoFile(null);
    setIsRecordedClip(false);
    setJobId(null);
    setJobDetails(null);
    setJobStatus("idle");
    setErrorMsg(null);
    setUploadWarning(null);
    setSlowWarning(false);
    setActiveStep(0);
    if (fileInputRef.current) fileInputRef.current.value = "";
  }, []);

  const isIdle = jobStatus === "idle";
  const isUploading = jobStatus === "uploading";
  const isProcessing = jobStatus === "processing";
  const isComplete = jobStatus === "complete";
  const isError = jobStatus === "error";
  const isBusy = isUploading || isProcessing;
  const canSubmit = !!videoFile && !!targetLang && isIdle;

  const currentLangObj = languages.find((l) => l.code === targetLang);

  return (
    <div className="app-container">
      {/* ── Navigation / App Bar ── */}
      <nav className="navbar" aria-label="Top navigation">
        <div className="brand">
          <div className="brand-icon-wrapper">
            <Mic size={20} strokeWidth={2.2} />
          </div>
          <div className="brand-text">
            <span className="brand-title">Echora</span>
            <span className="brand-tagline">Autonomous Voice Dubbing</span>
          </div>
        </div>

        <div className="nav-badges">
          <div className="badge badge-navy">
            <span className="badge-pulse-dot" />
            <span>Pipeline Online</span>
          </div>
          <div className="badge badge-permission" title="Full execution granted without prompts">
            <ShieldCheck size={14} strokeWidth={2.2} />
            <span>Full Grant Active</span>
          </div>
        </div>
      </nav>

      {/* ── Hero Section ── */}
      <section className="hero-section">
        <div className="hero-pill">
          <Sparkles size={14} color="#1d4ed8" strokeWidth={2.2} />
          <span>Speaker-Preserved Multilingual Synthesis</span>
        </div>
        <h1 className="hero-title">High-Fidelity AI Video Dubbing</h1>
        <p className="hero-subtitle">
          Translate short video content seamlessly across languages while retaining
          the speaker's original vocal tone, cadence, and prosody.
        </p>
      </section>

      {/* ── Main Workspace Card ── */}
      <main className="workspace-card" role="main">
        {/* Step Indicator Header */}
        <div className="stepper-header" aria-label="Pipeline sequence">
          <div className={`step-indicator ${isIdle ? "active" : "completed"}`}>
            <div className="step-number">1</div>
            <div className="step-content">
              <span className="step-title">Source Media</span>
              <span className="step-desc">Upload video file</span>
            </div>
          </div>
          <div className={`step-indicator ${isIdle && videoFile ? "active" : isBusy || isComplete ? "completed" : ""}`}>
            <div className="step-number">2</div>
            <div className="step-content">
              <span className="step-title">Target Language</span>
              <span className="step-desc">Select translation</span>
            </div>
          </div>
          <div className={`step-indicator ${isBusy ? "active" : isComplete ? "completed" : ""}`}>
            <div className="step-number">3</div>
            <div className="step-content">
              <span className="step-title">Synthesis</span>
              <span className="step-desc">Voice clone &amp; remux</span>
            </div>
          </div>
        </div>

        {/* ── Idle State: Upload & Configure ── */}
        {isIdle && (
          <div>
            {/* Step 1: Video File Selection */}
            <div className="form-section-title">
              <FileVideo size={18} className="form-section-icon" strokeWidth={2.2} />
              <span>Step 1: Provide Video Source</span>
            </div>

            {!videoFile ? (
              <div>
                {/* Switcher: Upload File vs Live Camera */}
                <div className="source-mode-switcher">
                  <button
                    type="button"
                    className={`source-mode-btn ${inputMode === "upload" ? "active" : ""}`}
                    onClick={() => setInputMode("upload")}
                    aria-label="Upload Video File"
                  >
                    <UploadCloud size={16} />
                    <span>Upload Video File</span>
                  </button>
                  <button
                    type="button"
                    className={`source-mode-btn ${inputMode === "camera" ? "active" : ""}`}
                    onClick={() => setInputMode("camera")}
                    aria-label="Open Live Camera"
                  >
                    <Camera size={16} />
                    <span>Open Live Camera</span>
                    <span className="source-mode-badge">Live</span>
                  </button>
                </div>

                {inputMode === "camera" ? (
                  <CameraRecorder
                    onRecordingComplete={handleRecordingComplete}
                    onCancel={() => setInputMode("upload")}
                  />
                ) : (
                  <div
                    id="dropzone"
                    className={`dropzone ${dragOver ? "drag-over" : ""}`}
                    onClick={() => fileInputRef.current?.click()}
                    onDrop={handleDrop}
                    onDragOver={handleDragOver}
                    onDragLeave={handleDragLeave}
                    role="button"
                    tabIndex={0}
                    aria-label="Upload video file"
                    onKeyDown={(e) => e.key === "Enter" && fileInputRef.current?.click()}
                  >
                    <div className="dropzone-icon-circle">
                      <UploadCloud size={28} strokeWidth={2} />
                    </div>
                    <div>
                      <p className="dropzone-heading">Drop your video here, or browse device</p>
                      <p className="dropzone-subtext">Click anywhere in this area to select your clip</p>
                    </div>
                    <span className="dropzone-format-badge">MP4, MOV, WebM · Up to 60s Recommended</span>
                    <input
                      ref={fileInputRef}
                      type="file"
                      id="video-file-input"
                      accept="video/*"
                      style={{ display: "none" }}
                      onChange={(e) => handleFileSelect(e.target.files?.[0])}
                    />
                  </div>
                )}
              </div>
            ) : (
              <div>
                <div className="file-preview-card">
                  <div className="file-preview-left">
                    <div className="file-preview-thumbnail">
                      {isRecordedClip ? (
                        <Camera size={22} strokeWidth={2.2} />
                      ) : (
                        <Film size={22} strokeWidth={2.2} />
                      )}
                    </div>
                    <div className="file-meta-content">
                      <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
                        <span className="file-meta-name" title={videoFile.name}>{videoFile.name}</span>
                        {isRecordedClip && (
                          <span className="live-badge-card">
                            <span className="badge-pulse-dot" style={{ width: 6, height: 6 }} />
                            Live Camera
                          </span>
                        )}
                      </div>
                      <div className="file-meta-sub">
                        <span>{formatBytes(videoFile.size)}</span>
                        <span>•</span>
                        <span className="file-meta-pill">{videoFile.type || "video/mp4"}</span>
                      </div>
                    </div>
                  </div>
                  <div className="file-preview-actions">
                    <button
                      type="button"
                      className="btn-remove-file"
                      onClick={() => {
                        setVideoFile(null);
                        setIsRecordedClip(false);
                      }}
                      aria-label="Remove video file"
                    >
                      <Trash2 size={14} strokeWidth={2} />
                      <span>Remove</span>
                    </button>
                  </div>
                </div>

                {previewUrl && (
                  <div className="video-preview-wrapper">
                    <video
                      src={previewUrl}
                      controls
                      playsInline
                      className="video-preview-element"
                    />
                  </div>
                )}
              </div>
            )}

            <div className="section-divider" />

            {/* Step 2: Spoken language */}
            <div className="form-section-title">
              <Mic size={18} className="form-section-icon" strokeWidth={2.2} />
              <span>Step 2: Language Spoken in the Video</span>
            </div>
            <p style={{ fontSize: "0.78rem", color: "var(--navy-500)", margin: "-4px 0 10px" }}>
              Picking it explicitly is more accurate than auto-detect, especially for short clips.
            </p>

            <div className="language-grid" role="radiogroup" aria-label="Select the spoken language">
              {sourceLanguages.map((lang) => {
                const isSelected = sourceLang === lang.code;
                return (
                  <div
                    key={lang.code}
                    className={`language-card ${isSelected ? "selected" : ""}`}
                    onClick={() => setSourceLang(lang.code)}
                    role="radio"
                    aria-checked={isSelected}
                    tabIndex={0}
                    onKeyDown={(e) => e.key === "Enter" && setSourceLang(lang.code)}
                  >
                    <span className="language-card-name">{lang.name}</span>
                    <span className="language-card-code">{lang.code === "auto" ? "AUTO" : lang.code.toUpperCase()}</span>
                  </div>
                );
              })}
            </div>

            <div style={{ marginTop: "14px", textAlign: "left" }}>
              <span style={{ fontSize: "0.86rem", fontWeight: 600 }}>How many people speak?</span>
              <span style={{ display: "block", fontSize: "0.76rem", color: "var(--navy-500)", margin: "2px 0 8px" }}>
                Each person gets their own cloned voice. Auto-detect works for most videos; choose the number if
                two similar-sounding voices get mixed up.
              </span>
              <div className="language-grid" role="radiogroup" aria-label="Number of speakers">
                {["auto", "1", "2", "3", "4"].map((n) => (
                  <div
                    key={n}
                    className={`language-card ${numSpeakers === n ? "selected" : ""}`}
                    onClick={() => setNumSpeakers(n)}
                    role="radio"
                    aria-checked={numSpeakers === n}
                    tabIndex={0}
                    onKeyDown={(e) => e.key === "Enter" && setNumSpeakers(n)}
                  >
                    <span className="language-card-name">{n === "auto" ? "Auto" : n}</span>
                    <span className="language-card-code">{n === "auto" ? "DETECT" : n === "1" ? "PERSON" : "PEOPLE"}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="section-divider" />

            {/* Step 3: Target language */}
            <div className="form-section-title">
              <Globe size={18} className="form-section-icon" strokeWidth={2.2} />
              <span>Step 3: Dub Into</span>
            </div>

            <div className="language-grid" role="radiogroup" aria-label="Select target language">
              {languages.map((lang) => {
                const isSelected = targetLang === lang.code;
                return (
                  <div
                    key={lang.code}
                    className={`language-card ${isSelected ? "selected" : ""}`}
                    onClick={() => setTargetLang(lang.code)}
                    role="radio"
                    aria-checked={isSelected}
                    tabIndex={0}
                    onKeyDown={(e) => e.key === "Enter" && setTargetLang(lang.code)}
                  >
                    <span className="language-card-name">{lang.name}</span>
                    <span className="language-card-code">{lang.code.toUpperCase()}</span>
                  </div>
                );
              })}
            </div>

            {langsError && (
              <p style={{ fontSize: "0.78rem", color: "var(--warning)", marginTop: "8px", fontWeight: 500 }}>
                Backend connection notice: defaulted to local language table.
              </p>
            )}

            {lipSyncAvailable && (
              <>
                <div className="section-divider" />
                <label
                  htmlFor="lip-sync-toggle"
                  style={{ display: "flex", gap: "10px", alignItems: "flex-start", cursor: "pointer", textAlign: "left" }}
                >
                  <input
                    id="lip-sync-toggle"
                    type="checkbox"
                    checked={lipSync}
                    onChange={(e) => setLipSync(e.target.checked)}
                    style={{ marginTop: "4px", width: "16px", height: "16px" }}
                  />
                  <span>
                    <strong style={{ fontSize: "0.9rem" }}>Lip sync the speaker</strong>
                    <span style={{ display: "block", fontSize: "0.78rem", color: "var(--navy-500)" }}>
                      Redraws the main face's mouth to match the new speech (Wav2Lip, runs on CPU — adds a few
                      minutes). Personal / non-commercial use only.
                    </span>
                  </span>
                </label>
              </>
            )}

            <div className="section-divider" />

            {/* Direct Permission & Submit Section */}
            <div className="permission-grant-bar">
              <div className="permission-grant-left">
                <ShieldCheck size={16} color="#1d4ed8" strokeWidth={2.4} />
                <span>Execution Grant: Full Direct Access Enabled</span>
              </div>
              <div className="permission-grant-right">
                Zero Confirmation Friction
              </div>
            </div>

            <button
              id="dub-btn"
              type="button"
              className="btn-submit-action"
              onClick={handleSubmit}
              disabled={!canSubmit}
              aria-label="Execute video dubbing pipeline"
            >
              {canSubmit ? (
                <>
                  <Sparkles size={18} strokeWidth={2.2} />
                  <span>Execute Dubbing Pipeline ({currentLangObj?.name || "Selected"})</span>
                  <ArrowRight size={18} strokeWidth={2.2} />
                </>
              ) : (
                <span>Upload a video to enable dubbing</span>
              )}
            </button>
          </div>
        )}

        {/* ── Uploading State ── */}
        {isUploading && (
          <div className="processing-container" aria-live="polite">
            <div className="spinner-navy" role="status" aria-label="Uploading media" />
            <h2 className="processing-title">Transferring Source Media</h2>
            <p className="processing-subtitle">
              Securely uploading your video to the local inference engine...
            </p>
          </div>
        )}

        {/* ── Processing State ── */}
        {isProcessing && (
          <div className="processing-container" aria-live="polite">
            <div className="spinner-navy" role="status" aria-label="Synthesizing media" />
            <h2 className="processing-title">Synthesis in Progress</h2>
            <p className="processing-subtitle">
              Running deep neural pipeline: transcription, translation, and speaker voice cloning.
            </p>

            <div className="pipeline-stepper" aria-label="Pipeline progression">
              {PIPELINE_STEPS.map((s, i) => {
                const IconComponent = s.icon;
                const isStepCompleted = i < activeStep;
                const isStepActive = i === activeStep;
                const stepClass = isStepCompleted ? "completed" : isStepActive ? "active" : "pending";

                return (
                  <div key={s.id} className={`pipeline-stage-item ${stepClass}`}>
                    <div className="pipeline-stage-left">
                      <div className="pipeline-stage-icon-circle">
                        {isStepCompleted ? (
                          <CheckCircle2 size={16} strokeWidth={2.4} />
                        ) : (
                          <IconComponent size={16} strokeWidth={2.2} />
                        )}
                      </div>
                      <div style={{ textAlign: "left" }}>
                        <div className="pipeline-stage-label">{s.label}</div>
                        <div style={{ fontSize: "0.74rem", color: "var(--navy-500)" }}>{s.detail}</div>
                      </div>
                    </div>
                    <span className="pipeline-stage-status">
                      {isStepCompleted ? "Completed" : isStepActive ? "Active" : "Queued"}
                    </span>
                  </div>
                );
              })}
            </div>

            {slowWarning && (
              <div className="notice-box" role="status">
                <Cpu size={18} color="#0f172a" strokeWidth={2} style={{ flexShrink: 0 }} />
                <span>
                  First-run initialisation: Neural models are loading into system memory. Subsequent executions will run significantly faster.
                </span>
              </div>
            )}
          </div>
        )}

        {/* ── Completed State ── */}
        {isComplete && (
          <div className="completed-container" aria-live="polite">
            <div className="completed-badge-icon">
              <CheckCircle2 size={28} strokeWidth={2.2} />
            </div>
            <h2 className="completed-title">Dubbed Video Synthesized</h2>
            <p className="completed-subtitle">
              Your video has been rendered with the cloned vocal signature and synchronized audio.
            </p>

            {jobDetails?.acoustic_meta && (
              <div className="acoustic-verification-panel">
                <div className="acoustic-panel-header">
                  <div className="acoustic-panel-badge">
                    <CheckCircle2 size={16} strokeWidth={2.4} />
                    <span>
                      {jobDetails.acoustic_meta.is_cloning
                        ? <>Original-speaker conditioned dubbing via <strong>{jobDetails.acoustic_meta.model_version || jobDetails.acoustic_meta.backend}</strong></>
                        : <span style={{color:"#b45309"}}>⚠ Fallback: {jobDetails.acoustic_meta.fallback_reason || "Non-identity synthesis"}</span>
                      }
                    </span>
                  </div>
                </div>

                {jobDetails.acoustic_meta.fallback_used && (
                  <div style={{padding:"0.5rem 0.75rem",background:"#fef3c7",borderRadius:"6px",fontSize:"0.78rem",color:"#92400e",margin:"0.5rem 0"}}>
                    ⚠ <strong>Fallback active:</strong> {jobDetails.acoustic_meta.fallback_reason}
                  </div>
                )}

                <div className="acoustic-metrics-grid">
                  <div className="acoustic-metric-item">
                    <span className="metric-label">Speaker F0 (Pitch)</span>
                    <span className="metric-value">
                      {jobDetails.acoustic_meta?.f0 ? `${jobDetails.acoustic_meta.f0} Hz` : "—"}
                    </span>
                  </div>
                  <div className="acoustic-metric-item">
                    <span className="metric-label">Voice Presentation</span>
                    <span className="metric-value" title={jobDetails.acoustic_meta?.presentation_note}>
                      {jobDetails.acoustic_meta?.presentation || "—"}
                      {jobDetails.acoustic_meta?.presentation_confidence
                        ? ` (${Math.round(jobDetails.acoustic_meta.presentation_confidence * 100)}% est.)`
                        : ""}
                      {" ⓘ"}
                    </span>
                  </div>
                  <div className="acoustic-metric-item">
                    <span className="metric-label">Speech Onset Sync</span>
                    <span className="metric-value">
                      {jobDetails.acoustic_meta?.speech_start !== undefined
                        ? `+${jobDetails.acoustic_meta.speech_start}s aligned`
                        : "synced"}
                    </span>
                  </div>
                  <div className="acoustic-metric-item">
                    <span className="metric-label">Synthesis Model</span>
                    <span className="metric-value">{jobDetails.acoustic_meta?.backend || "—"}</span>
                  </div>
                </div>

                {jobDetails.acoustic_meta?.presentation_note && (
                  <p style={{fontSize:"0.72rem",color:"#64748b",margin:"0.5rem 0 0",fontStyle:"italic"}}>
                    {jobDetails.acoustic_meta.presentation_note}
                  </p>
                )}
              </div>
            )}

            {(jobDetails?.transcript || jobDetails?.translated_text) && (
              <div className="acoustic-verification-panel" style={{ textAlign: "left" }}>
                <div className="acoustic-panel-header">
                  <div className="acoustic-panel-badge">
                    <Globe size={16} strokeWidth={2.4} />
                    <span>Check the meaning</span>
                  </div>
                </div>
                {(jobDetails.acoustic_meta?.script?.length > 1 || jobDetails.acoustic_meta?.num_speakers > 1) ? (
                  <div style={{ display: "grid", gap: "8px", marginTop: "8px" }}>
                    <span className="metric-label">
                      {jobDetails.acoustic_meta.num_speakers} speaker(s) · {jobDetails.acoustic_meta.script.length} line(s)
                      {jobDetails.acoustic_meta.translation_provider ? ` · ${jobDetails.acoustic_meta.translation_provider}` : ""}
                    </span>
                    {jobDetails.acoustic_meta.script.map((ln) => (
                      <div
                        key={ln.id}
                        style={{ borderLeft: `3px solid ${SPEAKER_COLORS[(ln.speaker - 1) % SPEAKER_COLORS.length]}`, paddingLeft: "10px" }}
                      >
                        <div style={{ fontSize: "0.72rem", fontWeight: 700, color: SPEAKER_COLORS[(ln.speaker - 1) % SPEAKER_COLORS.length] }}>
                          Speaker {ln.speaker} · {fmtTime(ln.start)}–{fmtTime(ln.end)}
                        </div>
                        <div style={{ fontSize: "0.84rem", lineHeight: 1.45 }}>{ln.corrected || ln.text}</div>
                        <div style={{ fontSize: "0.84rem", lineHeight: 1.45, color: "var(--navy-500)" }}>→ {ln.translation || "—"}</div>
                      </div>
                    ))}
                  </div>
                ) : (
                <div style={{ display: "grid", gap: "10px", marginTop: "8px" }}>
                  <div>
                    <span className="metric-label">
                      Heard ({(jobDetails.source_lang || "auto").toUpperCase()}
                      {jobDetails.acoustic_meta?.asr_model ? ` · ${jobDetails.acoustic_meta.asr_model}` : ""})
                    </span>
                    <p style={{ margin: "4px 0 0", fontSize: "0.86rem", lineHeight: 1.5 }}>{jobDetails.transcript || "—"}</p>
                  </div>
                  {jobDetails.acoustic_meta?.corrected_transcript &&
                    jobDetails.acoustic_meta.corrected_transcript !== jobDetails.transcript && (
                    <div>
                      <span className="metric-label">Corrected by the translator (listened to the audio)</span>
                      <p style={{ margin: "4px 0 0", fontSize: "0.86rem", lineHeight: 1.5 }}>
                        {jobDetails.acoustic_meta.corrected_transcript}
                      </p>
                    </div>
                  )}
                  <div>
                    <span className="metric-label">
                      Dubbed as ({(jobDetails.target_lang || "").toUpperCase()}
                      {jobDetails.acoustic_meta?.translation_provider ? ` · ${jobDetails.acoustic_meta.translation_provider}` : ""})
                    </span>
                    <p style={{ margin: "4px 0 0", fontSize: "0.86rem", lineHeight: 1.5 }}>{jobDetails.translated_text || "—"}</p>
                  </div>
                </div>
                )}
                {jobDetails.acoustic_meta?.translation_provider &&
                  !String(jobDetails.acoustic_meta.translation_provider).startsWith("gemini") && (
                  <div style={{ padding: "0.5rem 0.75rem", background: "#eff6ff", borderRadius: "6px", fontSize: "0.78rem", color: "#1e3a8a", marginTop: "0.6rem" }}>
                    ℹ Translated with {jobDetails.acoustic_meta.translation_provider}, which is literal and often misses
                    colloquial meaning. Add a free <code>GEMINI_API_KEY</code> to <code>backend/.env</code> for
                    much better translations.
                  </div>
                )}
                {jobDetails.acoustic_meta?.language_forced === false &&
                  jobDetails.acoustic_meta?.language_probability > 0 &&
                  jobDetails.acoustic_meta.language_probability < 0.6 && (
                  <div style={{ padding: "0.5rem 0.75rem", background: "#fef3c7", borderRadius: "6px", fontSize: "0.78rem", color: "#92400e", marginTop: "0.6rem" }}>
                    ⚠ The spoken language was auto-detected with low confidence
                    ({Math.round(jobDetails.acoustic_meta.language_probability * 100)}%). If the transcript looks wrong,
                    run it again with the spoken language selected.
                  </div>
                )}
              </div>
            )}

            {jobDetails?.acoustic_meta?.lip_sync && (
              <div
                style={{
                  padding: "0.5rem 0.75rem", borderRadius: "6px", fontSize: "0.78rem", margin: "0 0 0.75rem",
                  background: jobDetails.acoustic_meta.lip_sync.error ? "#fef3c7" : "#ecfdf5",
                  color: jobDetails.acoustic_meta.lip_sync.error ? "#92400e" : "#065f46",
                }}
              >
                {jobDetails.acoustic_meta.lip_sync.error
                  ? <>⚠ Lip sync was skipped: {jobDetails.acoustic_meta.lip_sync.error}</>
                  : <>
                      👄 Lip synced {jobDetails.acoustic_meta.lip_sync.synced_frames} of {jobDetails.acoustic_meta.lip_sync.frames} frames.
                      {(jobDetails.acoustic_meta.lip_sync.speakers || []).map((s) => (
                        <span key={s.speaker} style={{ display: "block" }}>
                          Speaker {s.speaker}: {s.face_found
                            ? `face found, ${s.frames_synced} frames synced`
                            : "not visible on screen (voice only)"}
                        </span>
                      ))}
                    </>}
              </div>
            )}

            <div className="output-player-wrapper">
              <video
                src={getDownloadUrl(jobId)}
                controls
                autoPlay
                playsInline
                className="output-player-element"
              />
            </div>

            <div className="completed-actions">
              <a
                id="download-link"
                className="btn-download-primary"
                href={getDownloadUrl(jobId)}
                download={`echora_${jobId}.mp4`}
                aria-label="Download synthesized video file"
              >
                <Download size={18} strokeWidth={2.2} />
                <span>Download Dubbed Video</span>
              </a>

              <button
                type="button"
                className="btn-reset-secondary"
                onClick={handleReset}
                aria-label="Process another video"
              >
                <RotateCcw size={16} strokeWidth={2} />
                <span>Process Another</span>
              </button>
            </div>
          </div>
        )}

        {/* ── Error State ── */}
        {isError && (
          <div className="error-container" aria-live="assertive">
            <div className="error-badge-icon">
              <AlertCircle size={28} strokeWidth={2.2} />
            </div>
            <h2 className="error-title">Synthesis Interrupted</h2>
            <p className="processing-subtitle">
              The neural pipeline encountered an unexpected issue while processing the media stream.
            </p>

            {errorMsg && (
              <div className="error-message-box">
                {errorMsg}
              </div>
            )}

            <button
              type="button"
              className="btn-submit-action"
              style={{ maxWidth: "280px" }}
              onClick={handleReset}
              aria-label="Reset and try again"
            >
              <RotateCcw size={16} strokeWidth={2} />
              <span>Retry Pipeline</span>
            </button>
          </div>
        )}
      </main>

      {/* ── Architectural Features Strip ── */}
      <div className="features-strip" aria-label="System architecture">
        {[
          { label: "Whisper large-v3-turbo",   icon: Mic },
          { label: "Demucs Voice Separation",  icon: Layers },
          { label: "Translation",              icon: Globe },
          { label: "Chatterbox Multilingual",  icon: Wand2 },
          { label: "IndicF5 (Indian Lang.)",   icon: Cpu },
          { label: "FFmpeg AV Assembly",       icon: Film },
        ].map(({ label, icon: Icon }) => (
          <div className="feature-pill-badge" key={label}>
            <Icon size={14} className="feature-pill-icon" strokeWidth={2} />
            <span>{label}</span>
          </div>
        ))}
      </div>

      {/* ── Global Footer ── */}
      <footer className="global-footer">
        <p className="footer-copy">Echora Neural Dubbing Engine · Full Local Sovereignty</p>
        <p className="footer-tech">Engineered with FastAPI · PyTorch · Vite &amp; React · Translation may use Google Translate (see TRANSLATE_PROVIDERS)</p>
      </footer>
    </div>
  );
}
