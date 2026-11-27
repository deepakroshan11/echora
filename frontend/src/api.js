/**
 * api.js — Echora API client (v2)
 *
 * Set VITE_API_URL in .env.local for local dev:
 *   VITE_API_URL=http://localhost:8000
 *
 * In production (Vercel), set the env var to your HF Spaces URL:
 *   VITE_API_URL=https://<your-hf-space>.hf.space
 */

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

/**
 * Fetch supported target languages and selectable spoken (source) languages.
 * @returns {Promise<{
 *   languages: Array<{code: string, name: string, cloning: boolean, model: string}>,
 *   sourceLanguages: Array<{code: string, name: string}>,
 * }>}
 */
export async function fetchLanguages() {
  const res = await fetch(`${API_BASE}/languages`);
  if (!res.ok) throw new Error(`Failed to fetch languages: ${res.status}`);
  const data = await res.json();
  return {
    languages: data.languages,
    sourceLanguages: data.source_languages || [],
    lipSyncAvailable: !!data.lip_sync_available,
  };
}

/**
 * Fetch model readiness status.
 * @returns {Promise<object>}
 */
export async function fetchModelStatus() {
  const res = await fetch(`${API_BASE}/model-status`);
  if (!res.ok) throw new Error(`Failed to fetch model status: ${res.status}`);
  return res.json();
}

/**
 * Upload a video file and start the dubbing job.
 * @param {File} videoFile
 * @param {string} targetLanguage  — BCP-47 code (e.g. "en", "ta")
 * @param {string} sourceLanguage  — spoken language code, or "auto" to let Whisper detect it
 * @param {boolean} lipSync        — re-render the speakers' mouths (Wav2Lip, slower)
 * @param {string} numSpeakers     — "auto" or "1".."4": how many people talk in the video
 * @param {boolean} reviewScript   — pause after translation so the script can be edited
 * @returns {Promise<{job_id: string, warning: string|null}>}
 */
export async function uploadVideo(
  videoFile, targetLanguage, sourceLanguage = "auto", lipSync = false, numSpeakers = "auto", reviewScript = false,
) {
  const formData = new FormData();
  formData.append("video", videoFile);
  formData.append("target_language", targetLanguage);
  formData.append("source_language", sourceLanguage || "auto");
  formData.append("lip_sync", lipSync ? "true" : "false");
  formData.append("num_speakers", numSpeakers || "auto");
  formData.append("review_script", reviewScript ? "true" : "false");

  const res = await fetch(`${API_BASE}/upload`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Upload failed: ${res.status}`);
  }

  return res.json(); // { job_id, warning }
}

/**
 * Poll job status.
 * @param {string} jobId
 * @returns {Promise<{
 *   job_id: string,
 *   status: string,
 *   stage: string|null,
 *   error_message: string|null,
 *   acoustic_meta: object|null,
 *   created_at: string|null,
 *   completed_at: string|null,
 * }>}
 */
export async function getJobStatus(jobId) {
  const res = await fetch(`${API_BASE}/status/${jobId}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Status check failed: ${res.status}`);
  }
  return res.json();
}

/**
 * Send the reviewed script (edited translations / speakers) and continue dubbing.
 * @param {string} jobId
 * @param {Array<{id: number, translation: string, speaker: number}>} lines
 */
export async function submitScript(jobId, lines) {
  const res = await fetch(`${API_BASE}/jobs/${jobId}/script`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lines }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Could not submit the script: ${res.status}`);
  }
  return res.json();
}

/**
 * Return the download URL for a completed job.
 * @param {string} jobId
 * @returns {string}
 */
export function getDownloadUrl(jobId) {
  return `${API_BASE}/download/${jobId}`;
}
