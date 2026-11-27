import { useEffect, useState } from "react";

/** Echora mark: a speech bubble with live sound bars. */
export function Logo({ size = 44 }) {
  return (
    <svg className="logo" width={size} height={size} viewBox="0 0 48 48" aria-hidden="true">
      <rect width="48" height="48" rx="14" fill="var(--primary)" />
      <path d="M12 14h24a4 4 0 0 1 4 4v12a4 4 0 0 1-4 4H22l-7 6v-6h-3a4 4 0 0 1-4-4V18a4 4 0 0 1 4-4z" fill="var(--bg)" />
      {[0, 1, 2, 3, 4].map((i) => (
        <rect key={i} className={`logo-bar logo-bar-${i}`} x={15 + i * 4} y="19" width="2.4" height="10" rx="1.2" fill="var(--accent)" />
      ))}
    </svg>
  );
}

/** Opening title card: logo, letter-by-letter wordmark, then a curtain wipe. */
export function Splash({ onDone }) {
  const [leaving, setLeaving] = useState(false);
  useEffect(() => {
    const a = setTimeout(() => setLeaving(true), 2000);
    const b = setTimeout(onDone, 2700);
    return () => { clearTimeout(a); clearTimeout(b); };
  }, [onDone]);
  return (
    <div className={`splash ${leaving ? "splash-out" : ""}`} onClick={onDone} role="presentation">
      <div className="splash-logo"><Logo size={84} /></div>
      <div className="splash-word" aria-label="Echora">
        {"ECHORA".split("").map((ch, i) => (
          <span key={i} style={{ animationDelay: `${0.45 + i * 0.07}s` }}>{ch}</span>
        ))}
      </div>
      <p className="splash-tag">Your voice · every language</p>
    </div>
  );
}

const GREETINGS = [
  { text: "வணக்கம்", lang: "Tamil" },
  { text: "नमस्ते", lang: "Hindi" },
  { text: "నమస్కారం", lang: "Telugu" },
  { text: "ನಮಸ್ಕಾರ", lang: "Kannada" },
  { text: "നമസ്കാരം", lang: "Malayalam" },
  { text: "नमस्कार", lang: "Marathi" },
  { text: "Hello", lang: "English" },
];

/** One "hello", re-spoken in a new language every two seconds. */
export function Greeting() {
  const [i, setI] = useState(0);
  useEffect(() => {
    const t = setInterval(() => setI((n) => (n + 1) % GREETINGS.length), 2200);
    return () => clearInterval(t);
  }, []);
  const g = GREETINGS[i];
  return (
    <div className="greeting" aria-live="off">
      <span className="greeting-wave" aria-hidden="true">
        {[0, 1, 2, 3].map((k) => <span key={k} />)}
      </span>
      <span key={i} className="greeting-text">{g.text}</span>
      <span key={`l${i}`} className="greeting-lang">{g.lang}</span>
    </div>
  );
}
