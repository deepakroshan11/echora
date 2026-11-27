import { useEffect, useState } from "react";
import { Logo } from "./Brand";

/*
 * Opening splash: a film clapperboard snaps ("Action!"), speech bubbles in
 * Indian languages burst out of the scene, fly back in, and the clapperboard
 * turns into the Echora logo before the wordmark bounces in.
 * Tap anywhere to skip.
 */
const BUBBLES = [
  { text: "வணக்கம்", x: -150, y: -110 },
  { text: "नमस्ते", x: 150, y: -120 },
  { text: "హలో", x: -175, y: 40 },
  { text: "ನಮಸ್ಕಾರ", x: 165, y: 55 },
  { text: "Hello", x: 0, y: -175 },
];

export default function Splash({ onDone }) {
  const [leaving, setLeaving] = useState(false);

  useEffect(() => {
    const a = setTimeout(() => setLeaving(true), 2900);
    const b = setTimeout(onDone, 3500);
    return () => { clearTimeout(a); clearTimeout(b); };
  }, [onDone]);

  const skip = () => { setLeaving(true); setTimeout(onDone, 550); };

  return (
    <div className={`bms ${leaving ? "bms-out" : ""}`} onClick={skip} role="presentation">
      <div className="bms-stage">
        {/* sound rings from the clap */}
        <span className="bms-ring" /><span className="bms-ring r2" />

        {/* speech bubbles flying out and back */}
        {BUBBLES.map((b, i) => (
          <span key={b.text} className="bms-bubble"
            style={{ "--x": `${b.x}px`, "--y": `${b.y}px`, animationDelay: `${0.75 + i * 0.06}s` }}>
            {b.text}
          </span>
        ))}

        {/* clapperboard → logo */}
        <svg className="bms-clap" viewBox="0 0 120 100" aria-hidden="true">
          <g className="bms-clap-arm">
            <rect x="8" y="14" width="104" height="18" rx="3" fill="var(--bg)" />
            {[0, 1, 2, 3, 4].map((k) => (
              <path key={k} d={`M${16 + k * 20} 14h10l-8 18h-10z`} fill="var(--ink)" />
            ))}
          </g>
          <rect x="8" y="36" width="104" height="56" rx="5" fill="var(--bg)" />
          <rect x="8" y="36" width="104" height="12" fill="var(--ink)" />
          {[0, 1, 2, 3, 4].map((k) => (
            <path key={k} d={`M${18 + k * 20} 36h10l-8 12h-10z`} fill="var(--bg)" />
          ))}
          <rect x="20" y="58" width="50" height="6" rx="3" fill="var(--primary)" opacity="0.5" />
          <rect x="20" y="70" width="34" height="6" rx="3" fill="var(--primary)" opacity="0.35" />
          <circle cx="92" cy="72" r="9" fill="var(--accent)" />
        </svg>
        <div className="bms-logo"><Logo size={96} /></div>
      </div>

      <div className="bms-word" aria-label="Echora">
        {"ECHORA".split("").map((ch, i) => (
          <span key={i} style={{ animationDelay: `${1.75 + i * 0.06}s` }}>{ch}</span>
        ))}
      </div>
      <p className="bms-tag">Your voice · every language</p>
    </div>
  );
}
