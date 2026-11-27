/** A small looping illustration of what the pipeline is doing right now. */

const bars = (n, cls, x0 = 0, gap = 9, color = "var(--primary)") =>
  Array.from({ length: n }, (_, i) => (
    <rect key={`${cls}${i}`} className={`art-bar ${cls}`} style={{ animationDelay: `${(i % 7) * 0.11}s` }}
      x={x0 + i * gap} y="30" width="5" height="40" rx="2.5" fill={color} />
  ));

export default function StageArt({ stage }) {
  let body;
  switch (stage) {
    case "separating_vocals":
      body = (
        <>
          <g className="art-split-up">{bars(9, "", 34, 9, "var(--primary)")}</g>
          <g className="art-split-down">{bars(9, "", 34, 9, "var(--accent)")}</g>
          <text x="10" y="22" className="art-label">voice</text>
          <text x="10" y="92" className="art-label art-label-coral">music</text>
        </>
      );
      break;
    case "identifying_speakers":
      body = (
        <>
          <g className="art-speaker art-speaker-a">
            <circle cx="45" cy="58" r="16" fill="var(--primary)" />
            <rect x="62" y="22" width="34" height="18" rx="9" fill="var(--primary)" />
          </g>
          <g className="art-speaker art-speaker-b">
            <circle cx="115" cy="58" r="16" fill="var(--accent)" />
            <rect x="64" y="64" width="34" height="18" rx="9" fill="var(--accent)" />
          </g>
        </>
      );
      break;
    case "transcribing":
      body = (
        <>
          {bars(5, "", 14, 8)}
          {[0, 1, 2].map((r) => (
            <rect key={r} className="art-type" style={{ animationDelay: `${r * 0.6}s` }}
              x="62" y={34 + r * 14} width="84" height="6" rx="3" fill="var(--primary)" />
          ))}
        </>
      );
      break;
    case "translating":
      body = (
        <g className="art-scripts">
          {["வணக்கம்", "नमस्ते", "హలో", "Hello"].map((w, k) => (
            <text key={w} x="80" y="62" textAnchor="middle" className="art-word" style={{ animationDelay: `${k * 1}s` }}>{w}</text>
          ))}
        </g>
      );
      break;
    case "synthesizing":
      body = (
        <>
          {[0, 1, 2].map((k) => (
            <circle key={k} className="art-ring" style={{ animationDelay: `${k * 0.6}s` }}
              cx="80" cy="50" r="14" fill="none" stroke="var(--accent)" strokeWidth="2.5" />
          ))}
          <rect x="72" y="32" width="16" height="26" rx="8" fill="var(--primary)" />
          <path d="M66 50a14 14 0 0 0 28 0M80 64v8M72 72h16" stroke="var(--primary)" strokeWidth="3" fill="none" strokeLinecap="round" />
        </>
      );
      break;
    case "lip_syncing":
      body = (
        <>
          <circle cx="80" cy="50" r="34" fill="var(--primary)" />
          <circle cx="68" cy="42" r="4" fill="var(--bg)" />
          <circle cx="92" cy="42" r="4" fill="var(--bg)" />
          <ellipse className="art-mouth" cx="80" cy="62" rx="10" ry="6" fill="var(--accent)" />
        </>
      );
      break;
    case "assembling_video":
      body = (
        <g className="art-film">
          {[0, 1, 2, 3, 4, 5].map((k) => (
            <rect key={k} x={k * 32 - 16} y="28" width="26" height="44" rx="4"
              fill={k % 2 ? "var(--accent)" : "var(--primary)"} opacity={k % 2 ? 0.85 : 1} />
          ))}
        </g>
      );
      break;
    default:
      body = <>{bars(14, "", 18)}</>;
  }
  return (
    <svg className="stage-art" viewBox="0 0 160 100" role="img" aria-label="Working">
      {body}
    </svg>
  );
}
