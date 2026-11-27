import { useEffect, useRef, useState } from "react";

/*
 * Cinematic opening — "retro vinyl" title sequence.
 * dark screen → record thrown in & spinning → ECHORA reveal (flips to தமிழ்)
 * → tonearm drops → ivory burst from the record → zoom toward the viewer.
 * Click / tap skips straight to the burst.
 */
const T = { arm: 1700, flip: 1800, hit: 2150, unflip: 2900, zoom: 3350, gone: 4150 };

export default function Splash({ onDone }) {
  const [phase, setPhase] = useState({ arm: false, flip: false, ivory: false, zoom: false, gone: false });
  const timers = useRef([]);
  const waveRef = useRef(null);
  const stageRef = useRef(null);
  const [burstAt, setBurstAt] = useState({ x: "50%", y: "40%" });

  const set = (patch) => setPhase((p) => ({ ...p, ...patch }));

  const hit = () => {
    const r = stageRef.current?.getBoundingClientRect();
    if (r) setBurstAt({ x: `${r.left + r.width / 2}px`, y: `${r.top + r.height / 2}px` });
    set({ arm: true, ivory: true });
  };

  useEffect(() => {
    const at = (ms, fn) => timers.current.push(setTimeout(fn, ms));
    at(T.arm, () => set({ arm: true }));
    at(T.flip, () => set({ flip: true }));
    at(T.hit, hit);
    at(T.unflip, () => set({ flip: false }));
    at(T.zoom, () => set({ zoom: true }));
    at(T.gone, () => set({ gone: true }));
    at(T.gone + 650, onDone);
    const list = timers.current;
    return () => list.forEach(clearTimeout);
  }, [onDone]);

  // live waveform under the tagline
  useEffect(() => {
    const cv = waveRef.current;
    if (!cv) return undefined;
    const cx = cv.getContext("2d");
    let raf, t = 0;
    const draw = () => {
      const w = (cv.width = cv.clientWidth * 2), h = (cv.height = cv.clientHeight * 2);
      cx.clearRect(0, 0, w, h);
      [["rgba(239,133,87,0.9)", 1], ["rgba(234,230,222,0.45)", 0.6]].forEach(([c, amp], k) => {
        cx.beginPath();
        for (let x = 0; x <= w; x += 4) {
          const env = Math.sin((x / w) * Math.PI);
          const y = h / 2 + Math.sin(x * 0.025 + t * (k ? -1.4 : 2)) * Math.sin(x * 0.007 + t) * env * h * 0.38 * amp;
          x ? cx.lineTo(x, y) : cx.moveTo(x, y);
        }
        cx.strokeStyle = c;
        cx.lineWidth = 3;
        cx.stroke();
      });
      t += 0.05;
      raf = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(raf);
  }, []);

  const skip = () => {
    timers.current.forEach(clearTimeout);
    set({ flip: false });
    hit();
    setTimeout(() => set({ zoom: true }), 450);
    setTimeout(() => set({ gone: true }), 1150);
    setTimeout(onDone, 1750);
  };

  const cls = ["cine", phase.arm && "armdown", phase.flip && "flip", phase.ivory && "ivory", phase.zoom && "zoom", phase.gone && "gone"]
    .filter(Boolean).join(" ");

  return (
    <div className={cls} onClick={skip} role="presentation" style={{ "--bx": burstAt.x, "--by": burstAt.y }}>
      <div className="cine-burst" />
      <div className="cine-grain" />
      {["tl", "tr", "bl", "br"].map((c) => <div key={c} className={`cine-corner ${c}`} />)}
      <div className="cine-hline top" />
      <div className="cine-hline bot" />
      <div className="cine-side left">Echora · Dubbing Engine</div>
      <div className="cine-side right">v3 · 2026</div>

      <div className="cine-content">
        <div className="cine-eyebrow">AI Video Dubbing · Est. 2026</div>

        <div className="vinyl-stage" ref={stageRef}>
          <div className="vinyl-rec">
            <div className="vinyl-ring" /><div className="vinyl-ring" /><div className="vinyl-ring" />
            <div className="vinyl-disc" />
            <div className="vinyl-sheen" />
            <div className="vinyl-label">
              <div className="vinyl-label-logo">ECHO</div>
              <div className="vinyl-label-sub">RA</div>
              <div className="vinyl-hole" />
            </div>
          </div>
          <div className="vinyl-arm" />
        </div>

        <div className="cine-logo" aria-label="Echora">
          <span className="cine-flip" aria-hidden="true">
            <span className="cine-face">ECHORA</span>
            <span className="cine-face cine-back">தமிழ்</span>
          </span>
          <div className="cine-logo-line" />
        </div>
        <div className="cine-tagline">Your Voice — Every Language</div>
        <canvas ref={waveRef} className="cine-wave" />
      </div>

      <div className="cine-bottom">
        <span>Echora · Voice Dubbing Studio</span>
        <span>Tap to skip</span>
      </div>
    </div>
  );
}
