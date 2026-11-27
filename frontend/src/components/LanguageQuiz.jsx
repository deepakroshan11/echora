import { useCallback, useState } from "react";

const LANGS = ["Tamil", "Hindi", "Telugu", "Kannada", "Malayalam", "Marathi"];

// Everyday words whose spelling differs between the languages.
const WORDS = [
  { word: "வணக்கம்", lang: "Tamil", meaning: "Hello" },
  { word: "நன்றி", lang: "Tamil", meaning: "Thank you" },
  { word: "தண்ணீர்", lang: "Tamil", meaning: "Water" },
  { word: "नमस्ते", lang: "Hindi", meaning: "Hello" },
  { word: "पानी", lang: "Hindi", meaning: "Water" },
  { word: "दोस्त", lang: "Hindi", meaning: "Friend" },
  { word: "నమస్కారం", lang: "Telugu", meaning: "Hello" },
  { word: "నీళ్ళు", lang: "Telugu", meaning: "Water" },
  { word: "ధన్యవాదాలు", lang: "Telugu", meaning: "Thank you" },
  { word: "ನಮಸ್ಕಾರ", lang: "Kannada", meaning: "Hello" },
  { word: "ನೀರು", lang: "Kannada", meaning: "Water" },
  { word: "ಧನ್ಯವಾದ", lang: "Kannada", meaning: "Thank you" },
  { word: "നമസ്കാരം", lang: "Malayalam", meaning: "Hello" },
  { word: "നന്ദി", lang: "Malayalam", meaning: "Thank you" },
  { word: "വെള്ളം", lang: "Malayalam", meaning: "Water" },
  { word: "पाणी", lang: "Marathi", meaning: "Water" },
  { word: "मित्र", lang: "Marathi", meaning: "Friend" },
  { word: "आभारी आहे", lang: "Marathi", meaning: "Thank you" },
];

const shuffle = (a) => [...a].sort(() => Math.random() - 0.5);

function newRound(prevWord) {
  const pool = WORDS.filter((w) => w.word !== prevWord);
  const q = pool[Math.floor(Math.random() * pool.length)];
  const options = shuffle([q.lang, ...shuffle(LANGS.filter((l) => l !== q.lang)).slice(0, 3)]);
  return { ...q, options };
}

/** "Guess the language" — something to play while the video is being dubbed. */
export default function LanguageQuiz() {
  const [round, setRound] = useState(() => newRound());
  const [picked, setPicked] = useState(null);
  const [score, setScore] = useState({ right: 0, total: 0 });

  const choose = useCallback((lang) => {
    if (picked) return;
    setPicked(lang);
    setScore((s) => ({ right: s.right + (lang === round.lang ? 1 : 0), total: s.total + 1 }));
  }, [picked, round]);

  const next = () => {
    setRound(newRound(round.word));
    setPicked(null);
  };

  return (
    <section className="quiz" aria-label="Guess the language">
      <div className="quiz-head">
        <span className="quiz-title">While you wait · guess the language</span>
        <span className="quiz-score">{score.right}/{score.total}</span>
      </div>
      <p key={round.word} className="quiz-word">{round.word}</p>
      <div className="quiz-options">
        {round.options.map((l) => {
          const state = !picked ? "" : l === round.lang ? "right" : l === picked ? "wrong" : "dim";
          return (
            <button key={l} type="button" className={`quiz-opt ${state}`} onClick={() => choose(l)} disabled={!!picked}>
              {l}
            </button>
          );
        })}
      </div>
      {picked && (
        <div className="quiz-result">
          <span>
            {picked === round.lang ? "Correct! " : `It's ${round.lang}. `}
            It means <strong>“{round.meaning}”</strong>.
          </span>
          <button type="button" className="link" onClick={next}>Next word →</button>
        </div>
      )}
    </section>
  );
}
