import "./WelcomeScreen.css";

const SUGGESTIONS = [
  {
    icon: "🎯",
    title: "Should user 42 watch Star Wars?",
    desc: "Get a specific recommendation for any user-movie pair",
  },
  {
    icon: "🍿",
    title: "Recommend movies for user 10",
    desc: "Personalized top picks based on taste profile",
  },
  {
    icon: "🔍",
    title: "Find sci-fi movies from the 90s",
    desc: "Search movies by genre, year, or keyword",
  },
  {
    icon: "👤",
    title: "Tell me about user 5's preferences",
    desc: "Explore watch history and genre tastes",
  },
];

export default function WelcomeScreen({ onSuggestionClick, backendReady }) {
  return (
    <div className="welcome-container" id="welcome-screen">
      <div className="welcome-icon">🎬</div>
      <h1 className="welcome-title">CineMatch</h1>
      <p className="welcome-subtitle">
        AI movie recommendation assistant backed by collaborative filtering on MovieLens 100K.
      </p>
      <div className="suggestion-grid">
        {SUGGESTIONS.map((s, i) => (
          <button key={i} className="suggestion-chip" onClick={() => onSuggestionClick(s.title)} id={`suggestion-${i}`}>
            <span className="suggestion-chip-icon">{s.icon}</span>
            <div className="suggestion-chip-content">
              <div className="suggestion-chip-title">{s.title}</div>
              <div className="suggestion-chip-desc">{s.desc}</div>
            </div>
          </button>
        ))}
      </div>
      <div className="welcome-status">
        <span className={`status-dot${backendReady ? "" : " loading"}`} />
        {backendReady ? "Model loaded · Ready" : "Connecting…"}
      </div>
    </div>
  );
}
