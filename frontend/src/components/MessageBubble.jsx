import ReactMarkdown from "react-markdown";
import "./MessageBubble.css";

export function MessageBubble({ role, content, timestamp }) {
  const time = timestamp
    ? new Date(timestamp * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
    : "";

  return (
    <div className={`message-row ${role}`}>
      <div className={`message-avatar ${role}`}>
        {role === "user" ? "👤" : "🎬"}
      </div>
      <div className={`message-bubble ${role}`}>
        <div className="message-content">
          {role === "assistant" ? (
            <ReactMarkdown>{content}</ReactMarkdown>
          ) : (
            content
          )}
        </div>
        {time && <div className="message-timestamp">{time}</div>}
      </div>
    </div>
  );
}

export function TypingIndicator() {
  return (
    <div className="typing-indicator">
      <div className="message-avatar assistant">🎬</div>
      <div className="typing-dots">
        <span className="typing-dot" />
        <span className="typing-dot" />
        <span className="typing-dot" />
      </div>
    </div>
  );
}
