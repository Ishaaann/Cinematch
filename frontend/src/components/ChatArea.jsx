import { useState, useRef, useEffect, useCallback } from "react";
import { MessageBubble, TypingIndicator } from "./MessageBubble";
import WelcomeScreen from "./WelcomeScreen";
import { sendMessage } from "../api";
import "./ChatArea.css";

export default function ChatArea({
  sessionId,
  messages,
  setMessages,
  backendReady,
  onFirstMessage,
}) {
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);

  // Auto-scroll to bottom on new messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  // Auto-resize textarea
  useEffect(() => {
    const ta = textareaRef.current;
    if (ta) {
      ta.style.height = "24px";
      ta.style.height = Math.min(ta.scrollHeight, 150) + "px";
    }
  }, [input]);

  const handleSend = useCallback(async (overrideMsg) => {
    const msg = (overrideMsg || input).trim();
    if (!msg || loading || !sessionId) return;

    setInput("");
    setError(null);

    // Add user message optimistically
    const userMsg = { role: "user", content: msg, timestamp: Date.now() / 1000 };
    setMessages((prev) => [...prev, userMsg]);

    // Notify parent (for title update in session list)
    if (messages.length === 0 && onFirstMessage) {
      onFirstMessage(msg);
    }

    setLoading(true);
    try {
      const data = await sendMessage(sessionId, msg);
      const assistantMsg = {
        role: "assistant",
        content: data.reply,
        timestamp: Date.now() / 1000,
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err) {
      setError(err.message || "Something went wrong");
    } finally {
      setLoading(false);
    }
  }, [input, loading, sessionId, messages.length, onFirstMessage, setMessages]);

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const hasMessages = messages.length > 0;

  return (
    <div className="chat-area" id="chat-area">
      {/* Header */}
      <div className="chat-header">
        <span className="chat-header-title">
          {hasMessages ? "CineMatch" : ""}
        </span>
      </div>

      {/* Messages or Welcome */}
      {!hasMessages ? (
        <WelcomeScreen
          onSuggestionClick={(text) => handleSend(text)}
          backendReady={backendReady}
        />
      ) : (
        <div className="chat-messages" id="chat-messages">
          <div className="chat-messages-inner">
            {messages.map((m, i) => (
              <MessageBubble
                key={i}
                role={m.role}
                content={m.content}
                timestamp={m.timestamp}
              />
            ))}
            {loading && <TypingIndicator />}
            <div ref={messagesEndRef} />
          </div>
        </div>
      )}

      {/* Error */}
      {error && (
        <div className="chat-input-area">
          <div className="chat-error">
            ⚠ {error}
            <button className="chat-error-dismiss" onClick={() => setError(null)}>✕</button>
          </div>
        </div>
      )}

      {/* Input */}
      <div className="chat-input-area">
        <div className="chat-input-wrapper">
          <div className="chat-input-container">
            <textarea
              ref={textareaRef}
              className="chat-textarea"
              placeholder="Ask about movies…"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              rows={1}
              disabled={loading || !backendReady}
              id="chat-input"
            />
            <button
              className={`chat-send-btn${input.trim() ? " active" : ""}`}
              onClick={() => handleSend()}
              disabled={!input.trim() || loading || !backendReady}
              id="chat-send-btn"
            >
              ➤
            </button>
          </div>
          <div className="chat-input-hint">
            Press Enter to send · Shift+Enter for new line
          </div>
        </div>
      </div>
    </div>
  );
}
