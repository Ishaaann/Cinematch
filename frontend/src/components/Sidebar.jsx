import { useState, useMemo } from "react";
import "./Sidebar.css";

export default function Sidebar({
  sessions,
  activeSessionId,
  onSelectSession,
  onNewChat,
  onDeleteSession,
  collapsed,
  onToggleCollapse,
}) {
  const [searchQuery, setSearchQuery] = useState("");

  const filtered = useMemo(() => {
    if (!searchQuery.trim()) return sessions;
    const q = searchQuery.toLowerCase();
    return sessions.filter((s) =>
      (s.title || "").toLowerCase().includes(q)
    );
  }, [sessions, searchQuery]);

  const formatTime = (ts) => {
    if (!ts) return "";
    const d = new Date(ts * 1000);
    const now = new Date();
    const diffMs = now - d;
    const diffMins = Math.floor(diffMs / 60000);
    if (diffMins < 1) return "Just now";
    if (diffMins < 60) return `${diffMins}m ago`;
    const diffHrs = Math.floor(diffMins / 60);
    if (diffHrs < 24) return `${diffHrs}h ago`;
    return d.toLocaleDateString();
  };

  return (
    <>
      {collapsed && (
        <button
          className="sidebar-open-btn"
          onClick={onToggleCollapse}
          title="Open sidebar"
          id="sidebar-open-btn"
        >
          ☰
        </button>
      )}

      <aside className={`sidebar${collapsed ? " collapsed" : ""}`} id="sidebar">
        {/* Header */}
        <div className="sidebar-header">
          <div className="sidebar-logo">
            <div className="sidebar-logo-icon">🎬</div>
            <span className="sidebar-logo-text">CineMatch</span>
          </div>
          <button
            className="sidebar-collapse-btn"
            onClick={onToggleCollapse}
            title="Collapse sidebar"
            id="sidebar-collapse-btn"
          >
            ✕
          </button>
        </div>

        {/* New Chat */}
        <button className="new-chat-btn" onClick={onNewChat} id="new-chat-btn">
          <span className="new-chat-btn-icon">＋</span>
          New Chat
        </button>

        {/* Search */}
        <div className="sidebar-search">
          <div className="sidebar-search-wrapper">
            <span className="sidebar-search-icon">🔍</span>
            <input
              type="text"
              className="sidebar-search-input"
              placeholder="Search conversations…"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              id="sidebar-search-input"
            />
          </div>
        </div>

        {/* Sessions */}
        <div className="sidebar-section-title">Recent Chats</div>
        <div className="session-list" id="session-list">
          {filtered.length === 0 ? (
            <div className="session-list-empty">
              {searchQuery ? "No matching conversations" : "No conversations yet"}
            </div>
          ) : (
            filtered.map((s) => (
              <div
                key={s.session_id}
                className={`session-item${
                  s.session_id === activeSessionId ? " active" : ""
                }`}
                onClick={() => onSelectSession(s.session_id)}
                id={`session-${s.session_id.slice(0, 8)}`}
              >
                <span className="session-item-icon">💬</span>
                <div className="session-item-content">
                  <div className="session-item-title">
                    {s.title || "New Chat"}
                  </div>
                  <div className="session-item-meta">
                    {formatTime(s.created)}
                    {s.message_count > 0 && ` · ${s.message_count} msgs`}
                  </div>
                </div>
                <button
                  className="session-delete-btn"
                  onClick={(e) => {
                    e.stopPropagation();
                    onDeleteSession(s.session_id);
                  }}
                  title="Delete conversation"
                >
                  🗑
                </button>
              </div>
            ))
          )}
        </div>
      </aside>
    </>
  );
}
