import { useState, useEffect, useCallback } from "react";
import Sidebar from "./components/Sidebar";
import ChatArea from "./components/ChatArea";
import {
  createSession,
  listSessions,
  getHistory,
  deleteSession,
  healthCheck,
} from "./api";
import "./App.css";

export default function App() {
  const [sessions, setSessions] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [backendReady, setBackendReady] = useState(false);

  // ── Health polling until backend is ready ──────────────
  useEffect(() => {
    let cancelled = false;
    const poll = async () => {
      while (!cancelled) {
        try {
          const h = await healthCheck();
          if (h.status === "ready") {
            setBackendReady(true);
            return;
          }
        } catch {
          // backend not up yet
        }
        await new Promise((r) => setTimeout(r, 2000));
      }
    };
    poll();
    return () => { cancelled = true; };
  }, []);

  // ── Create initial session once backend is ready ───────
  useEffect(() => {
    if (!backendReady) return;
    (async () => {
      try {
        const list = await listSessions();
        setSessions(list);
        if (list.length > 0) {
          setActiveSessionId(list[0].session_id);
          const hist = await getHistory(list[0].session_id);
          setMessages(hist.messages || []);
        } else {
          const { session_id } = await createSession();
          setActiveSessionId(session_id);
          setMessages([]);
          setSessions([{
            session_id,
            title: "New Chat",
            created: Date.now() / 1000,
            message_count: 0,
          }]);
        }
      } catch {
        // fallback: create fresh session
        try {
          const { session_id } = await createSession();
          setActiveSessionId(session_id);
          setMessages([]);
          setSessions([{
            session_id,
            title: "New Chat",
            created: Date.now() / 1000,
            message_count: 0,
          }]);
        } catch { /* backend truly unreachable */ }
      }
    })();
  }, [backendReady]);

  // ── Refresh session list ───────────────────────────────
  const refreshSessions = useCallback(async () => {
    try {
      const list = await listSessions();
      setSessions(list);
    } catch { /* ignore */ }
  }, []);

  // ── Select a session ──────────────────────────────────
  const handleSelectSession = useCallback(async (sid) => {
    setActiveSessionId(sid);
    try {
      const hist = await getHistory(sid);
      setMessages(hist.messages || []);
    } catch {
      setMessages([]);
    }
  }, []);

  // ── New chat ──────────────────────────────────────────
  const handleNewChat = useCallback(async () => {
    try {
      const { session_id } = await createSession();
      setActiveSessionId(session_id);
      setMessages([]);
      setSessions((prev) => [
        {
          session_id,
          title: "New Chat",
          created: Date.now() / 1000,
          message_count: 0,
        },
        ...prev,
      ]);
    } catch { /* ignore */ }
  }, []);

  // ── Delete session ────────────────────────────────────
  const handleDeleteSession = useCallback(async (sid) => {
    try {
      await deleteSession(sid);
      setSessions((prev) => prev.filter((s) => s.session_id !== sid));
      if (activeSessionId === sid) {
        // Switch to another or create new
        const remaining = sessions.filter((s) => s.session_id !== sid);
        if (remaining.length > 0) {
          handleSelectSession(remaining[0].session_id);
        } else {
          handleNewChat();
        }
      }
    } catch { /* ignore */ }
  }, [activeSessionId, sessions, handleSelectSession, handleNewChat]);

  // ── When first message is sent, update session title ──
  const handleFirstMessage = useCallback((msg) => {
    const title = msg.length > 60 ? msg.slice(0, 60) + "…" : msg;
    setSessions((prev) =>
      prev.map((s) =>
        s.session_id === activeSessionId
          ? { ...s, title, message_count: s.message_count + 1 }
          : s
      )
    );
    // Refresh from server after a delay
    setTimeout(refreshSessions, 2000);
  }, [activeSessionId, refreshSessions]);

  return (
    <div className="app-container">
      <Sidebar
        sessions={sessions}
        activeSessionId={activeSessionId}
        onSelectSession={handleSelectSession}
        onNewChat={handleNewChat}
        onDeleteSession={handleDeleteSession}
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
      />
      <main className="main-content">
        <ChatArea
          sessionId={activeSessionId}
          messages={messages}
          setMessages={setMessages}
          backendReady={backendReady}
          onFirstMessage={handleFirstMessage}
        />
      </main>
    </div>
  );
}
