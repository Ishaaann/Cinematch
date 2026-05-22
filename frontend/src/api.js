const API_BASE = "http://localhost:8000";

export async function createSession() {
  const res = await fetch(`${API_BASE}/api/sessions/new`, { method: "POST" });
  if (!res.ok) throw new Error("Failed to create session");
  return res.json(); // { session_id }
}

export async function sendMessage(sessionId, message) {
  const res = await fetch(`${API_BASE}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, message }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Chat request failed");
  }
  return res.json(); // { reply, session_id }
}

export async function listSessions() {
  const res = await fetch(`${API_BASE}/api/sessions`);
  if (!res.ok) throw new Error("Failed to list sessions");
  return res.json(); // [ { session_id, title, created, message_count } ]
}

export async function getHistory(sessionId) {
  const res = await fetch(`${API_BASE}/api/history/${sessionId}`);
  if (!res.ok) throw new Error("Failed to get history");
  return res.json(); // { session_id, messages }
}

export async function deleteSession(sessionId) {
  const res = await fetch(`${API_BASE}/api/history/${sessionId}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error("Failed to delete session");
  return res.json();
}

export async function healthCheck() {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) throw new Error("Backend not ready");
  return res.json();
}
