"""
FastAPI backend — wraps the existing MovieChatbot pipeline.

Startup:  loads data, trains CF model, builds search index.
Runtime:  per-session chatbot instances sharing the same model.
"""

import sys
import io
import uuid
import time
from contextlib import asynccontextmanager
from collections import OrderedDict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Existing pipeline imports ──────────────────────────────────
from data_loader import load_data, train_test_split
from model import MatrixFactorization
from evaluation import evaluate_model
from rag_pipeline import build_search_index
from chatbot import MovieChatbot


# ── Shared state ───────────────────────────────────────────────
_state = {
    "model": None,
    "train_df": None,
    "movies_df": None,
    "users_df": None,
    "search_index": None,
    "ndcg": 0.0,
    "hit_rate": 0.0,
}

# session_id → { "bot": MovieChatbot, "messages": [...], "created": float, "title": str }
_sessions: OrderedDict[str, dict] = OrderedDict()

MAX_SESSIONS = 50


# ── Startup / Shutdown ─────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load data, train model, build index on startup."""
    print("[API] Initializing pipeline …")

    # Suppress noisy training output
    _old_out, _old_err = sys.stdout, sys.stderr
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()

    try:
        ratings, movies, users = load_data()
        train_df, test_df = train_test_split(ratings)

        n_users = ratings["user_id"].max()
        n_items = ratings["movie_id"].max()

        model = MatrixFactorization(n_users, n_items)
        model.fit_mse(train_df)
        model.fit_bpr(train_df)
        search_index = build_search_index(movies)
    finally:
        sys.stdout = _old_out
        sys.stderr = _old_err

    # Evaluate (prints metrics)
    ndcg, hit = evaluate_model(model, train_df, test_df, n_items)

    _state["model"] = model
    _state["train_df"] = train_df
    _state["movies_df"] = movies
    _state["users_df"] = users
    _state["search_index"] = search_index
    _state["ndcg"] = ndcg
    _state["hit_rate"] = hit

    print(f"[API] Ready — NDCG={ndcg:.4f}  HitRate={hit:.4f}")
    yield
    print("[API] Shutting down.")


# ── App ────────────────────────────────────────────────────────
app = FastAPI(title="Movie Recommender API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helpers ────────────────────────────────────────────────────

def _new_bot() -> MovieChatbot:
    return MovieChatbot(
        _state["model"],
        _state["train_df"],
        _state["movies_df"],
        _state["users_df"],
        _state["search_index"],
    )


def _get_session(session_id: str) -> dict:
    if session_id not in _sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    return _sessions[session_id]


def _make_title(msg: str) -> str:
    """First 60 chars of the first user message as session title."""
    clean = msg.strip().replace("\n", " ")
    return clean[:60] + ("…" if len(clean) > 60 else "")


# ── Request / Response schemas ─────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    session_id: str


class ChatResponse(BaseModel):
    reply: str
    session_id: str


class NewSessionResponse(BaseModel):
    session_id: str


class SessionInfo(BaseModel):
    session_id: str
    title: str
    created: float
    message_count: int


# ── Endpoints ──────────────────────────────────────────────────

@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Send a message and get a reply."""
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Empty message")

    # Auto-create session if missing
    if req.session_id not in _sessions:
        _sessions[req.session_id] = {
            "bot": _new_bot(),
            "messages": [],
            "created": time.time(),
            "title": "",
        }

    session = _sessions[req.session_id]

    # Set title from first message
    if not session["title"]:
        session["title"] = _make_title(req.message)

    # Record user message
    session["messages"].append({
        "role": "user",
        "content": req.message,
        "timestamp": time.time(),
    })

    # Get reply from chatbot
    reply = session["bot"].respond(req.message)

    # Record assistant message
    session["messages"].append({
        "role": "assistant",
        "content": reply,
        "timestamp": time.time(),
    })

    # Evict oldest session if over limit
    if len(_sessions) > MAX_SESSIONS:
        _sessions.popitem(last=False)

    return ChatResponse(reply=reply, session_id=req.session_id)


@app.post("/api/sessions/new", response_model=NewSessionResponse)
async def new_session():
    """Create a fresh chat session."""
    sid = str(uuid.uuid4())
    _sessions[sid] = {
        "bot": _new_bot(),
        "messages": [],
        "created": time.time(),
        "title": "",
    }
    return NewSessionResponse(session_id=sid)


@app.get("/api/sessions", response_model=list[SessionInfo])
async def list_sessions():
    """List all sessions (newest first)."""
    result = []
    for sid, s in reversed(_sessions.items()):
        result.append(SessionInfo(
            session_id=sid,
            title=s["title"] or "New Chat",
            created=s["created"],
            message_count=len(s["messages"]),
        ))
    return result


@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    """Return full message history for a session."""
    session = _get_session(session_id)
    return {"session_id": session_id, "messages": session["messages"]}


@app.delete("/api/history/{session_id}")
async def delete_session(session_id: str):
    """Delete a session and its history."""
    if session_id in _sessions:
        del _sessions[session_id]
    return {"ok": True}


@app.get("/api/health")
async def health():
    """Health check with model metrics."""
    return {
        "status": "ready" if _state["model"] is not None else "loading",
        "ndcg": _state["ndcg"],
        "hit_rate": _state["hit_rate"],
    }
