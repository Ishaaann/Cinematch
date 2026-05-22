"""
Intent Router — LLM-based query classification + entity extraction.

Uses raw Groq SDK (no LangChain) for Python 3.14 compatibility.
Combines an LLM classifier with a robust regex fallback.
"""

import json
import re
from groq import Groq
from config import GROQ_API_KEY, GROQ_MODEL


# ── The classification prompt ───────────────────────────────────
ROUTER_SYSTEM_PROMPT = """You are an intent classifier for a movie recommendation chatbot backed by the MovieLens 100K dataset.

Given a user query, output **ONLY** a valid JSON object (NO prose, NO markdown fences).

Schema:
{
  "intent": one of ["specific_recommendation", "personalized_recommendation", "movie_search", "user_profile", "general"],
  "user_id": integer or null,
  "movie_name": string or null,
  "movie_id": integer or null,
  "context": string or null
}

═══ INTENT DEFINITIONS ═══

● specific_recommendation
  The user asks whether a SPECIFIC movie suits a SPECIFIC user.
  REQUIRES: user_id AND (movie_name OR movie_id).
  Triggers:
    • "Should user X watch Y?"
    • "Would user X enjoy Y?"
    • "Recommend Z to user X"
    • "Is movie Y good for user X?"
    • "Will I (user X) like movie Y?"

● personalized_recommendation
  The user identifies themselves (or names a user ID) and wants movie suggestions.
  REQUIRES: user_id.  movie_name is usually null.
  Optional context = mood, occasion, genre preference.
  Triggers:
    • "I'm user X, suggest movies"
    • "Recommend movies for user X"
    • "User X feeling sad, what to watch?"
    • "I'm user X, I want action movies"
    • "Give me recommendations, I am user X"
    • "suggest some romcoms for user X"

● movie_search
  The user wants to DISCOVER or FIND movies by genre, year, theme, or keyword.
  NO user ID needed.
  Triggers:
    • "Show me sci-fi movies"
    • "What comedies from the 90s do you have?"
    • "Find movies like Toy Story"
    • "Any horror films?"
    • "Movies about time travel"

● user_profile
  The user asks about a user's demographics, watch history, or taste.
  REQUIRES: user_id.
  Triggers:
    • "Tell me about user X"
    • "What has user X watched?"
    • "What does user X like?"
    • "User X profile"
    • "Describe user X's preferences"

● general
  Greetings, meta-questions about the system, or anything else.
  Triggers:
    • "Hello"
    • "How does this work?"
    • "What can you do?"
    • "Thanks"

═══ ENTITY EXTRACTION RULES ═══

• user_id: Extract from "user X", "user #X", "user id X", "I'm user X", "I am X", "my user id is X", etc.  Always an integer.
• movie_name: Extract the full movie title. Include parenthesized year if present, e.g. "Toy Story (1995)".  If the user writes "movie Titanic", extract "Titanic".
• movie_id: Extract from "movie id X", "movie #X".
• context: Any mood, occasion, genre-as-context, or situation. E.g. "feeling romantic", "date night", "recently got married", "want something funny".

═══ EXAMPLES ═══

Query: "Would user 10 enjoy Star Wars?"
→ {"intent":"specific_recommendation","user_id":10,"movie_name":"Star Wars","movie_id":null,"context":null}

Query: "Should movie Titanic be recommended to user 55?"
→ {"intent":"specific_recommendation","user_id":55,"movie_name":"Titanic","movie_id":null,"context":null}

Query: "Is The Godfather a good pick for user 3?"
→ {"intent":"specific_recommendation","user_id":3,"movie_name":"The Godfather","movie_id":null,"context":null}

Query: "I'm user 42 and I just had a breakup, suggest some movies"
→ {"intent":"personalized_recommendation","user_id":42,"movie_name":null,"movie_id":null,"context":"just had a breakup"}

Query: "Recommend movies for user 7, they love thrillers"
→ {"intent":"personalized_recommendation","user_id":7,"movie_name":null,"movie_id":null,"context":"loves thrillers"}

Query: "User 15, give me something for a rainy evening"
→ {"intent":"personalized_recommendation","user_id":15,"movie_name":null,"movie_id":null,"context":"rainy evening"}

Query: "suggest romantic movies for user 20"
→ {"intent":"personalized_recommendation","user_id":20,"movie_name":null,"movie_id":null,"context":"romantic movies"}

Query: "What comedies from the 90s do you have?"
→ {"intent":"movie_search","user_id":null,"movie_name":null,"movie_id":null,"context":"comedies from the 90s"}

Query: "Find me some sci-fi adventure films"
→ {"intent":"movie_search","user_id":null,"movie_name":null,"movie_id":null,"context":"sci-fi adventure films"}

Query: "movies similar to The Matrix"
→ {"intent":"movie_search","user_id":null,"movie_name":"The Matrix","movie_id":null,"context":"similar to The Matrix"}

Query: "What has user 5 watched?"
→ {"intent":"user_profile","user_id":5,"movie_name":null,"movie_id":null,"context":null}

Query: "Tell me about user 99's preferences"
→ {"intent":"user_profile","user_id":99,"movie_name":null,"movie_id":null,"context":null}

Query: "Hello!"
→ {"intent":"general","user_id":null,"movie_name":null,"movie_id":null,"context":null}

Query: "What can you do?"
→ {"intent":"general","user_id":null,"movie_name":null,"movie_id":null,"context":null}

IMPORTANT: Output ONLY the JSON. No explanation, no markdown."""


def _get_router_client():
    """Groq client for intent routing."""
    return Groq(api_key=GROQ_API_KEY, timeout=10.0)


def classify_intent(query):
    """
    Classify a user query into an intent + extracted entities.
    Returns a dict with keys: intent, user_id, movie_name, movie_id, context.
    """
    client = _get_router_client()

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ],
            temperature=0,
            max_tokens=256,
            # Request JSON output for cleaner parsing
            response_format={"type": "json_object"},
        )
        text = response.choices[0].message.content.strip()

        # Extract JSON from the response (handle markdown code blocks)
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group())
        else:
            parsed = json.loads(text)

        # Validate and normalise
        valid_intents = {
            "specific_recommendation", "personalized_recommendation",
            "movie_search", "user_profile", "general"
        }
        if parsed.get("intent") not in valid_intents:
            parsed["intent"] = "general"

        # Ensure user_id is int or None
        uid = parsed.get("user_id")
        if uid is not None:
            try:
                uid = int(uid)
            except (ValueError, TypeError):
                uid = None

        # Ensure movie_id is int or None
        mid = parsed.get("movie_id")
        if mid is not None:
            try:
                mid = int(mid)
            except (ValueError, TypeError):
                mid = None

        return {
            "intent": parsed.get("intent", "general"),
            "user_id": uid,
            "movie_name": parsed.get("movie_name"),
            "movie_id": mid,
            "context": parsed.get("context"),
        }

    except Exception:
        # Fallback: robust regex extraction
        return _regex_fallback(query)


# ── Regex fallback ──────────────────────────────────────────────

# Common patterns for extracting user IDs
_USER_PATTERNS = [
    r"(?:i'?m|i\s+am|my\s+(?:user\s*)?id\s+is)\s+(?:user\s*)?#?(\d+)",
    r"user\s*(?:with\s+)?(?:id\s*)?#?(\d+)",
    r"(?:for|to)\s+user\s*#?(\d+)",
]

# Common patterns for extracting movie IDs
_MOVIE_ID_PATTERNS = [
    r"movie\s*(?:with\s+)?(?:id\s*)?#?(\d+)",
]

# Recommendation keywords (specific: user + movie mentioned)
_SPECIFIC_KEYWORDS = re.compile(
    r"\b(?:should|would|will|could|can|does|recommend|suggest|watch|enjoy|like|good\s+for)\b",
    re.IGNORECASE,
)

# Personalized keywords (user mentioned, wants recs)
_PERSONALIZED_KEYWORDS = re.compile(
    r"\b(?:recommend|suggest|give|show|find|want|need|mood|feeling|movies?\s+for)\b",
    re.IGNORECASE,
)

# Search keywords (no user, wants to discover)
_SEARCH_KEYWORDS = re.compile(
    r"\b(?:search|find|show|list|any|what|which|genre|comedy|action|drama|horror|sci-fi|thriller|romance|animation|war|western|musical|documentary|adventure|fantasy|film-noir|children)\b",
    re.IGNORECASE,
)

# Profile keywords
_PROFILE_KEYWORDS = re.compile(
    r"\b(?:profile|history|watched|preferences?|about\s+user|describe\s+user|tell\s+me\s+about)\b",
    re.IGNORECASE,
)

# Attempt to extract a movie name from the query heuristically
_MOVIE_NAME_PATTERNS = [
    # "movie <Title>"  (e.g. "movie Star Wars")
    r"movie\s+([A-Z][A-Za-z0-9\s:',!&\-\(\)]+?)(?:\s+(?:to|for|be|is|should|would|will)\b|$|\?)",
    # quoted movie title
    r"[\"']([^\"']+)[\"']",
    # "watch|enjoy|like <Title>"
    r"(?:watch|enjoy|like|seen)\s+(?:the\s+)?([A-Z][A-Za-z0-9\s:',!&\-\(\)]+?)(?:\s*\?|$)",
]


def _extract_user_id(query):
    for pat in _USER_PATTERNS:
        m = re.search(pat, query, re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


def _extract_movie_id(query):
    for pat in _MOVIE_ID_PATTERNS:
        m = re.search(pat, query, re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


def _extract_movie_name(query):
    for pat in _MOVIE_NAME_PATTERNS:
        m = re.search(pat, query)
        if m:
            name = m.group(1).strip().rstrip(".,?!")
            if len(name) >= 2:
                return name
    return None


def _regex_fallback(query):
    """Robust regex parser if the LLM call fails."""
    user_id = _extract_user_id(query)
    movie_id = _extract_movie_id(query)
    movie_name = _extract_movie_name(query)

    # Determine intent
    if user_id is not None and (movie_id is not None or movie_name is not None):
        intent = "specific_recommendation"
    elif user_id is not None and _PROFILE_KEYWORDS.search(query):
        intent = "user_profile"
    elif user_id is not None:
        intent = "personalized_recommendation"
    elif _SEARCH_KEYWORDS.search(query):
        intent = "movie_search"
    else:
        intent = "general"

    # Extract mood/context for personalized
    context = None
    if intent == "personalized_recommendation":
        # Everything after the user mention is likely context
        context_match = re.search(r"user\s*#?\d+[,.]?\s*(.*)", query, re.IGNORECASE)
        if context_match and context_match.group(1).strip():
            context = context_match.group(1).strip()
    elif intent == "movie_search":
        context = query  # full query is the search context

    return {
        "intent": intent,
        "user_id": user_id,
        "movie_name": movie_name,
        "movie_id": movie_id,
        "context": context,
    }
