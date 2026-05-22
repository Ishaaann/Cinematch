"""
Chatbot -- Conversational movie recommender using raw Groq SDK.

Features:
- LLM-based intent routing (silent)
- CF model context (calibrated MSE ratings)
- TF-IDF movie search
- Sliding-window conversation memory
- Rich, interpretive responses
"""

from collections import deque
from groq import Groq

from config import GROQ_API_KEY, GROQ_MODEL, RATING_THRESHOLD
from intent_router import classify_intent
from rag_pipeline import search_movies
from utils import (
    get_movie_info, find_movie_by_name, get_user_profile,
    get_top_recommendations,
)


# -- System prompt -------------------------------------------------------
SYSTEM_PROMPT = """You are a warm, insightful movie recommendation assistant backed by a collaborative filtering model trained on MovieLens 100K.

CRITICAL — CONCLUSION FIRST (for specific recommendation queries):
When a user asks whether a specific movie should be recommended to a specific user:
- Your VERY FIRST LINE must be a clear, bold verdict: **Yes, absolutely!** or **No, not a great fit.**
- Only AFTER the verdict, provide the detailed reasoning and explanation.
- Example structure:
  **Yes, absolutely!**
  [Then explain why — user's taste, genre match, predicted rating, etc.]
  OR
  **No, not a great fit.**
  [Then explain the mismatch, and suggest alternatives.]

YOUR RESPONSE STYLE:
- Write like a passionate movie-loving friend, not a database lookup tool.
- Give RICH, MEANINGFUL explanations — connect the recommendation to the user's taste profile, genre history, and personal context.
- When recommending YES: explain WHY the movie fits — reference the user's favourite genres, similar movies they loved, and what makes this film special.
- When recommending NO: explain WHY it's a mismatch — reference genre gaps or taste patterns, then pivot to enthusiastic alternatives with reasons they'd love each one.
- For personalized picks: weave a narrative — "Since you're a huge fan of [genre] and loved [movie], you'd probably enjoy [rec] because..."
- For mood/occasion queries: paint a picture — "For a cozy rainy evening, [movie] is perfect because..."
- Use bullet points or numbered lists for multiple recommendations, with a brief "why" for each.
- Mention predicted ratings naturally (e.g. "our model predicts you'd rate it 4.5/5") but don't make it the whole answer.

STRICT RULES:
1. ONLY use the data provided in the [DATA] block. Never invent movie titles, ratings, or user info.
2. When predicted rating >= 4.0 -> recommend enthusiastically with rich reasoning. When < 4.0 -> politely explain the mismatch and pivot to better-fitting alternatives.
3. Keep answers focused but insightful — 3-6 sentences for single-movie queries, bullet lists for multi-movie responses.
4. For context-aware requests (mood, occasion), select the MOST FITTING movies and explain WHY they match the vibe.
5. If no data is available, say so honestly. Do not guess.
6. Never output raw data dumps — present information as a knowledgeable friend would.
7. For specific recommendation queries, ALWAYS start with the YES/NO conclusion on the very first line. This is non-negotiable."""


class MovieChatbot:
    """Interactive chatbot with conversation memory and intent routing."""

    def __init__(self, model, train_df, movies_df, users_df, search_index):
        self.cf_model = model
        self.train_df = train_df
        self.movies_df = movies_df
        self.users_df = users_df
        self.search_index = search_index

        self.client = Groq(api_key=GROQ_API_KEY, timeout=15.0)

        # Sliding window memory: keep last 10 exchanges (20 messages)
        self._history = deque(maxlen=20)

    # -- Context builders -------------------------------------------------

    def _ctx_specific(self, user_id, movie_id=None, movie_name=None):
        """Build context for 'should user X watch movie Y?' queries."""
        # Resolve movie
        if movie_id:
            info = get_movie_info(movie_id, self.movies_df)
        elif movie_name:
            matches = find_movie_by_name(movie_name, self.movies_df)
            if not matches:
                # Try search index
                rag_results = search_movies(self.search_index, movie_name, k=3)
                if rag_results:
                    movie_id = rag_results[0]["movie_id"]
                    info = get_movie_info(movie_id, self.movies_df)
                else:
                    return f"Could not find a movie matching '{movie_name}' in the dataset.", None
            else:
                info = matches[0]
                movie_id = info["movie_id"]
        else:
            return "No movie specified.", None

        if info is None:
            return f"Movie ID {movie_id} not found.", None

        profile = get_user_profile(user_id, self.users_df, self.train_df, self.movies_df)
        pred = self.cf_model.predict(user_id, movie_id)
        decision = "YES -- RECOMMEND" if pred >= RATING_THRESHOLD else "NO -- DO NOT RECOMMEND"

        ctx = (
            f"[DATA]\n"
            f"Movie: {info['title']} (ID {info['movie_id']})\n"
            f"Genres: {', '.join(info['genres'])}\n"
            f"Predicted rating: {pred:.2f}/5.0\n"
            f"Threshold: {RATING_THRESHOLD}\n"
            f"Decision: {decision}\n"
        )

        if profile:
            ctx += f"\n{profile}\n"

        if pred < RATING_THRESHOLD:
            alts = get_top_recommendations(user_id, self.cf_model, self.train_df, self.movies_df, n=5)
            if alts:
                ctx += "\nAlternatives the user WOULD like:\n"
                for a in alts:
                    ctx += f"  - {a['title']} ({', '.join(a['genres'])}) -- predicted {a['predicted_rating']}\n"

        ctx += "[/DATA]"
        return ctx, pred

    def _ctx_personalized(self, user_id, context=None):
        """Build context for personalised / mood-based recommendations."""
        profile = get_user_profile(user_id, self.users_df, self.train_df, self.movies_df)
        if profile is None:
            return f"[DATA]\nUser {user_id} not found in dataset.\n[/DATA]"

        recs = get_top_recommendations(user_id, self.cf_model, self.train_df, self.movies_df, n=20)

        ctx = f"[DATA]\n{profile}\n"
        if context:
            ctx += f"User's context/mood: {context}\n"
        ctx += "\nTop recommendations from CF model:\n"
        for i, r in enumerate(recs, 1):
            ctx += f"  {i:2d}. {r['title']} | {', '.join(r['genres'])} | pred {r['predicted_rating']}\n"
        ctx += f"\nInstruction: pick the movies that best fit the user's context and explain why.\n[/DATA]"
        return ctx

    def _ctx_movie_search(self, query, movie_name=None):
        """Build context for movie discovery via search index."""
        search_q = movie_name if movie_name else query
        results = search_movies(self.search_index, search_q, k=10)

        if not results:
            return "[DATA]\nNo movies matched your search.\n[/DATA]"

        ctx = "[DATA]\nSearch results:\n"
        for i, m in enumerate(results, 1):
            ctx += f"  {i}. {m['title']} | Genres: {m['genres']} | Released: {m['release_date']}\n"
        ctx += "[/DATA]"
        return ctx

    def _ctx_user_profile(self, user_id):
        """Build context for user profile queries."""
        profile = get_user_profile(user_id, self.users_df, self.train_df, self.movies_df)
        if profile is None:
            return f"[DATA]\nUser {user_id} not found.\n[/DATA]"
        return f"[DATA]\n{profile}\n[/DATA]"

    # -- Main response loop -----------------------------------------------

    def respond(self, user_input):
        """Process a user message and return the assistant's reply."""
        # Step 1: Classify intent (silently)
        parsed = classify_intent(user_input)

        intent = parsed["intent"]
        uid = parsed["user_id"]
        mid = parsed["movie_id"]
        mname = parsed["movie_name"]
        context = parsed["context"]

        # Step 2: Build context based on intent
        if intent == "specific_recommendation":
            if uid is None:
                data_ctx = "No user ID provided. Ask the user for their user ID."
            else:
                result = self._ctx_specific(uid, movie_id=mid, movie_name=mname)
                if isinstance(result, tuple):
                    data_ctx, _ = result
                else:
                    data_ctx = result

        elif intent == "personalized_recommendation":
            if uid is None:
                data_ctx = "No user ID provided. Ask the user for their user ID."
            else:
                data_ctx = self._ctx_personalized(uid, context=context)

        elif intent == "movie_search":
            data_ctx = self._ctx_movie_search(user_input, movie_name=mname)

        elif intent == "user_profile":
            if uid is None:
                data_ctx = "No user ID provided."
            else:
                data_ctx = self._ctx_user_profile(uid)

        else:  # general
            data_ctx = ""

        # Step 3: Build the augmented input
        if data_ctx:
            augmented = f"{user_input}\n\n{data_ctx}"
        else:
            augmented = user_input

        # Step 4: Build messages with memory
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(list(self._history))
        messages.append({"role": "user", "content": augmented})

        try:
            response = self.client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                temperature=0.7,
                max_tokens=1024,
            )
            reply = response.choices[0].message.content
        except Exception as e:
            reply = f"Sorry, I encountered an error: {e}"

        # Step 5: Save to memory (store original query, not augmented)
        self._history.append({"role": "user", "content": user_input})
        self._history.append({"role": "assistant", "content": reply})

        return reply

    # -- Interactive loop -------------------------------------------------

    def run(self):
        """Start the interactive chatbot."""
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "q"):
                print("\nGoodbye!")
                break

            reply = self.respond(user_input)
            print(f"\n{reply}\n")
