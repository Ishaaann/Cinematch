"""
Personalized Movie Recommendation System
=========================================
- Dataset: MovieLens 100K (auto-downloaded)
- Model: SGD Matrix Factorization
- Evaluation: NDCG@10 & Hit Rate@10 (99 negatives per user)
- Chatbot: Groq API (llama-3.3-70b-versatile) for interactive queries
"""

import os
import io
import zipfile
import urllib.request
import numpy as np
import pandas as pd
from groq import Groq

from config import GROQ_API_KEY

# ──────────────────────────────────────────────────────────────
# 1. DATA LOADING & PREPROCESSING
# ──────────────────────────────────────────────────────────────

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml-100k")
DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
RATING_THRESHOLD = 4.0


def download_dataset():
    """Download and extract MovieLens 100K if not already present."""
    if os.path.exists(DATA_DIR):
        print("[OK] MovieLens 100K dataset found.")
        return

    print("[>>] Downloading MovieLens 100K dataset...")
    response = urllib.request.urlopen(DATASET_URL)
    zip_data = response.read()

    extract_dir = os.path.dirname(DATA_DIR)
    with zipfile.ZipFile(io.BytesIO(zip_data)) as zf:
        zf.extractall(extract_dir)

    print("[OK] Dataset downloaded and extracted.")


def load_data():
    """Load ratings, movies, and users from ML-100K."""
    download_dataset()

    # Ratings
    ratings = pd.read_csv(
        os.path.join(DATA_DIR, "u.data"),
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
    )

    # Movies (with genre columns)
    genre_names = [
        "unknown", "Action", "Adventure", "Animation", "Children's",
        "Comedy", "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
        "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller",
        "War", "Western",
    ]
    movie_cols = ["movie_id", "title", "release_date", "video_release_date", "imdb_url"] + genre_names
    movies = pd.read_csv(
        os.path.join(DATA_DIR, "u.item"),
        sep="|",
        names=movie_cols,
        encoding="latin-1",
    )

    # Users
    users = pd.read_csv(
        os.path.join(DATA_DIR, "u.user"),
        sep="|",
        names=["user_id", "age", "gender", "occupation", "zip_code"],
    )

    print(f"[OK] Loaded {len(ratings)} ratings, {len(movies)} movies, {len(users)} users.")
    return ratings, movies, users


def train_test_split_leave_one_out(ratings):
    """
    Leave-one-out split: for each user, the last interaction (by timestamp)
    goes to test set; the rest go to training.
    """
    ratings = ratings.sort_values(["user_id", "timestamp"])

    # Last interaction per user → test
    test = ratings.groupby("user_id").tail(1).copy()
    test_set = set(test.index)
    train = ratings[~ratings.index.isin(test_set)].copy()

    print(f"[OK] Train: {len(train)} | Test: {len(test)} (leave-one-out)")
    return train, test


# ──────────────────────────────────────────────────────────────
# 2. SGD MATRIX FACTORIZATION MODEL
# ──────────────────────────────────────────────────────────────

class MatrixFactorization:
    """SGD-based Matrix Factorization with biases."""

    def __init__(self, n_users, n_items, n_factors=50, lr=0.005, reg=0.02):
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_users = n_users
        self.n_items = n_items

        # Initialize latent factors & biases
        scale = 0.1
        self.user_factors = np.random.normal(0, scale, (n_users + 1, n_factors))
        self.item_factors = np.random.normal(0, scale, (n_items + 1, n_factors))
        self.user_bias = np.zeros(n_users + 1)
        self.item_bias = np.zeros(n_items + 1)
        self.global_mean = 0.0

    def fit(self, train_df, n_epochs=20):
        """Train the model using SGD."""
        self.global_mean = train_df["rating"].mean()
        users = train_df["user_id"].values
        items = train_df["movie_id"].values
        ratings = train_df["rating"].values.astype(np.float64)

        print(f"\n{'='*55}")
        print(f"  Training Matrix Factorization (SGD)")
        print(f"  Factors={self.n_factors} | LR={self.lr} | Reg={self.reg}")
        print(f"{'='*55}")

        for epoch in range(n_epochs):
            # Shuffle training data
            indices = np.random.permutation(len(ratings))
            total_loss = 0.0

            for idx in indices:
                u, i, r = users[idx], items[idx], ratings[idx]

                # Predict
                pred = (
                    self.global_mean
                    + self.user_bias[u]
                    + self.item_bias[i]
                    + np.dot(self.user_factors[u], self.item_factors[i])
                )

                error = r - pred
                total_loss += error ** 2

                # Update biases
                self.user_bias[u] += self.lr * (error - self.reg * self.user_bias[u])
                self.item_bias[i] += self.lr * (error - self.reg * self.item_bias[i])

                # Update factors
                uf = self.user_factors[u].copy()
                self.user_factors[u] += self.lr * (error * self.item_factors[i] - self.reg * uf)
                self.item_factors[i] += self.lr * (error * uf - self.reg * self.item_factors[i])

            rmse = np.sqrt(total_loss / len(ratings))
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  Epoch {epoch+1:3d}/{n_epochs} | RMSE: {rmse:.4f}")

        print(f"{'='*55}\n")

    def predict(self, user_id, item_id):
        """Predict rating for a single (user, item) pair."""
        if user_id >= len(self.user_bias) or item_id >= len(self.item_bias):
            return self.global_mean

        pred = (
            self.global_mean
            + self.user_bias[user_id]
            + self.item_bias[item_id]
            + np.dot(self.user_factors[user_id], self.item_factors[item_id])
        )
        return float(np.clip(pred, 1.0, 5.0))

    def predict_batch(self, user_id, item_ids):
        """Predict ratings for a user against multiple items (vectorized)."""
        if user_id >= len(self.user_bias):
            return np.full(len(item_ids), self.global_mean)

        valid_mask = item_ids < len(self.item_bias)
        preds = np.full(len(item_ids), self.global_mean)

        valid_items = item_ids[valid_mask]
        preds[valid_mask] = (
            self.global_mean
            + self.user_bias[user_id]
            + self.item_bias[valid_items]
            + np.dot(self.item_factors[valid_items], self.user_factors[user_id])
        )
        return np.clip(preds, 1.0, 5.0)


# ──────────────────────────────────────────────────────────────
# 3. EVALUATION: NDCG@10 & HIT RATE@10
# ──────────────────────────────────────────────────────────────

def evaluate_model(model, train_df, test_df, n_items, k=10, n_negatives=99):
    """
    Evaluate the model using NDCG@10 and Hit Rate@10.
    For each test user: 1 positive item + 99 random negative items.
    """
    print(f"{'='*55}")
    print(f"  Evaluating: NDCG@{k} & Hit Rate@{k}")
    print(f"  Negatives per user: {n_negatives}")
    print(f"{'='*55}")

    # Build set of items each user has interacted with (train + test)
    all_ratings = pd.concat([train_df, test_df])
    user_items = all_ratings.groupby("user_id")["movie_id"].apply(set).to_dict()

    all_item_ids = set(range(1, n_items + 1))

    ndcg_scores = []
    hit_scores = []

    test_users = test_df["user_id"].unique()
    np.random.seed(42)

    for user_id in test_users:
        # The one positive test item
        test_row = test_df[test_df["user_id"] == user_id].iloc[0]
        pos_item = test_row["movie_id"]
        pos_rating = test_row["rating"]

        # Only evaluate users with positive test interactions (rating >= 4)
        if pos_rating < RATING_THRESHOLD:
            continue

        # Sample 99 negative items (items user hasn't interacted with)
        interacted = user_items.get(user_id, set())
        candidates = list(all_item_ids - interacted)

        if len(candidates) < n_negatives:
            neg_items = candidates
        else:
            neg_items = list(np.random.choice(candidates, size=n_negatives, replace=False))

        # Combine: 1 positive + 99 negatives
        eval_items = np.array([pos_item] + neg_items)

        # Score all candidates
        scores = model.predict_batch(user_id, eval_items)

        # Rank by score (descending)
        ranked_indices = np.argsort(-scores)
        ranked_items = eval_items[ranked_indices]

        # Top-K
        top_k_items = ranked_items[:k]

        # Hit Rate@K: is the positive item in the top K?
        hit = 1.0 if pos_item in top_k_items else 0.0
        hit_scores.append(hit)

        # NDCG@K
        if pos_item in top_k_items:
            rank_pos = np.where(top_k_items == pos_item)[0][0]  # 0-indexed
            dcg = 1.0 / np.log2(rank_pos + 2)  # +2 because rank is 0-indexed
        else:
            dcg = 0.0
        idcg = 1.0  # Only 1 relevant item, ideal DCG = 1/log2(2) = 1.0
        ndcg = dcg / idcg
        ndcg_scores.append(ndcg)

    avg_ndcg = np.mean(ndcg_scores) if ndcg_scores else 0.0
    avg_hit_rate = np.mean(hit_scores) if hit_scores else 0.0

    print(f"\n  +-------------------------------------+")
    print(f"  |  NDCG@{k}:      {avg_ndcg:.4f}              |")
    print(f"  |  Hit Rate@{k}:  {avg_hit_rate:.4f}              |")
    print(f"  |  Users evaluated: {len(ndcg_scores):>4d}              |")
    print(f"  +-------------------------------------+\n")

    return avg_ndcg, avg_hit_rate


# ──────────────────────────────────────────────────────────────
# 4. GROQ-POWERED INTERACTIVE CHATBOT
# ──────────────────────────────────────────────────────────────

def get_movie_info(movie_id, movies_df):
    """Get movie title, genres, and release year."""
    row = movies_df[movies_df["movie_id"] == movie_id]
    if row.empty:
        return None

    row = row.iloc[0]
    genre_cols = [
        "unknown", "Action", "Adventure", "Animation", "Children's",
        "Comedy", "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
        "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller",
        "War", "Western",
    ]
    genres = [g for g in genre_cols if row.get(g, 0) == 1]
    return {
        "movie_id": int(row["movie_id"]),
        "title": row["title"],
        "release_date": row.get("release_date", "Unknown"),
        "genres": genres,
    }


def get_user_profile(user_id, users_df, ratings_df, movies_df):
    """Build a rich user profile string for the LLM."""
    user_row = users_df[users_df["user_id"] == user_id]
    if user_row.empty:
        return None

    user_row = user_row.iloc[0]
    profile = f"User {user_id}: Age {user_row['age']}, Gender {'Male' if user_row['gender'] == 'M' else 'Female'}, Occupation: {user_row['occupation']}"

    # Get user's highly rated movies (rating >= 4)
    user_ratings = ratings_df[
        (ratings_df["user_id"] == user_id) & (ratings_df["rating"] >= RATING_THRESHOLD)
    ].sort_values("rating", ascending=False)

    if not user_ratings.empty:
        top_movies = user_ratings.head(10).merge(movies_df[["movie_id", "title"]], on="movie_id")
        liked = ", ".join([f"{r['title']} (rated {r['rating']})" for _, r in top_movies.iterrows()])
        profile += f"\nMovies they loved: {liked}"

    # Genre preferences
    user_all = ratings_df[ratings_df["user_id"] == user_id].merge(movies_df, on="movie_id")
    genre_cols = [
        "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
        "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
        "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
    ]
    if not user_all.empty:
        # Weighted genre preferences
        genre_scores = {}
        for g in genre_cols:
            if g in user_all.columns:
                genre_scores[g] = (user_all[g] * user_all["rating"]).sum()
        top_genres = sorted(genre_scores.items(), key=lambda x: x[1], reverse=True)[:5]
        profile += f"\nTop genre preferences: {', '.join([f'{g}({s:.0f})' for g, s in top_genres])}"

    return profile


def get_top_recommendations(user_id, model, train_df, movies_df, n=20):
    """Get top N recommended movies for a user (predicted rating >= 4)."""
    # Get items user hasn't rated in training
    rated_items = set(train_df[train_df["user_id"] == user_id]["movie_id"].values)
    all_items = movies_df["movie_id"].values

    unrated = np.array([i for i in all_items if i not in rated_items])

    if len(unrated) == 0:
        return []

    # Predict scores
    scores = model.predict_batch(user_id, unrated)

    # Filter: only recommend if predicted rating >= threshold
    mask = scores >= RATING_THRESHOLD
    rec_items = unrated[mask]
    rec_scores = scores[mask]

    if len(rec_items) == 0:
        # Fallback: return top items even below threshold
        top_idx = np.argsort(-scores)[:n]
        rec_items = unrated[top_idx]
        rec_scores = scores[top_idx]
    else:
        # Sort by score
        top_idx = np.argsort(-rec_scores)[:n]
        rec_items = rec_items[top_idx]
        rec_scores = rec_scores[top_idx]

    recommendations = []
    for item, score in zip(rec_items, rec_scores):
        info = get_movie_info(item, movies_df)
        if info:
            info["predicted_rating"] = round(float(score), 2)
            recommendations.append(info)

    return recommendations


def create_chatbot(model, train_df, movies_df, users_df):
    """Create and run the interactive chatbot using Groq API."""
    client = Groq(api_key=GROQ_API_KEY, timeout=15.0)

    SYSTEM_PROMPT = """You are an intelligent movie recommendation assistant. You have access to a collaborative filtering model trained on MovieLens 100K.

Your capabilities:
1. **Specific recommendation queries**: When asked "Should movie X be recommended to user Y?", you receive the predicted rating from the CF model. If the predicted rating >= 4.0, enthusiastically recommend the movie. If < 4.0, politely decline and suggest alternatives.

2. **Context-aware recommendations**: When a user says "I am user X and [context]", you receive their profile, preferences, and top recommendations from the CF model. Use the context (e.g., "recently got married", "feeling sad", "want something funny") to curate and prioritize the recommendations. Explain WHY each movie fits.

RULES:
- Always use the prediction data provided — never make up ratings or movie titles
- Be warm, conversational, and enthusiastic about movies
- When recommending, mention the movie title, genres, and predicted rating
- When declining, explain why and suggest what the user might like instead
- For context-aware queries, carefully filter recommendations to match the context
"""

    conversation_history = [{"role": "system", "content": SYSTEM_PROMPT}]

    print(f"\n{'='*55}")
    print(f"  [MOVIE RECOMMENDATION CHATBOT]")
    print(f"  Powered by Groq (llama-3.3-70b-versatile)")
    print(f"{'='*55}")

    test_queries = [
        "Should movie with id 554 be recommended to user with id 492?",
        "I am user 442 and recently got married - recommend few movies"
    ]

    for q in test_queries:
        print(f"\nYou: {q}")
        context_data = process_query(q, model, train_df, movies_df, users_df)
        augmented_message = f"USER QUERY: {q}\n\n--- DATA ---\n{context_data}\n--- END DATA ---\nRespond naturally."
        conversation_history.append({"role": "user", "content": augmented_message})
        try:
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=conversation_history,
                temperature=0.7,
                max_tokens=1024,
            )
            assistant_msg = response.choices[0].message.content
            conversation_history.append({"role": "assistant", "content": assistant_msg})
            print(f"\nAssistant: {assistant_msg}\n")
        except Exception as e:
            print(f"\n[Error] Groq API call failed: {e}\n")
            conversation_history.pop()

    print(f"\n{'='*55}")
    print(f"  Interactive Mode")
    print(f"  Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("\nGoodbye!")
            break

        # ── Build context for the LLM ──
        context_data = process_query(user_input, model, train_df, movies_df, users_df)

        # Augmented user message with CF model data
        augmented_message = f"""USER QUERY: {user_input}

--- DATA FROM RECOMMENDATION MODEL ---
{context_data}
--- END DATA ---

Based on the above data, respond to the user's query in a helpful, conversational way. Remember: recommend only if predicted rating >= 4.0."""

        conversation_history.append({"role": "user", "content": augmented_message})

        try:
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=conversation_history,
                temperature=0.7,
                max_tokens=1024,
            )
            assistant_msg = response.choices[0].message.content
            conversation_history.append({"role": "assistant", "content": assistant_msg})

            print(f"\nAssistant: {assistant_msg}\n")

        except Exception as e:
            print(f"\n[Error] Groq API call failed: {e}\n")
            # Remove the failed message from history
            conversation_history.pop()


def process_query(query, model, train_df, movies_df, users_df):
    """
    Parse the user query and generate context data from the CF model.
    Uses simple heuristics plus a Groq call for intent classification.
    """
    query_lower = query.lower()

    # ── Pattern 1: Specific recommendation (movie + user IDs) ──
    import re

    # Match patterns like "movie id 554", "movie 554", "movie_id 554"
    movie_match = re.search(r'movie\s*(?:with\s+)?(?:id\s*)?(\d+)', query_lower)
    user_match = re.search(r'user\s*(?:with\s+)?(?:id\s*)?(\d+)', query_lower)

    # Check if it's a "should recommend" type query
    is_specific_query = (
        movie_match and user_match
        and any(w in query_lower for w in ["should", "recommend", "would", "will", "can", "does", "do"])
    )

    if is_specific_query:
        movie_id = int(movie_match.group(1))
        user_id = int(user_match.group(1))
        return build_specific_context(user_id, movie_id, model, train_df, movies_df, users_df)

    # ── Pattern 2: "I am user X" → Context-aware recommendation ──
    iam_match = re.search(r'(?:i\s+am|i\'m)\s+user\s*(\d+)', query_lower)
    if iam_match:
        user_id = int(iam_match.group(1))
        # Extract context (everything after the user ID mention)
        context = query  # Pass full query as context
        return build_contextual_context(user_id, context, model, train_df, movies_df, users_df)

    # ── Pattern 3: "top movies for user X", "recommend for user X" ──
    if user_match and any(w in query_lower for w in ["recommend", "top", "suggest", "best", "movies for"]):
        user_id = int(user_match.group(1))
        return build_contextual_context(user_id, query, model, train_df, movies_df, users_df)

    # ── Fallback: General query ──
    if user_match:
        user_id = int(user_match.group(1))
        return build_contextual_context(user_id, query, model, train_df, movies_df, users_df)

    return "No specific user or movie ID detected in the query. Please mention a user ID so I can provide personalized recommendations."


def build_specific_context(user_id, movie_id, model, train_df, movies_df, users_df):
    """Build context for a specific 'should we recommend movie X to user Y?' query."""
    movie_info = get_movie_info(movie_id, movies_df)
    user_profile = get_user_profile(user_id, users_df, train_df, movies_df)
    predicted_rating = model.predict(user_id, movie_id)

    # Check if user has already rated this movie
    already_rated = train_df[
        (train_df["user_id"] == user_id) & (train_df["movie_id"] == movie_id)
    ]

    context = f"QUERY TYPE: Specific Recommendation\n\n"

    if movie_info is None:
        context += f"Movie ID {movie_id}: NOT FOUND in dataset.\n"
    else:
        context += f"Movie: {movie_info['title']} (ID: {movie_id})\n"
        context += f"Genres: {', '.join(movie_info['genres'])}\n"
        context += f"Release: {movie_info['release_date']}\n\n"

    if user_profile is None:
        context += f"User ID {user_id}: NOT FOUND in dataset.\n"
    else:
        context += f"{user_profile}\n\n"

    context += f"PREDICTED RATING: {predicted_rating:.2f} / 5.0\n"
    context += f"RECOMMENDATION THRESHOLD: {RATING_THRESHOLD}\n"
    context += f"DECISION: {'YES - RECOMMEND' if predicted_rating >= RATING_THRESHOLD else 'NO - DO NOT RECOMMEND'}\n"

    if not already_rated.empty:
        actual = already_rated.iloc[0]["rating"]
        context += f"NOTE: User has already rated this movie: {actual}/5\n"

    # Also provide a few alternatives
    if predicted_rating < RATING_THRESHOLD:
        top_recs = get_top_recommendations(user_id, model, train_df, movies_df, n=5)
        if top_recs:
            context += f"\nALTERNATIVE RECOMMENDATIONS (predicted rating >= {RATING_THRESHOLD}):\n"
            for r in top_recs:
                context += f"  • {r['title']} | Genres: {', '.join(r['genres'])} | Predicted: {r['predicted_rating']}\n"

    return context


def build_contextual_context(user_id, context_text, model, train_df, movies_df, users_df):
    """Build context for a context-aware recommendation query."""
    user_profile = get_user_profile(user_id, users_df, train_df, movies_df)
    top_recs = get_top_recommendations(user_id, model, train_df, movies_df, n=20)

    context = f"QUERY TYPE: Context-Aware Recommendation\n"
    context += f"USER CONTEXT: {context_text}\n\n"

    if user_profile is None:
        context += f"User ID {user_id}: NOT FOUND in dataset.\n"
        return context

    context += f"{user_profile}\n\n"

    if top_recs:
        context += f"TOP RECOMMENDATIONS FROM CF MODEL (all with predicted rating >= {RATING_THRESHOLD} unless noted):\n"
        for i, r in enumerate(top_recs, 1):
            context += f"  {i:2d}. {r['title']} | Genres: {', '.join(r['genres'])} | Predicted: {r['predicted_rating']}\n"
    else:
        context += "No strong recommendations found for this user.\n"

    context += f"\nINSTRUCTION: Use the user's context ('{context_text}') to select and prioritize the most relevant movies from the list above. Explain why each pick suits their situation."

    return context


# ──────────────────────────────────────────────────────────────
# 5. MAIN
# ──────────────────────────────────────────────────────────────

def main():
    # ── Load Data ──
    ratings, movies, users = load_data()

    # ── Train/Test Split ──
    train_df, test_df = train_test_split_leave_one_out(ratings)

    # ── Train Model ──
    n_users = ratings["user_id"].max()
    n_items = ratings["movie_id"].max()
    model = MatrixFactorization(n_users, n_items, n_factors=50, lr=0.005, reg=0.02)
    model.fit(train_df, n_epochs=20)

    # ── Evaluate ──
    ndcg, hit_rate = evaluate_model(model, train_df, test_df, n_items, k=10, n_negatives=99)

    # ── Launch Chatbot ──
    create_chatbot(model, train_df, movies, users)


if __name__ == "__main__":
    main()
