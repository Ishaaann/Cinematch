"""
Utility functions — movie info, user profiles, recommendations.
"""

import numpy as np
import pandas as pd
from config import RATING_THRESHOLD, GENRE_NAMES_NO_UNKNOWN


def get_movie_info(movie_id, movies_df):
    """Return a dict with movie title, genres, and release date, or None."""
    row = movies_df[movies_df["movie_id"] == movie_id]
    if row.empty:
        return None
    row = row.iloc[0]
    genres = [g for g in GENRE_NAMES_NO_UNKNOWN if row.get(g, 0) == 1]
    return {
        "movie_id": int(row["movie_id"]),
        "title": row["title"],
        "release_date": row.get("release_date", "Unknown"),
        "genres": genres,
    }


def find_movie_by_name(name, movies_df):
    """Fuzzy-ish search: find movies whose title contains the query string."""
    name_lower = name.lower()
    matches = movies_df[movies_df["title"].str.lower().str.contains(name_lower, na=False)]
    results = []
    for _, row in matches.iterrows():
        genres = [g for g in GENRE_NAMES_NO_UNKNOWN if row.get(g, 0) == 1]
        results.append({
            "movie_id": int(row["movie_id"]),
            "title": row["title"],
            "release_date": row.get("release_date", "Unknown"),
            "genres": genres,
        })
    return results


def get_user_profile(user_id, users_df, ratings_df, movies_df):
    """Build a rich profile string describing a user's demographics and tastes."""
    user_row = users_df[users_df["user_id"] == user_id]
    if user_row.empty:
        return None
    user_row = user_row.iloc[0]

    gender_str = "Male" if user_row["gender"] == "M" else "Female"
    profile = f"User {user_id}: Age {user_row['age']}, {gender_str}, {user_row['occupation']}"

    # Top liked movies
    liked = ratings_df[
        (ratings_df["user_id"] == user_id) & (ratings_df["rating"] >= RATING_THRESHOLD)
    ].sort_values("rating", ascending=False)
    if not liked.empty:
        top = liked.head(10).merge(movies_df[["movie_id", "title"]], on="movie_id")
        titles = ", ".join(f"{r['title']} ({r['rating']}★)" for _, r in top.iterrows())
        profile += f"\nLoved: {titles}"

    # Genre preferences (weighted)
    merged = ratings_df[ratings_df["user_id"] == user_id].merge(movies_df, on="movie_id")
    if not merged.empty:
        scores = {}
        for g in GENRE_NAMES_NO_UNKNOWN:
            if g in merged.columns:
                scores[g] = (merged[g] * merged["rating"]).sum()
        top_g = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:5]
        profile += f"\nTop genres: {', '.join(f'{g}({s:.0f})' for g, s in top_g)}"

    return profile


def get_top_recommendations(user_id, model, train_df, movies_df, n=20):
    """Top-N recommended movies the user hasn't seen, with predicted ratings."""
    rated = set(train_df[train_df["user_id"] == user_id]["movie_id"].values)
    all_items = movies_df["movie_id"].values
    unrated = np.array([i for i in all_items if i not in rated])

    if len(unrated) == 0:
        return []

    scores = model.predict_batch(user_id, unrated)

    # Sort descending
    top_idx = np.argsort(-scores)[:n]
    recs = []
    for idx in top_idx:
        info = get_movie_info(unrated[idx], movies_df)
        if info:
            info["predicted_rating"] = round(float(scores[idx]), 2)
            recs.append(info)
    return recs
