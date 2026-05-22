"""
Data Loading & Preprocessing — MovieLens 100K.
"""

import os
import io
import zipfile
import urllib.request
import pandas as pd
from config import DATA_DIR, DATASET_URL, GENRE_NAMES


def download_dataset():
    """Download and extract MovieLens 100K if not already present."""
    if os.path.exists(DATA_DIR):
        return
    print("[>>] Downloading MovieLens 100K dataset...")
    response = urllib.request.urlopen(DATASET_URL)
    zip_data = response.read()
    with zipfile.ZipFile(io.BytesIO(zip_data)) as zf:
        zf.extractall(os.path.dirname(DATA_DIR))
    print("[OK] Dataset ready.")


def load_data():
    """Load ratings, movies, and users DataFrames."""
    download_dataset()

    ratings = pd.read_csv(
        os.path.join(DATA_DIR, "u.data"),
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
    )

    movie_cols = ["movie_id", "title", "release_date", "video_release_date", "imdb_url"] + GENRE_NAMES
    movies = pd.read_csv(
        os.path.join(DATA_DIR, "u.item"),
        sep="|",
        names=movie_cols,
        encoding="latin-1",
    )

    users = pd.read_csv(
        os.path.join(DATA_DIR, "u.user"),
        sep="|",
        names=["user_id", "age", "gender", "occupation", "zip_code"],
    )

    print(f"[OK] {len(ratings):,} ratings | {len(movies):,} movies | {len(users):,} users")
    return ratings, movies, users


def train_test_split(ratings):
    """
    Leave-one-out split: last interaction per user → test, rest → train.
    """
    ratings = ratings.sort_values(["user_id", "timestamp"])
    test = ratings.groupby("user_id").tail(1).copy()
    train = ratings[~ratings.index.isin(set(test.index))].copy()
    print(f"[OK] Train: {len(train):,} | Test: {len(test):,}")
    return train, test
