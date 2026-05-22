"""
Main entry point — train, evaluate, launch chatbot.

Dependencies: numpy, pandas, groq (all Python 3.14 compatible).
No LangChain, FAISS, or scikit-learn required.
"""

import sys
import os
import io

from data_loader import load_data, train_test_split
from model import MatrixFactorization
from evaluation import evaluate_model
from rag_pipeline import build_search_index
from chatbot import MovieChatbot


class _SuppressOutput:
    """Context manager to suppress stdout/stderr during noisy operations."""
    def __enter__(self):
        self._stdout = sys.stdout
        self._stderr = sys.stderr
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()
        return self

    def __exit__(self, *args):
        sys.stdout = self._stdout
        sys.stderr = self._stderr


def main():
    # ── Silently load, split, train, build index ──
    with _SuppressOutput():
        ratings, movies, users = load_data()
        train_df, test_df = train_test_split(ratings)

        n_users = ratings["user_id"].max()
        n_items = ratings["movie_id"].max()

        model = MatrixFactorization(n_users, n_items)
        model.fit_mse(train_df)
        model.fit_bpr(train_df)
        search_index = build_search_index(movies)

    # ── Print ONLY the metrics ──
    ndcg, hit = evaluate_model(model, train_df, test_df, n_items)

    # ── Launch chatbot ──
    bot = MovieChatbot(model, train_df, movies, users, search_index)
    bot.run()


if __name__ == "__main__":
    main()
