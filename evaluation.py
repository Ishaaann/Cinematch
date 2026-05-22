"""
Evaluation — NDCG@K and Hit Rate@K with negative sampling.
"""

import numpy as np
import pandas as pd
from config import RATING_THRESHOLD, TOP_K, N_NEGATIVES


def evaluate_model(model, train_df, test_df, n_items, k=TOP_K, n_negatives=N_NEGATIVES):
    """
    Leave-one-out evaluation:
    For each test user with a positive interaction (rating >= threshold),
    mix the positive item with n_negatives random unseen items,
    check if positive lands in top-K.
    """
    all_ratings = pd.concat([train_df, test_df])
    user_items = all_ratings.groupby("user_id")["movie_id"].apply(set).to_dict()
    all_item_ids = set(range(1, n_items + 1))

    ndcg_scores = []
    hit_scores = []
    test_users = test_df["user_id"].unique()
    np.random.seed(42)

    for uid in test_users:
        row = test_df[test_df["user_id"] == uid].iloc[0]
        pos_item = row["movie_id"]
        if row["rating"] < RATING_THRESHOLD:
            continue

        interacted = user_items.get(uid, set())
        candidates = list(all_item_ids - interacted)
        neg_items = (
            candidates if len(candidates) < n_negatives
            else list(np.random.choice(candidates, size=n_negatives, replace=False))
        )

        eval_items = np.array([pos_item] + neg_items)

        # Use raw ranking scores (not clipped ratings) for evaluation
        scores = model.rank_score_batch(uid, eval_items)

        ranked = eval_items[np.argsort(-scores)]
        top_k = ranked[:k]

        hit = 1.0 if pos_item in top_k else 0.0
        hit_scores.append(hit)

        if pos_item in top_k:
            rank_pos = np.where(top_k == pos_item)[0][0]
            dcg = 1.0 / np.log2(rank_pos + 2)
        else:
            dcg = 0.0
        ndcg_scores.append(dcg)

    avg_ndcg = np.mean(ndcg_scores) if ndcg_scores else 0.0
    avg_hit = np.mean(hit_scores) if hit_scores else 0.0

    print(f"\n  +-----------------------------------+")
    print(f"  |  NDCG@{k}:      {avg_ndcg:.4f}            |")
    print(f"  |  Hit Rate@{k}:  {avg_hit:.4f}            |")
    print(f"  |  Users:         {len(ndcg_scores):>4d}            |")
    print(f"  +-----------------------------------+\n")

    return avg_ndcg, avg_hit
