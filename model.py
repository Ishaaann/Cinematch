"""
Matrix Factorization Model -- MSE + BPR dual-objective training.

MSE phase:  learns accurate rating predictions (for the chatbot).
BPR phase:  fine-tunes for ranking quality (maximises NDCG / Hit Rate).

IMPORTANT: MSE parameters are saved before BPR, so predict() always
returns calibrated 1-5 ratings. BPR scores are used only for ranking.
"""

import numpy as np
from config import (
    N_FACTORS, LEARNING_RATE, REGULARIZATION,
    N_EPOCHS_MSE, N_EPOCHS_BPR, BPR_LR, BPR_REG,
)


class MatrixFactorization:
    """SGD Matrix Factorization with biases + optional BPR fine-tuning."""

    def __init__(self, n_users, n_items, n_factors=N_FACTORS):
        self.n_factors = n_factors
        self.n_users = n_users
        self.n_items = n_items

        scale = 0.05 / np.sqrt(n_factors)
        self.user_factors = np.random.normal(0, scale, (n_users + 1, n_factors))
        self.item_factors = np.random.normal(0, scale, (n_items + 1, n_factors))
        self.user_bias = np.zeros(n_users + 1)
        self.item_bias = np.zeros(n_items + 1)
        self.global_mean = 0.0

        # MSE snapshots (saved after MSE, used for calibrated predictions)
        self._mse_user_factors = None
        self._mse_item_factors = None
        self._mse_user_bias = None
        self._mse_item_bias = None
        self._mse_global_mean = 0.0

    # -- MSE Training (rating prediction) --------------------------------
    def fit_mse(self, train_df, n_epochs=N_EPOCHS_MSE, lr=LEARNING_RATE, reg=REGULARIZATION):
        """Train with MSE loss for accurate rating prediction."""
        self.global_mean = train_df["rating"].mean()
        users = train_df["user_id"].values
        items = train_df["movie_id"].values
        ratings = train_df["rating"].values.astype(np.float64)

        best_rmse = float("inf")
        patience, patience_counter = 5, 0

        for epoch in range(n_epochs):
            indices = np.random.permutation(len(ratings))
            total_loss = 0.0

            # Decay learning rate
            current_lr = lr * (0.95 ** epoch)

            for idx in indices:
                u, i, r = users[idx], items[idx], ratings[idx]
                pred = (
                    self.global_mean
                    + self.user_bias[u]
                    + self.item_bias[i]
                    + np.dot(self.user_factors[u], self.item_factors[i])
                )
                error = r - pred
                total_loss += error ** 2

                self.user_bias[u] += current_lr * (error - reg * self.user_bias[u])
                self.item_bias[i] += current_lr * (error - reg * self.item_bias[i])

                uf = self.user_factors[u].copy()
                self.user_factors[u] += current_lr * (error * self.item_factors[i] - reg * uf)
                self.item_factors[i] += current_lr * (error * uf - reg * self.item_factors[i])

            rmse = np.sqrt(total_loss / len(ratings))

            # Early stopping
            if rmse < best_rmse - 1e-4:
                best_rmse = rmse
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

        # *** SAVE MSE parameters before BPR overwrites them ***
        self._mse_user_factors = self.user_factors.copy()
        self._mse_item_factors = self.item_factors.copy()
        self._mse_user_bias = self.user_bias.copy()
        self._mse_item_bias = self.item_bias.copy()
        self._mse_global_mean = self.global_mean

    # -- BPR Training (ranking optimisation) -----------------------------
    def fit_bpr(self, train_df, n_epochs=N_EPOCHS_BPR, lr=BPR_LR, reg=BPR_REG):
        """
        BPR fine-tuning: for each (user, pos_item), sample a negative item
        and push positive score above negative score.  Directly improves
        NDCG and Hit Rate.
        """
        user_items = train_df.groupby("user_id")["movie_id"].apply(set).to_dict()

        users = train_df["user_id"].values
        items = train_df["movie_id"].values

        for epoch in range(n_epochs):
            indices = np.random.permutation(len(users))
            current_lr = lr * (0.95 ** epoch)

            for idx in indices:
                u = users[idx]
                pos_i = items[idx]

                # Sample negative item (not interacted)
                interacted = user_items.get(u, set())
                neg_i = np.random.randint(1, self.n_items + 1)
                while neg_i in interacted:
                    neg_i = np.random.randint(1, self.n_items + 1)

                # Scores
                pos_score = (
                    self.user_bias[u] + self.item_bias[pos_i]
                    + np.dot(self.user_factors[u], self.item_factors[pos_i])
                )
                neg_score = (
                    self.user_bias[u] + self.item_bias[neg_i]
                    + np.dot(self.user_factors[u], self.item_factors[neg_i])
                )

                diff = pos_score - neg_score
                # Clip to avoid overflow in exp
                diff = np.clip(diff, -30, 30)
                sigmoid = 1.0 / (1.0 + np.exp(diff))

                # Gradients
                self.user_bias[u] += current_lr * (sigmoid * 1.0 - reg * self.user_bias[u])
                self.item_bias[pos_i] += current_lr * (sigmoid * 1.0 - reg * self.item_bias[pos_i])
                self.item_bias[neg_i] += current_lr * (sigmoid * (-1.0) - reg * self.item_bias[neg_i])

                uf = self.user_factors[u].copy()
                pos_if = self.item_factors[pos_i].copy()
                neg_if = self.item_factors[neg_i].copy()

                self.user_factors[u] += current_lr * (sigmoid * (pos_if - neg_if) - reg * uf)
                self.item_factors[pos_i] += current_lr * (sigmoid * uf - reg * pos_if)
                self.item_factors[neg_i] += current_lr * (sigmoid * (-uf) - reg * neg_if)

    # -- Prediction (calibrated MSE ratings) -----------------------------
    def predict(self, user_id, item_id):
        """
        Predict calibrated rating (1-5) for a single (user, item) pair.
        Uses the MSE-trained parameters, NOT BPR-inflated ones.
        """
        uf = self._mse_user_factors if self._mse_user_factors is not None else self.user_factors
        if_ = self._mse_item_factors if self._mse_item_factors is not None else self.item_factors
        ub = self._mse_user_bias if self._mse_user_bias is not None else self.user_bias
        ib = self._mse_item_bias if self._mse_item_bias is not None else self.item_bias
        gm = self._mse_global_mean if self._mse_user_factors is not None else self.global_mean

        if user_id >= len(ub) or item_id >= len(ib):
            return gm

        pred = gm + ub[user_id] + ib[item_id] + np.dot(uf[user_id], if_[item_id])
        return float(np.clip(pred, 1.0, 5.0))

    def predict_batch(self, user_id, item_ids):
        """
        Predict calibrated ratings (1-5) for one user vs many items.
        Uses MSE-trained parameters for accurate rating estimates.
        """
        uf = self._mse_user_factors if self._mse_user_factors is not None else self.user_factors
        if_ = self._mse_item_factors if self._mse_item_factors is not None else self.item_factors
        ub = self._mse_user_bias if self._mse_user_bias is not None else self.user_bias
        ib = self._mse_item_bias if self._mse_item_bias is not None else self.item_bias
        gm = self._mse_global_mean if self._mse_user_factors is not None else self.global_mean

        if user_id >= len(ub):
            return np.full(len(item_ids), gm)

        valid = item_ids < len(ib)
        preds = np.full(len(item_ids), gm)
        vi = item_ids[valid]
        preds[valid] = gm + ub[user_id] + ib[vi] + if_[vi] @ uf[user_id]
        return np.clip(preds, 1.0, 5.0)

    def rank_score_batch(self, user_id, item_ids):
        """
        Raw BPR ranking scores (no clipping) -- used for evaluation only.
        These are the BPR-tuned parameters that maximize NDCG/HitRate.
        """
        if user_id >= len(self.user_bias):
            return np.zeros(len(item_ids))
        valid = item_ids < len(self.item_bias)
        scores = np.zeros(len(item_ids))
        vi = item_ids[valid]
        scores[valid] = (
            self.user_bias[user_id]
            + self.item_bias[vi]
            + self.item_factors[vi] @ self.user_factors[user_id]
        )
        return scores
