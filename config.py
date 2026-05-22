"""
Configuration — Central constants for the entire project.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# ── Paths ──
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "ml-100k")
DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

# ── API Keys ──
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = "llama-3.3-70b-versatile"

# ── Model Hyperparameters (tuned for maximum Hit Rate) ──
N_FACTORS = 128           # more latent dimensions → richer representations
LEARNING_RATE = 0.007     # slightly lower for smoother MSE convergence
REGULARIZATION = 0.005    # less reg → let the model fit harder
N_EPOCHS_MSE = 35         # more MSE epochs for better rating accuracy
N_EPOCHS_BPR = 40         # significantly more BPR epochs for ranking quality
BPR_LR = 0.015            # higher BPR lr for aggressive ranking optimisation
BPR_REG = 0.005           # lighter BPR reg

# ── Evaluation ──
RATING_THRESHOLD = 4.0
TOP_K = 10
N_NEGATIVES = 99

# ── Genre List ──
GENRE_NAMES = [
    "unknown", "Action", "Adventure", "Animation", "Children's",
    "Comedy", "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
    "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller",
    "War", "Western",
]

GENRE_NAMES_NO_UNKNOWN = GENRE_NAMES[1:]  # Without 'unknown'
