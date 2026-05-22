"""
RAG Pipeline — TF-IDF + Cosine Similarity over movie metadata.

Pure numpy implementation — no FAISS, no sentence-transformers, no sklearn.
Enables semantic search: "a funny 90s movie" → finds matching movies.
"""

import re
import math
import numpy as np
from config import GENRE_NAMES_NO_UNKNOWN


class MovieSearchIndex:
    """TF-IDF based movie search using only numpy. No external ML deps."""

    def __init__(self):
        self.documents = []      # list of raw text per movie
        self.metadata = []       # list of dicts per movie
        self.vocab = {}          # word → index
        self.idf = None          # inverse document frequency vector
        self.tfidf_matrix = None # (n_docs, vocab_size) matrix

    def _tokenize(self, text):
        """Simple word tokenizer: lowercase, split on non-alphanumeric."""
        return re.findall(r'[a-z0-9]+', text.lower())

    def build(self, movies_df):
        """Build the TF-IDF index from the movies DataFrame."""
        self.documents = []
        self.metadata = []

        for _, row in movies_df.iterrows():
            genres = [g for g in GENRE_NAMES_NO_UNKNOWN if row.get(g, 0) == 1]
            genre_str = ", ".join(genres) if genres else "Unknown"
            year = str(row.get("release_date", "Unknown"))

            # Rich text representation for search
            text = f"{row['title']} {genre_str} {year} {' '.join(genres)}"
            self.documents.append(text)
            self.metadata.append({
                "movie_id": int(row["movie_id"]),
                "title": row["title"],
                "genres": genre_str,
                "release_date": year,
            })

        # Build vocabulary
        doc_freq = {}  # word → number of docs containing it
        tokenized_docs = []

        for doc in self.documents:
            tokens = self._tokenize(doc)
            tokenized_docs.append(tokens)
            unique_tokens = set(tokens)
            for t in unique_tokens:
                doc_freq[t] = doc_freq.get(t, 0) + 1

        # Assign vocab indices (filter rare words with df < 1)
        self.vocab = {word: idx for idx, (word, _) in enumerate(
            sorted(doc_freq.items())
        )}
        vocab_size = len(self.vocab)
        n_docs = len(self.documents)

        # Compute IDF: log(N / df)
        self.idf = np.zeros(vocab_size)
        for word, idx in self.vocab.items():
            self.idf[idx] = math.log((n_docs + 1) / (doc_freq[word] + 1)) + 1

        # Compute TF-IDF matrix
        self.tfidf_matrix = np.zeros((n_docs, vocab_size))
        for doc_idx, tokens in enumerate(tokenized_docs):
            # Term frequency
            tf = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1

            for word, count in tf.items():
                if word in self.vocab:
                    word_idx = self.vocab[word]
                    # TF * IDF (log-normalized TF)
                    self.tfidf_matrix[doc_idx, word_idx] = (
                        (1 + math.log(count)) * self.idf[word_idx]
                    )

        # Normalize rows for cosine similarity
        norms = np.linalg.norm(self.tfidf_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1  # avoid division by zero
        self.tfidf_matrix = self.tfidf_matrix / norms

        # Index built silently

    def search(self, query, k=10):
        """
        Semantic search using TF-IDF cosine similarity.
        Returns list of dicts with movie_id, title, genres, score.
        """
        if self.tfidf_matrix is None:
            return []

        # Vectorize query
        tokens = self._tokenize(query)
        query_vec = np.zeros(len(self.vocab))
        tf = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1

        for word, count in tf.items():
            if word in self.vocab:
                idx = self.vocab[word]
                query_vec[idx] = (1 + math.log(count)) * self.idf[idx]

        # Normalize
        norm = np.linalg.norm(query_vec)
        if norm == 0:
            return []
        query_vec = query_vec / norm

        # Cosine similarity (since both are normalized, just dot product)
        similarities = self.tfidf_matrix @ query_vec

        # Top-k
        top_indices = np.argsort(-similarities)[:k]

        results = []
        for idx in top_indices:
            if similarities[idx] > 0:
                meta = self.metadata[idx].copy()
                meta["similarity"] = round(float(similarities[idx]), 3)
                results.append(meta)

        return results


def build_search_index(movies_df):
    """Build and return a MovieSearchIndex."""
    index = MovieSearchIndex()
    index.build(movies_df)
    return index


def search_movies(index, query, k=10):
    """Search movies using the index."""
    return index.search(query, k=k)
