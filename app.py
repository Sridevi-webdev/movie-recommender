#!/usr/bin/env python3
from flask import Flask, request, render_template
import pandas as pd
import numpy as np
import pickle
from scipy import sparse
from pathlib import Path
from difflib import get_close_matches

BASE_DIR = Path(__file__).parent

# Load artifacts
movies = pd.read_csv(BASE_DIR / "movies_clean.csv")  # movieId, title, genres; index aligns with TF-IDF rows
with open(BASE_DIR / "tfidf_vectorizer.pkl", "rb") as f:
    tfidf_vectorizer = pickle.load(f)
tfidf_matrix = sparse.load_npz(BASE_DIR / "tfidf_matrix.npz")  # sparse CSR
with open(BASE_DIR / "svd_model.pkl", "rb") as f:
    svd = pickle.load(f)

app = Flask(__name__)

def find_title_index(user_title: str):
    """Return (best_title, index) using fuzzy match on 'title' column."""
    titles = movies['title'].tolist()
    # try exact first
    exact = movies.index[movies['title'].str.lower() == user_title.lower()]
    if len(exact):
        idx = int(exact[0])
        return movies.loc[idx, 'title'], idx
    # fuzzy fallback
    matches = get_close_matches(user_title, titles, n=1, cutoff=0.6)
    if matches:
        best = matches[0]
        idx = int(movies.index[movies['title'] == best][0])
        return best, idx
    return None, None

def hybrid_recommend(movie_title: str, user_id: int = 1, top_n: int = 10):
    """
    Hybrid logic:
      1) Use TF-IDF to find content-similar movies to the query movie.
      2) Re-rank those similar movies by SVD-predicted rating for `user_id`.
    Returns list of dicts: [{title, movieId, score_pred, similarity}, ...]
    """
    best_title, idx = find_title_index(movie_title)
    if idx is None:
        return [], f"No close match found for '{movie_title}'. Try another title."

    # Content-based similarities via sparse dot product (no need to store full cosine matrix)
    sims = (tfidf_matrix[idx] @ tfidf_matrix.T).toarray().ravel()
    # Get candidate indices sorted by similarity (skip the same movie at position idx)
    order = np.argsort(-sims)  # descending
    # Filter out the same movie and keep a reasonably larger candidate set
    candidates = [i for i in order if i != idx][:50]

    # SVD predictions for the user on candidate movieIds
    candidate_movieIds = movies.iloc[candidates]['movieId'].tolist()
    preds = [svd.predict(user_id, int(mid)).est for mid in candidate_movieIds]

    # Prepare results with both signals
    results = []
    for rank, (i, mid, pred) in enumerate(zip(candidates, candidate_movieIds, preds)):
        results.append({
            "title": movies.iloc[i]['title'],
            "movieId": int(mid),
            "similarity": float(sims[i]),
            "score_pred": float(pred)
        })

    # Re-rank by predicted rating primarily, then similarity as tiebreaker
    results = sorted(results, key=lambda x: (x["score_pred"], x["similarity"]), reverse=True)[:top_n]
    return results, f"Showing recommendations for '{best_title}' (user {user_id})."

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", recommendations=None, message=None)

@app.route("/recommend", methods=["POST"])
def recommend():
    movie_title = request.form.get("movie", "").strip()
    user_id_raw = request.form.get("user_id", "").strip()
    user_id = int(user_id_raw) if user_id_raw.isdigit() else 1

    if not movie_title:
        return render_template("index.html", recommendations=None, message="Please enter a movie title.")

    recs, message = hybrid_recommend(movie_title, user_id=user_id, top_n=10)
    return render_template("index.html", recommendations=recs, message=message)

if __name__ == "__main__":
    # debug=True for development only. In production, use a WSGI server like gunicorn.
    app.run(debug=True)
