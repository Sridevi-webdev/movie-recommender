#!/usr/bin/env python3
"""
train.py
- Trains the hybrid recommender components:
  * TF-IDF (content-based on genres) -> saves vectorizer + sparse matrix
  * SVD (collaborative filtering on ratings) -> saves Surprise SVD model
- Expects files in the same folder:
  * movies.csv
  * ratings_small.csv
Outputs:
  * tfidf_vectorizer.pkl
  * tfidf_matrix.npz
  * svd_model.pkl
  * movies_clean.csv  (keeps only necessary columns + stable indexing)
"""
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy import sparse
from surprise import SVD, Dataset, Reader

DATA_DIR = Path(__file__).parent

def main():
    print("Loading data ...")
    movies = pd.read_csv(DATA_DIR / "movies.csv")
    ratings = pd.read_csv(DATA_DIR / "ratings.csv")

    # Clean/prepare movies
    movies['genres'] = movies['genres'].fillna('')
    # Keep only necessary columns, reset index for stable lookup
    movies_clean = movies[['movieId','title','genres']].reset_index(drop=True)
    movies_clean.to_csv(DATA_DIR / "movies_clean.csv", index=False)
    print(f"movies_clean.csv saved with {len(movies_clean)} movies.")

    # ---------- Content-based (TF-IDF on genres) ----------
    print("Fitting TF-IDF on genres ...")
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(movies_clean['genres'])  # sparse matrix

    # Save vectorizer and TF-IDF matrix (sparse)
    with open(DATA_DIR / "tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    sparse.save_npz(DATA_DIR / "tfidf_matrix.npz", tfidf_matrix)
    print("Saved tfidf_vectorizer.pkl and tfidf_matrix.npz")

    # ---------- Collaborative (SVD on ratings) ----------
    print("Training SVD on ratings_small.csv ...")
    reader = Reader(rating_scale=(0.5, 5))
    data = Dataset.load_from_df(ratings[['userId','movieId','rating']], reader)
    trainset = data.build_full_trainset()

    svd = SVD()  # default params are fine for demo
    svd.fit(trainset)
    with open(DATA_DIR / "svd_model.pkl", "wb") as f:
        pickle.dump(svd, f)
    print("Saved svd_model.pkl")

    print("✅ Training complete. You can now run the Flask app.")

if __name__ == "__main__":
    main()
