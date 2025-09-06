# 🎬 Hybrid Movie Recommendation System (Cosine Similarity + SVD) — Flask

A beginner-friendly project that trains a **hybrid recommender** on MovieLens:
- **Content-based**: TF‑IDF over *genres* + cosine similarity (computed on the fly with sparse matrices)
- **Collaborative**: SVD (Surprise) over user ratings
- **Web app**: Flask UI to enter a movie title and optional user ID

## 🗂️ Project Structure
```
movie-recommender/
│── app.py                  # Flask web app (serves recommendations)
│── train.py                # Train TF‑IDF + SVD and save artifacts
│── movies.csv              # Movie metadata (from MovieLens)
│── ratings_small.csv       # Ratings (100k) from MovieLens
│── movies_clean.csv        # Saved during training
│── tfidf_matrix.npz        # Saved during training
│── tfidf_vectorizer.pkl    # Saved during training
│── svd_model.pkl           # Saved during training
│── templates/
│     └── index.html        # Simple UI
│── requirements.txt        # Dependencies
│── static/                 # (optional) assets
```

## ⚙️ Setup (Local)
1. Put `movies.csv` and `ratings_small.csv` into this folder.
2. Create a venv (recommended) and install requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Train models and save artifacts:
   ```bash
   python train.py
   ```
4. Run the web app:
   ```bash
   python app.py
   ```
5. Open http://127.0.0.1:5000/ and try a title like `Toy Story (1995)`.

> Behind the scenes: The app finds **content-similar movies** (via TF‑IDF dot product)
and then **re-ranks** them by the **SVD-predicted rating** for the given user ID.

## 🧠 Why this design?
- **No huge cosine matrix** saved — we keep memory small by storing only the sparse TF‑IDF matrix and computing similarities per request.
- **Beginner-friendly** — minimal code, clear separation:
  - `train.py` = model training
  - `app.py` = serving recommendations
- **Extensible** — you can switch TF‑IDF from `genres` to combined `title + tags`, add more signals, or replace SVD with more advanced CF models.

## 🚀 Deploy & Showcase
- **Local deploy** is enough to say “deployed via Flask” on your resume.
- To showcase on **GitHub**:
  1. Commit this folder to a repo.
  2. Add screenshots (UI + terminal).
  3. Keep a clean `README.md` with steps (like this one).
- Optional: host the Flask app on services like **Render**, **Railway**, or **Hugging Face Spaces** and add the URL to your README.

## ✅ Example Resume Line
> Movie Recommendation System: Built a hybrid recommender (Cosine Similarity + SVD) using MovieLens dataset, deployed via Flask.
```

## 🧪 Quick Test (after training)
Try some titles (as in `movies.csv`):
- `Toy Story (1995)`
- `Jumanji (1995)`
- `Heat (1995)`

If you mistype, the app will try a close match for you.
