# Hybrid Movie Recommender System

A movie recommendation web application combining **Content-Based Filtering**, **Item-Based Collaborative Filtering**, **User-Based Collaborative Filtering**, **SVD Matrix Factorization**, and **Hybrid** blending with cold-start fallback—built with Python, Scikit-learn, SciPy, and Streamlit.

## Features

- **Multi-field Content-Based Filtering**: Uses `TfidfVectorizer` separately across plot (`overview + tagline` with bigrams), genres & keywords, top-5 cast, and director(s), stored as a compact top-200 sparse `csr_matrix`.
- **Item-Based Collaborative Filtering**: Adjusted cosine similarity with co-rating significance weighting.
- **User-Based Collaborative Filtering**: Mean-centered user similarity with significance weighting, supporting both dataset user IDs and live cold-start recommendations when a new user rates 4 movies.
- **Matrix Factorization (SVD)**: Sparse truncated SVD (`scipy.sparse.linalg.svds`) with fold-in support for new users.
- **Hybrid Blending & Cold-Start Fallback**: Combines content and collaborative signals, falling back to content-only when a movie has no ratings in the CF dataset.
- **Rich Movie Cards & Explanations**: Displays poster, release year, TMDB rating, genres, plot overview popover, and a reason explaining *why* each movie was recommended.

## Project Structure

```text
Hybrid_Model/
├── app.py                  # Streamlit UI
├── recommender.py          # Core recommendation & explanation engine
├── tests/
│   └── test_recommender.py # Unit tests for all recommender modes & edge cases
├── movie_dict.pkl          # Movie metadata & readable attributes
├── similarity.pkl          # Sparse top-200 content similarity matrix
├── cf_models.pkl           # Compact CF matrices, user/item similarities & SVD factors
├── requirements.txt        # Minimal runtime dependencies
├── .gitignore
└── README.md
```

## Datasets

- **Content metadata**: TMDB 5000 Movie Dataset (`tmdb_5000_movies.csv`, `tmdb_5000_credits.csv`)
- **User ratings & ID mapping**: Kaggle *The Movies Dataset* (`ratings_small.csv`, `links_small.csv`), linked via `tmdbId`

## Evaluation Benchmark (Held-Out 20% Per-User Split)

| Model | Precision@5 | Recall@5 | NDCG@5 | HitRate@5 | CatalogCoverage | IntraListDiversity |
|---|---:|---:|---:|---:|---:|---:|
| Popularity Baseline | 0.1521 | 0.0856 | 0.1739 | 0.4661 | 0.0092 | 0.9930 |
| Content-Only | 0.0302 | 0.0260 | 0.0392 | 0.1291 | 0.1676 | 0.8694 |
| Item-CF | 0.1713 | 0.0989 | 0.2049 | 0.4945 | 0.1454 | 0.9838 |
| User-CF | 0.0082 | 0.0034 | 0.0082 | 0.0378 | 0.2489 | 0.9952 |
| SVD | 0.1603 | 0.0994 | 0.1906 | 0.4866 | 0.0850 | 0.9865 |
| **Hybrid** | **0.1795** | **0.1009** | **0.2150** | **0.5039** | 0.1238 | 0.9777 |

Explicit rating prediction error: **User-CF** (`RMSE: 0.9143`, `MAE: 0.6896`) | **SVD** (`RMSE: 0.9194`, `MAE: 0.7121`).

## Setup & Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. (Optional, for TMDB posters) Create `.streamlit/secrets.toml`:
   ```toml
   TMDB_API_KEY = "your_tmdb_api_key"
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
4. Run unit tests:
   ```bash
   pytest tests/test_recommender.py
   ```
