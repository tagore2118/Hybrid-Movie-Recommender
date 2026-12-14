import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import recommender as rec


def _make_sample_fixture():
    movies = pd.DataFrame([
        {
            "movie_id": 10,
            "title": "Space Hero",
            "genres": ["Action", "Science Fiction"],
            "cast": ["Actor A", "Actor B"],
            "director": "Dir One",
            "release_year": "2010",
            "vote_average": 8.1,
            "overview": "Sci-fi space battle.",
        },
        {
            "movie_id": 20,
            "title": "Space Hero 2",
            "genres": ["Action", "Science Fiction"],
            "cast": ["Actor A", "Actor C"],
            "director": "Dir One",
            "release_year": "2013",
            "vote_average": 7.8,
            "overview": "Return to space.",
        },
        {
            "movie_id": 30,
            "title": "Comedy Night",
            "genres": ["Comedy"],
            "cast": ["Actor D"],
            "director": "Dir Two",
            "release_year": "2015",
            "vote_average": 6.9,
            "overview": "Funny night out.",
        },
        {
            "movie_id": 40,
            "title": "Galaxy Quest",
            "genres": ["Action", "Adventure"],
            "cast": ["Actor B"],
            "director": "Dir Three",
            "release_year": "2018",
            "vote_average": 7.4,
            "overview": "Adventure across galaxies.",
        },
        {
            "movie_id": 50,
            "title": "Cold Start Indie",
            "genres": ["Drama"],
            "cast": ["Actor E"],
            "director": "Dir Four",
            "release_year": "2020",
            "vote_average": 7.0,
            "overview": "Quiet drama.",
        },
    ])
    content_dense = np.array([
        [0.0, 0.9, 0.1, 0.7, 0.2],
        [0.9, 0.0, 0.1, 0.6, 0.2],
        [0.1, 0.1, 0.0, 0.2, 0.3],
        [0.7, 0.6, 0.2, 0.0, 0.1],
        [0.2, 0.2, 0.3, 0.1, 0.0],
    ], dtype=np.float32)
    content_sim = csr_matrix(content_dense)

    tmdb_to_idx = {int(row["movie_id"]): i for i, row in movies.iterrows()}
    title_to_idx = {str(row["title"]): i for i, row in movies.iterrows()}

    # Only first 4 movies have CF ratings (movie_id 50 is cold-start)
    item_ids = np.array([10, 20, 30, 40])
    user_ids = np.array([1, 2, 3])
    R = csr_matrix(np.array([
        [5.0, 4.5, 1.0, 0.0],
        [4.5, 5.0, 1.5, 4.0],
        [1.0, 1.5, 5.0, 2.0],
    ]))
    R_bin = csr_matrix((R.toarray() > 0).astype(float))
    user_means = np.array([3.5, 3.75, 2.375])
    R_centered = csr_matrix(np.array([
        [1.5, 1.0, -2.5, 0.0],
        [0.75, 1.25, -2.25, 0.25],
        [-1.375, -0.875, 2.625, -0.375],
    ]))
    item_sim = csr_matrix(np.array([
        [0.0, 0.9, -0.8, 0.4],
        [0.9, 0.0, -0.7, 0.5],
        [-0.8, -0.7, 0.0, -0.3],
        [0.4, 0.5, -0.3, 0.0],
    ], dtype=np.float32))
    user_sim = np.array([
        [0.0, 0.9, -0.9],
        [0.9, 0.0, -0.85],
        [-0.9, -0.85, 0.0],
    ], dtype=np.float32)

    cf = {
        "user_ids": user_ids,
        "item_ids": item_ids,
        "user_to_idx": {int(u): i for i, u in enumerate(user_ids)},
        "item_to_idx": {int(m): i for i, m in enumerate(item_ids)},
        "R": R,
        "R_bin": R_bin,
        "R_centered": R_centered,
        "user_means": user_means,
        "item_sim": item_sim,
        "user_sim": user_sim,
        "U": np.array([[0.8, 0.1], [0.75, 0.2], [-0.85, 0.1]], dtype=np.float32),
        "sigma": np.array([2.5, 0.8], dtype=np.float32),
        "Vt": np.array([[0.6, 0.65, -0.7, 0.3], [0.1, 0.2, 0.1, 0.5]], dtype=np.float32),
    }
    return movies, content_sim, cf, tmdb_to_idx, title_to_idx


def test_content_excludes_self_and_explains():
    movies, content_sim, _, _, title_to_idx = _make_sample_fixture()
    res = rec.recommend_content("Space Hero", 3, movies, content_sim, title_to_idx)
    assert len(res) == 3
    assert all(item["title"] != "Space Hero" for item in res)
    assert res[0]["title"] == "Space Hero 2"
    assert "Same director: Dir One" in res[0]["reason"]


def test_item_cf_handles_cold_start_cleanly():
    movies, _, cf, tmdb_to_idx, title_to_idx = _make_sample_fixture()
    assert rec.recommend_item_cf("Cold Start Indie", 3, movies, cf, tmdb_to_idx, title_to_idx) == []


def test_hybrid_cold_start_fallback():
    movies, content_sim, cf, tmdb_to_idx, title_to_idx = _make_sample_fixture()
    res, label = rec.recommend_hybrid_movie(
        "Cold Start Indie", 0.5, 3, movies, content_sim, cf, tmdb_to_idx, title_to_idx
    )
    assert label == "Content-only (cold-start fallback)"
    assert len(res) == 3
    assert all(item["title"] != "Cold Start Indie" for item in res)


def test_hybrid_movie_with_cf_signal():
    movies, content_sim, cf, tmdb_to_idx, title_to_idx = _make_sample_fixture()
    res, label = rec.recommend_hybrid_movie(
        "Space Hero", 0.5, 2, movies, content_sim, cf, tmdb_to_idx, title_to_idx
    )
    assert label == "Hybrid (Content + Item-CF)"
    assert len(res) == 2
    assert res[0]["title"] == "Space Hero 2"


def test_existing_user_excludes_seen_movies():
    movies, content_sim, cf, tmdb_to_idx, _ = _make_sample_fixture()
    for algo in ("User-based CF", "SVD", "Hybrid"):
        res = rec.recommend_existing_user(1, algo, 3, movies, content_sim, cf, tmdb_to_idx)
        # User 1 has seen movie_ids 10, 20, 30 -> only 40 ('Galaxy Quest') is unseen
        assert res[0]["title"] == "Galaxy Quest"
        assert res[0]["reason"]


def test_new_user_handles_identical_ratings_without_nan():
    movies, content_sim, cf, tmdb_to_idx, title_to_idx = _make_sample_fixture()
    # Identical ratings produce zero variance in centered vector -> tests SVD fallback path
    res = rec.recommend_for_new_user(
        {"Space Hero": 4.0, "Space Hero 2": 4.0},
        "Hybrid",
        2,
        movies,
        content_sim,
        cf,
        tmdb_to_idx,
        title_to_idx,
    )
    assert len(res) == 2
    assert all(item["title"] not in {"Space Hero", "Space Hero 2"} for item in res)
    assert all("nan" not in item["subtitle"].lower() for item in res)
