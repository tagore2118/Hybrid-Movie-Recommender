from collections import Counter
from collections.abc import Callable
from typing import Any
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.metrics.pairwise import cosine_similarity


def minmax(arr: np.ndarray) -> np.ndarray:
    arr_f = np.asarray(arr, dtype=np.float64)
    lo = float(np.min(arr_f))
    hi = float(np.max(arr_f))
    if hi - lo < 1e-9:
        return np.zeros_like(arr_f, dtype=np.float64)
    return (arr_f - lo) / (hi - lo)


def get_row(matrix: Any, idx: int) -> np.ndarray:
    row = matrix[idx]
    if issparse(matrix):
        return np.asarray(row.toarray().ravel(), dtype=np.float64)
    return np.asarray(row, dtype=np.float64)


def _as_list(val: Any) -> list[str]:
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val if str(x).strip()]
    return []


def explain_movie_match(
    source_row: pd.Series,
    target_row: pd.Series,
    cf_contrib: float = 0.0,
    content_only: bool = False,
) -> str:
    reasons: list[str] = []

    src_genres = set(_as_list(source_row.get("genres")))
    tgt_genres = _as_list(target_row.get("genres"))
    shared_genres = [g for g in tgt_genres if g in src_genres]
    if shared_genres:
        reasons.append(f"Genres: {', '.join(shared_genres[:3])}")

    src_dir = str(source_row.get("director", "")).strip()
    tgt_dir = str(target_row.get("director", "")).strip()
    if src_dir and tgt_dir:
        src_dirs = {d.strip() for d in src_dir.split(",") if d.strip()}
        shared_dirs = [d.strip() for d in tgt_dir.split(",") if d.strip() in src_dirs]
        if shared_dirs:
            reasons.append(f"Same director: {', '.join(shared_dirs)}")

    src_cast = set(_as_list(source_row.get("cast")))
    tgt_cast = _as_list(target_row.get("cast"))
    shared_cast = [c for c in tgt_cast if c in src_cast]
    if shared_cast:
        reasons.append(f"Shared cast: {', '.join(shared_cast[:2])}")

    if not content_only and cf_contrib > 0.25:
        reasons.append("Strong co-rating overlap from similar viewers")

    if not reasons:
        return "Similar plot & thematic keywords"
    return " · ".join(reasons)


def explain_user_match(
    target_row: pd.Series,
    top_user_genres: list[str],
    algorithm: str,
) -> str:
    tgt_genres = _as_list(target_row.get("genres"))
    matched_genres = [g for g in tgt_genres if g in set(top_user_genres)]
    parts: list[str] = []
    if matched_genres:
        parts.append(f"Matches your taste in {', '.join(matched_genres[:3])}")
    if algorithm == "User-based CF":
        parts.append("Liked by viewers with similar ratings")
    elif algorithm == "SVD":
        parts.append("Strong latent-factor match")
    else:
        parts.append("Top blend of SVD, similar viewers & content")
    return " · ".join(parts)


def build_movie_card(
    content_idx: int,
    subtitle: str,
    reason: str,
    movies: pd.DataFrame,
    poster_fetcher: Callable[[int], str | None] | None = None,
) -> dict[str, Any]:
    row = movies.iloc[content_idx]
    movie_id = int(row["movie_id"])
    vote_raw = row.get("vote_average", 0.0)
    vote_avg = float(vote_raw) if pd.notna(vote_raw) else 0.0
    return {
        "movie_id": movie_id,
        "title": str(row["title"]),
        "release_year": str(row.get("release_year", "") or ""),
        "vote_average": vote_avg,
        "genres": _as_list(row.get("genres")),
        "director": str(row.get("director", "") or ""),
        "cast": _as_list(row.get("cast")),
        "overview": str(row.get("overview", "") or ""),
        "subtitle": subtitle,
        "reason": reason,
        "poster": poster_fetcher(movie_id) if poster_fetcher is not None else None,
    }


def recommend_content(
    movie_title: str,
    top_n: int,
    movies: pd.DataFrame,
    content_sim: Any,
    title_to_content_idx: dict[str, int],
    poster_fetcher: Callable[[int], str | None] | None = None,
) -> list[dict[str, Any]]:
    if movie_title not in title_to_content_idx:
        return []
    c_idx = title_to_content_idx[movie_title]
    source_row = movies.iloc[c_idx]
    scores = get_row(content_sim, c_idx).copy()
    scores[c_idx] = -np.inf
    top_indices = np.argsort(scores)[::-1][:top_n]
    return [
        build_movie_card(
            int(i),
            f"Content match: {float(scores[i]):.2f}",
            explain_movie_match(source_row, movies.iloc[int(i)], content_only=True),
            movies,
            poster_fetcher,
        )
        for i in top_indices
    ]


def recommend_item_cf(
    movie_title: str,
    top_n: int,
    movies: pd.DataFrame,
    cf: dict[str, Any],
    tmdb_to_content_idx: dict[int, int],
    title_to_content_idx: dict[str, int],
    poster_fetcher: Callable[[int], str | None] | None = None,
) -> list[dict[str, Any]]:
    if movie_title not in title_to_content_idx:
        return []
    c_src = title_to_content_idx[movie_title]
    source_row = movies.iloc[c_src]
    tmdb_id = int(source_row["movie_id"])
    if tmdb_id not in cf["item_to_idx"]:
        return []
    item_idx = int(cf["item_to_idx"][tmdb_id])
    scores = get_row(cf["item_sim"], item_idx).copy()
    scores[item_idx] = -np.inf
    top_indices = np.argsort(scores)[::-1][:top_n]
    results: list[dict[str, Any]] = []
    for idx in top_indices:
        c_idx = tmdb_to_content_idx[int(cf["item_ids"][int(idx)])]
        cf_val = float(scores[int(idx)])
        results.append(
            build_movie_card(
                c_idx,
                f"Item-CF similarity: {cf_val:.2f}",
                explain_movie_match(source_row, movies.iloc[c_idx], cf_contrib=cf_val),
                movies,
                poster_fetcher,
            )
        )
    return results


def recommend_hybrid_movie(
    movie_title: str,
    w_content: float,
    top_n: int,
    movies: pd.DataFrame,
    content_sim: Any,
    cf: dict[str, Any] | None,
    tmdb_to_content_idx: dict[int, int],
    title_to_content_idx: dict[str, int],
    poster_fetcher: Callable[[int], str | None] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    if movie_title not in title_to_content_idx:
        return [], "Movie not found"
    c_idx = title_to_content_idx[movie_title]
    source_row = movies.iloc[c_idx]
    c_scores = minmax(get_row(content_sim, c_idx))
    tmdb_id = int(source_row["movie_id"])

    if cf is None or tmdb_id not in cf["item_to_idx"]:
        final_scores = c_scores.copy()
        cf_mapped = np.zeros(len(movies), dtype=np.float64)
        mode_label = "Content-only (cold-start fallback)"
    else:
        cf_idx = int(cf["item_to_idx"][tmdb_id])
        cf_clipped = np.asarray(
            np.clip(get_row(cf["item_sim"], cf_idx), 0.0, None),
            dtype=np.float64,
        )
        cf_norm = minmax(cf_clipped)
        cf_mapped = np.zeros(len(movies), dtype=np.float64)
        for i, m_id in enumerate(cf["item_ids"]):
            cf_mapped[tmdb_to_content_idx[int(m_id)]] = cf_norm[i]
        w_cf = 1.0 - w_content
        final_scores = w_content * c_scores + w_cf * cf_mapped
        mode_label = "Hybrid (Content + Item-CF)"

    final_scores[c_idx] = -np.inf
    top_indices = np.argsort(final_scores)[::-1][:top_n]
    results = [
        build_movie_card(
            int(i),
            f"Hybrid score: {float(final_scores[int(i)]):.2f}",
            explain_movie_match(
                source_row,
                movies.iloc[int(i)],
                cf_contrib=float(cf_mapped[int(i)]),
                content_only=(cf is None or tmdb_id not in cf["item_to_idx"]),
            ),
            movies,
            poster_fetcher,
        )
        for i in top_indices
    ]
    return results, mode_label


def predict_user_cf_scores(u_idx: int, cf: dict[str, Any], k: int = 30) -> np.ndarray:
    sims = np.asarray(cf["user_sim"][u_idx], dtype=np.float64)
    top_neighbors = np.argsort(sims)[::-1][:k]
    top_neighbors = top_neighbors[sims[top_neighbors] > 0]
    if len(top_neighbors) == 0:
        return np.full(len(cf["item_ids"]), float(cf["user_means"][u_idx]), dtype=np.float64)

    w = sims[top_neighbors]
    num = w @ cf["R_centered"][top_neighbors].toarray()
    den = np.abs(w) @ cf["R_bin"][top_neighbors].toarray()
    raw_predictions = float(cf["user_means"][u_idx]) + np.divide(
        num, den, out=np.zeros_like(num), where=den > 0
    )
    return np.asarray(np.clip(raw_predictions, 0.5, 5.0), dtype=np.float64)


def predict_svd_scores(u_idx: int, cf: dict[str, Any]) -> np.ndarray:
    u_vec = np.asarray(cf["U"][u_idx], dtype=np.float64)
    sigma = np.asarray(cf["sigma"], dtype=np.float64)
    v_t = np.asarray(cf["Vt"], dtype=np.float64)
    raw_predictions = float(cf["user_means"][u_idx]) + (u_vec * sigma) @ v_t
    return np.asarray(np.clip(raw_predictions, 0.5, 5.0), dtype=np.float64)


def _content_affinity_for_rated_items(
    rated_indices: list[int],
    rated_scores: list[float],
    cf: dict[str, Any],
    content_sim: Any,
    tmdb_to_content_idx: dict[int, int],
    n_movies: int,
) -> np.ndarray:
    profile = np.zeros(n_movies, dtype=np.float64)
    for item_i, r_val in zip(rated_indices, rated_scores):
        c_i = tmdb_to_content_idx[int(cf["item_ids"][item_i])]
        profile += float(r_val) * get_row(content_sim, c_i)
    aligned = np.array(
        [profile[tmdb_to_content_idx[int(m_id)]] for m_id in cf["item_ids"]],
        dtype=np.float64,
    )
    return minmax(aligned)


def _top_user_genres(
    liked_item_indices: list[int],
    cf: dict[str, Any],
    movies: pd.DataFrame,
    tmdb_to_content_idx: dict[int, int],
) -> list[str]:
    counts: Counter[str] = Counter()
    for item_i in liked_item_indices:
        c_idx = tmdb_to_content_idx[int(cf["item_ids"][item_i])]
        for g in _as_list(movies.iloc[c_idx].get("genres")):
            counts[g] += 1
    return [g for g, _ in counts.most_common(5)]


def _rank_user_recommendations(
    algorithm: str,
    top_n: int,
    seen_mask: np.ndarray,
    ucf_scores: np.ndarray,
    svd_scores: np.ndarray,
    liked_indices: list[int],
    liked_ratings: list[float],
    movies: pd.DataFrame,
    content_sim: Any,
    cf: dict[str, Any],
    tmdb_to_content_idx: dict[int, int],
    poster_fetcher: Callable[[int], str | None] | None = None,
) -> list[dict[str, Any]]:
    top_genres = _top_user_genres(liked_indices, cf, movies, tmdb_to_content_idx)

    if algorithm == "User-based CF":
        scores = ucf_scores
        label_prefix = "Pred. rating"
    elif algorithm == "SVD":
        scores = svd_scores
        label_prefix = "SVD rating"
    else:
        content_norm = _content_affinity_for_rated_items(
            liked_indices,
            liked_ratings,
            cf,
            content_sim,
            tmdb_to_content_idx,
            len(movies),
        )
        scores = 0.5 * minmax(svd_scores) + 0.3 * minmax(ucf_scores) + 0.2 * content_norm
        label_prefix = "Hybrid score"

    masked_scores = np.asarray(np.where(seen_mask, -np.inf, scores), dtype=np.float64)
    top_indices = np.argsort(masked_scores)[::-1][:top_n]
    return [
        build_movie_card(
            tmdb_to_content_idx[int(cf["item_ids"][int(i)])],
            f"{label_prefix}: {float(masked_scores[int(i)]):.2f}",
            explain_user_match(
                movies.iloc[tmdb_to_content_idx[int(cf["item_ids"][int(i)])]],
                top_genres,
                algorithm,
            ),
            movies,
            poster_fetcher,
        )
        for i in top_indices
    ]


def recommend_existing_user(
    user_id: int,
    algorithm: str,
    top_n: int,
    movies: pd.DataFrame,
    content_sim: Any,
    cf: dict[str, Any],
    tmdb_to_content_idx: dict[int, int],
    poster_fetcher: Callable[[int], str | None] | None = None,
) -> list[dict[str, Any]]:
    if int(user_id) not in cf["user_to_idx"]:
        return []
    u_idx = int(cf["user_to_idx"][int(user_id)])
    seen = cf["R_bin"][u_idx].toarray().ravel() > 0
    user_row = cf["R"][u_idx].toarray().ravel()
    liked = np.where(user_row >= 4.0)[0]
    if len(liked) == 0:
        liked = np.where(user_row > 0)[0]
    liked_list = [int(x) for x in liked]

    ucf_scores = (
        predict_user_cf_scores(u_idx, cf)
        if algorithm in ("User-based CF", "Hybrid")
        else np.zeros(len(cf["item_ids"]), dtype=np.float64)
    )
    svd_scores = (
        predict_svd_scores(u_idx, cf)
        if algorithm in ("SVD", "Hybrid")
        else np.zeros(len(cf["item_ids"]), dtype=np.float64)
    )
    return _rank_user_recommendations(
        algorithm=algorithm,
        top_n=top_n,
        seen_mask=seen,
        ucf_scores=ucf_scores,
        svd_scores=svd_scores,
        liked_indices=liked_list,
        liked_ratings=[float(user_row[x]) for x in liked_list],
        movies=movies,
        content_sim=content_sim,
        cf=cf,
        tmdb_to_content_idx=tmdb_to_content_idx,
        poster_fetcher=poster_fetcher,
    )


def recommend_for_new_user(
    user_ratings_by_title: dict[str, float],
    algorithm: str,
    top_n: int,
    movies: pd.DataFrame,
    content_sim: Any,
    cf: dict[str, Any],
    tmdb_to_content_idx: dict[int, int],
    title_to_content_idx: dict[str, int],
    k: int = 30,
    min_common_items: int = 2,
    poster_fetcher: Callable[[int], str | None] | None = None,
) -> list[dict[str, Any]]:
    n_items = len(cf["item_ids"])
    v_raw = np.zeros(n_items, dtype=np.float64)
    v_bin = np.zeros(n_items, dtype=np.float64)
    matched_idx: list[int] = []
    matched_ratings: list[float] = []

    for title, rating in user_ratings_by_title.items():
        if title in title_to_content_idx:
            tmdb_id = int(movies.iloc[title_to_content_idx[title]]["movie_id"])
            if tmdb_id in cf["item_to_idx"]:
                idx = int(cf["item_to_idx"][tmdb_id])
                v_raw[idx] = float(rating)
                v_bin[idx] = 1.0
                matched_idx.append(idx)
                matched_ratings.append(float(rating))

    if not matched_idx:
        return []

    mean_r = float(np.mean(matched_ratings))
    v_centered = np.asarray(np.where(v_bin > 0, v_raw - mean_r, 0.0), dtype=np.float64)

    raw_sims = cosine_similarity(v_centered.reshape(1, -1), cf["R_centered"]).ravel()
    common = (cf["R_bin"] @ v_bin).ravel()
    sims = raw_sims * (common / (common + min_common_items))
    top_neighbors = np.argsort(sims)[::-1][:k]
    top_neighbors = top_neighbors[sims[top_neighbors] > 0]

    v_t = np.asarray(cf["Vt"], dtype=np.float64)
    sigma = np.asarray(cf["sigma"], dtype=np.float64)
    u_svd = (v_centered @ v_t.T) / sigma
    svd_scores = np.asarray(np.clip(mean_r + (u_svd * sigma) @ v_t, 0.5, 5.0), dtype=np.float64)

    if len(top_neighbors) == 0:
        ucf_scores = svd_scores
    else:
        w = sims[top_neighbors]
        num = w @ cf["R_centered"][top_neighbors].toarray()
        den = np.abs(w) @ cf["R_bin"][top_neighbors].toarray()
        ucf_raw = mean_r + np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        ucf_scores = np.asarray(np.clip(ucf_raw, 0.5, 5.0), dtype=np.float64)

    liked_pairs = [(i, r) for i, r in zip(matched_idx, matched_ratings) if r >= 3.5]
    if not liked_pairs:
        liked_pairs = list(zip(matched_idx, matched_ratings))

    return _rank_user_recommendations(
        algorithm=algorithm,
        top_n=top_n,
        seen_mask=v_bin > 0,
        ucf_scores=ucf_scores,
        svd_scores=svd_scores,
        liked_indices=[p[0] for p in liked_pairs],
        liked_ratings=[p[1] for p in liked_pairs],
        movies=movies,
        content_sim=content_sim,
        cf=cf,
        tmdb_to_content_idx=tmdb_to_content_idx,
        poster_fetcher=poster_fetcher,
    )
