import os
import pickle
from typing import Any
import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

import recommender as rec

st.set_page_config(
    page_title="Movie recommender",
    page_icon=":material/movie:",
    layout="wide",
)


@st.cache_resource
def load_content_data() -> tuple[pd.DataFrame, Any, dict[int, int], dict[str, int]]:
    with open("movie_dict.pkl", "rb") as f:
        movies = pd.DataFrame(pickle.load(f)).reset_index(drop=True)
    movies["movie_id"] = movies["movie_id"].astype(int)

    with open("similarity.pkl", "rb") as f:
        content_sim = pickle.load(f)

    tmdb_to_content_idx: dict[int, int] = {}
    for idx, mid in enumerate(movies["movie_id"]):
        mid_int = int(mid)
        if mid_int not in tmdb_to_content_idx:
            tmdb_to_content_idx[mid_int] = idx

    title_to_content_idx: dict[str, int] = {
        str(title): idx for idx, title in enumerate(movies["title"])
    }
    return movies, content_sim, tmdb_to_content_idx, title_to_content_idx


@st.cache_resource
def load_cf_data() -> dict[str, Any] | None:
    if not os.path.exists("cf_models.pkl"):
        return None
    with open("cf_models.pkl", "rb") as f:
        return pickle.load(f)


def _get_tmdb_api_key() -> str | None:
    try:
        secret_val = st.secrets.get("TMDB_API_KEY")
        return str(secret_val) if secret_val else None
    except (StreamlitSecretNotFoundError, FileNotFoundError, KeyError):
        return os.environ.get("TMDB_API_KEY")


@st.cache_data(ttl="1h", max_entries=500)
def fetch_poster(movie_id: int) -> str | None:
    api_key = _get_tmdb_api_key()
    if not api_key:
        return None
    try:
        resp = requests.get(
            f"https://api.themoviedb.org/3/movie/{movie_id}",
            params={"api_key": api_key, "language": "en-US"},
            timeout=5,
        )
        resp.raise_for_status()
        poster_path = resp.json().get("poster_path")
        if poster_path:
            return f"https://image.tmdb.org/t/p/w500/{str(poster_path).lstrip('/')}"
    except requests.RequestException:
        return None
    return None


def _format_movie_meta(item: dict[str, Any]) -> str:
    parts: list[str] = []
    if item.get("release_year"):
        parts.append(str(item["release_year"]))
    vote_avg = float(item.get("vote_average", 0.0))
    if vote_avg > 0:
        parts.append(f"★ {vote_avg:.1f}")
    genres = item.get("genres") or []
    if genres:
        parts.append(", ".join(str(g) for g in genres[:2]))
    return " · ".join(parts)


def render_movie_grid(items: list[dict[str, Any]]) -> None:
    if not items:
        st.warning("No recommendations available for this selection.", icon=":material/info:")
        return
    for start in range(0, len(items), 4):
        row_items = items[start : start + 4]
        cols = st.columns(4)
        for col, item in zip(cols, row_items):
            with col.container(border=True, height="stretch"):
                if item["poster"]:
                    st.image(item["poster"], width="stretch")
                else:
                    st.caption("Poster unavailable")
                st.markdown(f"**{item['title']}**")
                meta_line = _format_movie_meta(item)
                if meta_line:
                    st.caption(meta_line)
                if item.get("reason"):
                    st.caption(f":material/lightbulb: {item['reason']}")
                st.caption(item["subtitle"])
                if item.get("overview"):
                    with st.popover("Overview", icon=":material/description:"):
                        st.write(item["overview"])
                        if item.get("director"):
                            st.caption(f"Director: {item['director']}")
                        if item.get("cast"):
                            st.caption(f"Cast: {', '.join(item['cast'][:5])}")


def main() -> None:
    movies, content_sim, tmdb_to_content_idx, title_to_content_idx = load_content_data()
    cf = load_cf_data()

    st.title(":material/movie: Movie recommender")
    st.caption("Content-based, item-based CF, user-based CF, SVD, and hybrid recommendations")

    if cf is None:
        st.warning(
            "`cf_models.pkl` was not found in this folder. Copy `cf_models.pkl` from your Jupyter folder to enable Collaborative Filtering and Hybrid modes.",
            icon=":material/warning:",
        )

    available_modes = (
        ["Hybrid", "Content-based", "Item-based CF", "Personalized (User CF & SVD)"]
        if cf is not None
        else ["Content-based"]
    )
    mode = st.segmented_control(
        "Recommendation mode",
        available_modes,
        default=available_modes[0],
    )
    if mode is None:
        mode = available_modes[0]

    if mode in ("Hybrid", "Content-based", "Item-based CF"):
        col_movie, col_count = st.columns([3, 1], vertical_alignment="bottom")
        with col_movie:
            selected_movie = str(
                st.selectbox("Select a movie you like", movies["title"].values)
            )
        with col_count:
            top_n = st.segmented_control("Results", [4, 8], default=4)
            if top_n is None:
                top_n = 4

        src_idx = title_to_content_idx.get(selected_movie)
        if src_idx is not None:
            src_card = rec.build_movie_card(src_idx, "", "", movies)
            src_meta = _format_movie_meta(src_card)
            if src_card.get("director"):
                src_meta = f"{src_meta} · Dir: {src_card['director']}" if src_meta else f"Dir: {src_card['director']}"
            if src_meta:
                st.caption(src_meta)

        w_content = 0.5
        if mode == "Hybrid":
            w_content = float(
                st.slider(
                    "Content vs. collaborative balance (higher = more content-based)",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.5,
                    step=0.1,
                )
            )

        if st.button("Recommend", type="primary", icon=":material/auto_awesome:"):
            if mode == "Content-based":
                results = rec.recommend_content(
                    selected_movie,
                    top_n,
                    movies,
                    content_sim,
                    title_to_content_idx,
                    poster_fetcher=fetch_poster,
                )
                st.badge("Content-based (TF-IDF)", color="blue")
            elif mode == "Item-based CF" and cf is not None:
                results = rec.recommend_item_cf(
                    selected_movie,
                    top_n,
                    movies,
                    cf,
                    tmdb_to_content_idx,
                    title_to_content_idx,
                    poster_fetcher=fetch_poster,
                )
                if results:
                    st.badge("Item-based CF", color="green")
                else:
                    st.info(
                        f"'{selected_movie}' has no collaborative ratings yet. Try Hybrid or Content-based mode.",
                        icon=":material/info:",
                    )
            else:
                results, mode_label = rec.recommend_hybrid_movie(
                    selected_movie,
                    w_content,
                    top_n,
                    movies,
                    content_sim,
                    cf,
                    tmdb_to_content_idx,
                    title_to_content_idx,
                    poster_fetcher=fetch_poster,
                )
                badge_color = "green" if "Hybrid" in mode_label else "orange"
                st.badge(mode_label, color=badge_color)

            render_movie_grid(results)

    elif cf is not None:
        cf_titles: list[str] = [
            str(movies.iloc[tmdb_to_content_idx[int(mid)]]["title"])
            for mid in cf["item_ids"]
        ]
        cf_titles_sorted = sorted(cf_titles)

        col_src, col_algo, col_cnt = st.columns([2, 2, 1], vertical_alignment="bottom")
        with col_src:
            profile_source = st.segmented_control(
                "Profile source",
                ["Rate movies yourself", "Dataset user ID"],
                default="Rate movies yourself",
            )
            if profile_source is None:
                profile_source = "Rate movies yourself"
        with col_algo:
            algorithm = st.segmented_control(
                "Algorithm",
                ["Hybrid", "User-based CF", "SVD"],
                default="Hybrid",
            )
            if algorithm is None:
                algorithm = "Hybrid"
        with col_cnt:
            top_n = st.segmented_control("Results", [4, 8], default=4, key="pers_top_n")
            if top_n is None:
                top_n = 4

        if profile_source == "Rate movies yourself":
            defaults = ["The Dark Knight", "Inception", "Avatar", "Toy Story"]
            default_picks = [t for t in defaults if t in cf_titles_sorted]
            while len(default_picks) < 4 and len(cf_titles_sorted) > len(default_picks):
                candidate = cf_titles_sorted[len(default_picks)]
                if candidate not in default_picks:
                    default_picks.append(candidate)

            with st.form("rate_movies_form"):
                st.caption("Pick up to 4 movies you've seen and rate them (0.5 to 5.0):")
                user_ratings: dict[str, float] = {}
                for slot in range(4):
                    c_title, c_rate = st.columns([3, 2], vertical_alignment="center")
                    default_idx = (
                        cf_titles_sorted.index(default_picks[slot])
                        if slot < len(default_picks)
                        else slot
                    )
                    with c_title:
                        picked_title = str(
                            st.selectbox(
                                f"Movie {slot + 1}",
                                cf_titles_sorted,
                                index=default_idx,
                                key=f"pick_{slot}",
                            )
                        )
                    with c_rate:
                        picked_rating = float(
                            st.slider(
                                f"Rating {slot + 1}",
                                min_value=0.5,
                                max_value=5.0,
                                value=4.5 if slot < 2 else 3.5,
                                step=0.5,
                                key=f"rate_{slot}",
                            )
                        )
                    user_ratings[picked_title] = picked_rating

                submitted = st.form_submit_button(
                    "Get personalized recommendations",
                    type="primary",
                    icon=":material/recommend:",
                )

            if submitted:
                results = rec.recommend_for_new_user(
                    user_ratings,
                    algorithm,
                    top_n,
                    movies,
                    content_sim,
                    cf,
                    tmdb_to_content_idx,
                    title_to_content_idx,
                    poster_fetcher=fetch_poster,
                )
                st.badge(f"Live profile · {algorithm}", color="violet")
                render_movie_grid(results)

        else:
            selected_user = int(st.selectbox("Select dataset user ID", cf["user_ids"]))
            u_idx = int(cf["user_to_idx"][selected_user])
            u_row = cf["R"][u_idx].toarray().ravel()
            rated_indices = np.where(u_row > 0)[0]
            top_rated = rated_indices[np.argsort(u_row[rated_indices])[::-1][:8]]

            exp = st.expander(
                f"User {selected_user}'s top rated movies ({len(rated_indices)} total)",
                icon=":material/history:",
                on_change="rerun",
            )
            if exp.open:
                with exp:
                    history_df = pd.DataFrame([
                        {
                            "Title": str(
                                movies.iloc[tmdb_to_content_idx[int(cf["item_ids"][int(i)])]]["title"]
                            ),
                            "Rating": float(u_row[i]),
                        }
                        for i in top_rated
                    ])
                    st.dataframe(history_df, hide_index=True, width="stretch")

            if st.button("Recommend for user", type="primary", icon=":material/person:"):
                results = rec.recommend_existing_user(
                    selected_user,
                    algorithm,
                    top_n,
                    movies,
                    content_sim,
                    cf,
                    tmdb_to_content_idx,
                    poster_fetcher=fetch_poster,
                )
                st.badge(f"User {selected_user} · {algorithm}", color="violet")
                render_movie_grid(results)


if __name__ == "__main__":
    main()
