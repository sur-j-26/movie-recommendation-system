"""app.py

Streamlit UI for the content-based Movie Recommendation System.

Features implemented:
- Attractive modern UI (CSS theme)
- Movie dropdown + Recommend button
- Loading spinner while generating recommendations
- Displays Top 5 recommendations
- TMDB poster fetching with API key (graceful fallback if missing)
- Responsive card/grid layout
- Error handling

TMDB posters:
- Configure TMDB_API_KEY via Streamlit secrets or environment variable.
  - Streamlit secrets: .streamlit/secrets.toml with TMDB_API_KEY
  - Env var: TMDB_API_KEY
- If TMDB_API_KEY is missing, recommendations still work and posters show a placeholder.

Dataset requirement:
- Place tmdb_5000_movies.csv and tmdb_5000_credits.csv in ./data
"""

from __future__ import annotations

import os
from pathlib import Path

import requests
import streamlit as st

import pandas as pd

from preprocessing import PreprocessConfig, preprocess_and_vectorize
from recommendation import recommend_similar_movies, recommend_similar_movies_filtered




PROJECT_DIR = Path(__file__).resolve().parent


def _apply_theme() -> None:
    st.markdown(
        """
        <style>
          :root{--bg:#0b1220;--card:rgba(17,26,46,.85);--muted:#8aa0c2;--text:#e7efff;--accent:#6ea8fe;--accent2:#9f7aea;}
          html, body {background: var(--bg); color: var(--text);}
          .stApp {
            background:
              radial-gradient(1200px 500px at 15% 10%, rgba(110,168,254,.25), transparent 60%),
              radial-gradient(1000px 500px at 85% 20%, rgba(159,122,234,.18), transparent 60%),
              var(--bg);
          }
          .brand {
            font-weight: 900;
            font-size: 28px;
            letter-spacing: .2px;
            margin-top: 6px;
            margin-bottom: 0px;
          }
          .muted {color: var(--muted)}
          .pill {
            display:inline-block;
            padding:6px 10px;
            border-radius:999px;
            background: rgba(110,168,254,.12);
            border: 1px solid rgba(110,168,254,.22);
            font-size: 12px;
            color: var(--text);
          }
          .card {
            background: var(--card);
            border: 1px solid rgba(110,168,254,.18);
            border-radius: 16px;
            padding: 14px;
            box-shadow: 0 10px 30px rgba(0,0,0,.18);
          }
          .card-title {font-weight: 800; margin: 10px 0 6px 0; line-height: 1.2;}
          .similarity {font-size: 12px;}
          .poster-placeholder {
            width: 100%;
            height: 220px;
            border-radius: 12px;
            background: linear-gradient(135deg, rgba(110,168,254,.18), rgba(159,122,234,.16));
            display:flex;
            align-items:center;
            justify-content:center;
            color: rgba(231,239,255,.9);
            text-align:center;
            padding: 10px;
            font-size: 12px;
            border: 1px dashed rgba(255,255,255,.14);
          }
          .poster {
            width: 100%;
            height: 220px;
            object-fit: cover;
            border-radius: 12px;
            background: #0a0f1f;
            border: 1px solid rgba(255,255,255,.06);
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_data():
    cfg = PreprocessConfig()
    df, _vectorizer, similarity = preprocess_and_vectorize(cfg)
    return df, similarity


def _get_tmdb_api_key() -> str | None:
    # Prefer Streamlit secrets.
    key = None
    try:
        key = st.secrets.get("TMDB_API_KEY")  # type: ignore[attr-defined]
    except Exception:
        key = None

    if key:
        return str(key).strip()

    env_key = os.environ.get("TMDB_API_KEY")
    if env_key:
        return env_key.strip()

    return None


@st.cache_data(show_spinner=False, max_entries=1024)
def tmdb_poster_url(tmdb_movie_id: int, *, size: str = "w300") -> str | None:
    """Fetch TMDB poster URL for a given movie id.

    Graceful degradation:
    - If TMDB_API_KEY is missing -> returns None (does not crash)
    - On network/API errors -> returns None
    """

    api_key = _get_tmdb_api_key()
    if not api_key:
        return None

    endpoint = f"https://api.themoviedb.org/3/movie/{tmdb_movie_id}"

    params = {"api_key": api_key, "language": "en-US"}

    try:
        resp = requests.get(endpoint, params=params, timeout=10)
        if resp.status_code != 200:
            return None

        payload = resp.json() if resp.content else {}
        poster_path = payload.get("poster_path")
        if not poster_path:
            return None

        return f"https://image.tmdb.org/t/p/{size}{poster_path}"
    except Exception:
        return None


def _render_poster(poster_url: str | None) -> None:
    # Only render the poster itself when a URL is available.
    if poster_url:
        st.image(poster_url, output_format="PNG", use_container_width=True)








def main() -> None:
    _apply_theme()

    st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬", layout="wide")

    posters_enabled = bool(_get_tmdb_api_key())


    st.markdown("<div class='brand'>🎬 Movie Recommendation System</div>", unsafe_allow_html=True)
    st.markdown("<div class='muted'>Content-based recommendations with optional TMDB poster support</div>", unsafe_allow_html=True)

    with st.spinner("Loading and preprocessing dataset (first run may take a while)..."):
        try:
            df, similarity = load_data()
        except FileNotFoundError as e:
            st.error(str(e))
            return
        except Exception as e:
            st.error(f"Failed to load dataset artifacts: {e}")
            return

    if df.empty:
        st.error("No movies found. Check your dataset files in ./data.")
        return

    # Sidebar filters
    st.sidebar.header("Filters")

    movie_category = st.sidebar.selectbox(
        "Industry",
        ["All Movies", "Hollywood", "Bollywood", "Tollywood", "Kollywood"],
        index=0,
    )

    genre_options = ["All", "Action", "Comedy", "Drama", "Thriller", "Romance", "Sci-Fi", "Horror"]
    selected_genres_ui = st.sidebar.multiselect(
        "Genres",
        genre_options[1:],
        default=[],
        help="Pick one or more genres. Leave empty for 'All'.",
    )

    # Dataset warning (Bollywood + Tollywood limited count)
    if "language" in df.columns:
        lang_codes = df["language"].astype(str).str.lower().fillna("")
        bolly_count = int(lang_codes.isin(["hi", "hindi"]).sum())
        tolly_count = int(lang_codes.isin(["te", "telugu"]).sum())
        if (bolly_count + tolly_count) < 50:
            st.sidebar.warning(
                "Dataset contains limited Bollywood/Tollywood titles. Use an extended TMDB dataset for better results."
            )

    # Restrict dropdown by category + genre selection
    def _apply_dropdown_filters(frame):
        # Category filter (language-based if available)
        if movie_category != "All Movies" and "language" in frame.columns:
            lc = frame["language"].astype(str).str.lower().fillna("")
            if movie_category == "Bollywood":
                mask = lc.isin(["hi", "hindi"])
            elif movie_category == "Tollywood":
                mask = lc.isin(["te", "telugu"])
            elif movie_category == "Kollywood":
                mask = lc.isin(["ta", "tamil"])
            elif movie_category == "Hollywood":
                indian = lc.isin(["hi", "hindi", "te", "telugu", "ta", "tamil"])
                mask = ~indian
            else:
                mask = pd.Series([True] * len(frame), index=frame.index)
            frame = frame[mask]

        # Genre filter (genres_list if available)
        if selected_genres_ui:
            if "genres_list" in frame.columns:
                genres_norm = [g.strip().lower() for g in selected_genres_ui]

                def row_has_genre(gl):
                    gl = gl if isinstance(gl, list) else []
                    gl_norm = {str(x).strip().lower() for x in gl if str(x).strip()}
                    return any(g in gl_norm for g in genres_norm)

                frame = frame[frame["genres_list"].apply(row_has_genre)]
            else:
                # Fallback best-effort: search in tags text
                tags = frame["tags"].astype(str).str.lower()
                genres_norm = [g.strip().lower() for g in selected_genres_ui]
                frame = frame[tags.apply(lambda t: any(g in t for g in genres_norm))]

        return frame

    df_filtered = _apply_dropdown_filters(df)
    movie_titles = df_filtered["title"].astype(str).tolist() if not df_filtered.empty else df["title"].astype(str).tolist()

    # Controls
    with st.form("movie_form", clear_on_submit=False):
        col1, col2, col3 = st.columns([3, 1.2, 1])
        with col1:
            selected_title = st.selectbox("Select a movie", movie_titles, index=0)
        with col2:
            st.markdown("<div class='pill'>Top 5</div>", unsafe_allow_html=True)
        with col3:
            recommend_clicked = st.form_submit_button("Recommend", type="primary", use_container_width=True)


    if not recommend_clicked:
        return

    # Recommendations
    try:
        with st.spinner("Generating recommendations..."):
            # Use filtered recommendation only when filters are actually applied.
            filters_applied = not (
                movie_category == "All Movies" and (not selected_genres_ui)
            )


            if filters_applied:
                recs = recommend_similar_movies_filtered(
                    df,
                    similarity,
                    selected_title,
                    top_n=5,
                    category=movie_category,
                    selected_genres=selected_genres_ui,
                )
            else:
                recs = recommend_similar_movies(
                    df,
                    similarity,
                    selected_title,
                    top_n=5,
                )

    except ValueError as e:
        st.error(str(e))
        return
    except Exception as e:
        st.error(f"Failed to generate recommendations: {e}")
        return

    st.markdown("<div class='pill' style='margin-top:14px'>Top 5 recommendations</div>", unsafe_allow_html=True)

    # Responsive grid: 3 columns
    cards_container = st.container()
    cols = cards_container.columns(3)

    for i, rec in enumerate(recs[:5]):
        c = cols[i % 3]
        with c:
            st.markdown("<div class='card'>", unsafe_allow_html=True)

            st.markdown(
                f"<div class='similarity muted'>Similarity: <b>{rec['similarity']:.4f}</b></div>",
                unsafe_allow_html=True,
            )

            if posters_enabled:
                poster_url = None
                movie_id = rec.get("id")
                if movie_id is not None:
                    poster_url = tmdb_poster_url(int(movie_id), size="w300")
                _render_poster(poster_url)


            st.markdown(f"<div class='card-title'>{rec['title']}</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()

