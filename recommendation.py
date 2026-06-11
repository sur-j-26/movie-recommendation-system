"""recommendation.py

Recommendation logic for the content-based movie recommender.

Implements the required `recommend(movie_name)` function that loads cached
artifacts (movies.pkl and similarity.pkl) and returns top-5 similar titles.

Also keeps `recommend_similar_movies` used by the Streamlit app.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Optional

import joblib
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
MOVIES_PKL = MODELS_DIR / "movies.pkl"
SIMILARITY_PKL = MODELS_DIR / "similarity.pkl"


@dataclass
class RecommendationResult:
    movie_id: int
    title: str
    similarity: float


def _load_artifacts() -> tuple[pd.DataFrame, np.ndarray]:
    """Load cached movies and similarity matrix."""

    if not MOVIES_PKL.exists() or not SIMILARITY_PKL.exists():
        raise FileNotFoundError(
            "Missing cached artifacts. Run preprocessing first via the Streamlit app, "
            f"for create {MOVIES_PKL.name} and {SIMILARITY_PKL.name} in {MODELS_DIR}."
        )

    movies = joblib.load(MOVIES_PKL)
    similarity = joblib.load(SIMILARITY_PKL)
    return movies, similarity


def recommend(movie_name: str) -> List[str]:
    """Return exactly 5 movie titles similar to the given title.

    Notes/requirements handled:
    - Defensive checks for missing titles/malformed cached data.
    - Excludes the selected movie itself.
    - Returns exactly 5 titles (or fewer if the cached dataset itself is too small).

    Compatibility:
    - models/movies.pkl must be a DataFrame with columns: ['id','title','tags']
    - models/similarity.pkl must be a square matrix aligned with movies rows.
    """

    movies, similarity = _load_artifacts()

    if not isinstance(movies, pd.DataFrame) or movies.empty:
        raise ValueError("Cached movies dataframe is empty or invalid.")

    required_cols = {"id", "title", "tags"}
    if not required_cols.issubset(set(movies.columns)):
        missing = sorted(required_cols - set(movies.columns))
        raise ValueError(f"Cached movies missing required columns: {missing}")

    if similarity is None or not hasattr(similarity, "shape"):
        raise ValueError("Cached similarity matrix is missing or invalid.")

    if similarity.shape[0] < 1 or similarity.shape[0] != similarity.shape[1]:
        raise ValueError("Cached similarity matrix must be square and non-empty.")

    if len(movies) != similarity.shape[0]:
        # Strong signal that indices won't align with rows.
        raise ValueError(
            "Cached artifacts mismatch: len(movies) must match similarity.shape[0]. "
            f"Got len(movies)={len(movies)} similarity.shape={similarity.shape}."
        )

    if not movie_name or not str(movie_name).strip():
        raise ValueError("Movie title must be a non-empty string.")

    title_query = str(movie_name).lower().strip()
    df_titles = movies["title"].astype(str)

    matches = movies[df_titles.str.lower() == title_query]
    if matches.empty:
        raise ValueError(f"Movie title not found: {movie_name}")

    # Find scalar scalar movie_id using the requested pattern.
    selected_rows = movies[movies["title"].astype(str).str.lower() == title_query]
    if selected_rows.empty:
        raise ValueError(f"Movie title not found: {movie_name}")

    id_col_idxs = [i for i, c in enumerate(selected_rows.columns) if str(c) == "id"]
    if not id_col_idxs:
        raise ValueError("Cached movies dataframe missing column 'id'.")

    movie_id = selected_rows.iloc[0, id_col_idxs[0]]
    movie_id = int(movie_id)

    # Similarity matrix is aligned to row order.
    movie_row_pos = int(movies.index.get_indexer(selected_rows.index[:1])[0])

    sim_scores = list(enumerate(similarity[movie_row_pos]))

    sim_scores.sort(key=lambda x: float(x[1]), reverse=True)

    out: List[str] = []
    for idx, _score in sim_scores:
        if idx == movie_row_pos:
            continue
        out.append(str(movies.iloc[idx]["title"]))
        if len(out) >= 5:
            break

    if len(out) > 5:
        out = out[:5]

    return out


def recommend_similar_movies(
    df: pd.DataFrame,
    similarity_matrix: np.ndarray,
    movie_title: str,
    *,
    top_n: int = 10,
    fuzzy: bool = True,
) -> List[Dict]:
    """Streamlit-compatible helper.

    If `fuzzy` is True and exact match fails, choose closest title by substring.
    """

    df_titles = df["title"].astype(str)

    # Attempt exact match
    matches = df[df_titles.str.lower() == movie_title.lower()]
    if matches.empty and fuzzy:
        # Fallback 1: substring match
        s = movie_title.strip().lower()
        partial = df[df_titles.str.lower().str.contains(s, na=False)]
        if not partial.empty:
            matches = partial.head(1)
        else:
            # Fallback 2: choose first with common words
            query_words = set(s.split())
            scores = []
            for idx, t in df_titles.items():
                t_words = set(str(t).lower().split())
                inter = len(query_words & t_words)
                scores.append((inter, idx))
            scores.sort(reverse=True)
            if scores:
                best_idx = scores[0][1]
                matches = df.loc[[best_idx]]

    if matches.empty:
        raise ValueError(f"Movie title not found: {movie_title}")

    movie_idx = matches.index[0]

    sim_scores = list(enumerate(similarity_matrix[movie_idx]))
    sim_scores.sort(key=lambda x: x[1], reverse=True)

    recommendations = []
    for idx, score in sim_scores:
        if idx == movie_idx:
            continue
        id_val = df.loc[idx, "id"]
        if isinstance(id_val, pd.Series):
            id_val = id_val.iloc[0]
        recommendations.append(
            {
                "id": int(id_val),
                "title": str(df.loc[idx, "title"]),
                "similarity": float(score),
            }
        )

        if len(recommendations) >= top_n:
            break

    return recommendations


def _industry_allowed_mask(
    df: pd.DataFrame,
    category: str,
) -> pd.Series:
    """Return boolean mask of df rows that match industry/category.

    Uses df['language'] + fallbacks when missing.
    """

    category = (category or "All Movies").strip()

    if category == "All Movies":
        return pd.Series([True] * len(df), index=df.index)

    # Fallbacks when metadata missing
    if "language" not in df.columns:
        # No metadata: treat everything as Hollywood.
        return pd.Series([category == "Hollywood"] * len(df), index=df.index)

    lang_series = df["language"]

    # Normalize language to string codes
    lang_codes = lang_series.astype(str).str.lower().fillna("")

    # Indian language codes (best-effort based on TMDB original_language)
    if category == "Bollywood":
        return lang_codes.isin(["hi", "hindi"])
    if category == "Tollywood":
        return lang_codes.isin(["te", "telugu"])
    if category == "Kollywood":
        return lang_codes.isin(["ta", "tamil"])
    if category == "Hollywood":
        indian = lang_codes.isin(["hi", "hindi", "te", "telugu", "ta", "tamil"])
        return ~indian

    # Unknown category => no filtering
    return pd.Series([True] * len(df), index=df.index)


def _genre_allowed_mask(
    df: pd.DataFrame,
    selected_genres: List[str],
) -> pd.Series:
    """Return boolean mask of df rows matching any selected genres.

    Uses df['genres_list'] when available; otherwise falls back to tag text.
    """

    if not selected_genres or (len(selected_genres) == 1 and selected_genres[0] == "All"):
        return pd.Series([True] * len(df), index=df.index)

    # Normalize to lower-case genre tokens
    genres_norm = [g.strip().lower() for g in selected_genres if g and g.strip()]
    if not genres_norm:
        return pd.Series([True] * len(df), index=df.index)

    if "genres_list" in df.columns:
        def row_has_genre(gen_list) -> bool:
            try:
                gl = gen_list if isinstance(gen_list, list) else []
                gl_norm = {str(x).strip().lower() for x in gl if str(x).strip()}
                return any(g in gl_norm for g in genres_norm)
            except Exception:
                return False

        return df["genres_list"].apply(row_has_genre)

    # Fallback: match in tags (tags are stemmed during preprocessing, so this is best-effort)
    if "tags" in df.columns:
        tags = df["tags"].astype(str).str.lower()
        # Because tags may be stemmed, do simple substring match on raw genre words.
        def tag_has(tag_text: str) -> bool:
            return any(g in tag_text for g in genres_norm)

        return tags.apply(tag_has)

    # No metadata => cannot filter by genre
    return pd.Series([True] * len(df), index=df.index)


def recommend_similar_movies_filtered(
    df: pd.DataFrame,
    similarity_matrix: np.ndarray,
    movie_title: str,
    *,
    top_n: int = 10,
    category: str = "All Movies",
    selected_genres: Optional[List[str]] = None,
    fuzzy: bool = True,
) -> List[Dict]:
    """Filtered recommendation.

    - If category == 'All Movies' and selected_genres is empty/'All', behaves like recommend_similar_movies.
    - Otherwise only candidates within the category+genre mask are considered.
    """

    selected_genres = selected_genres or []

    category = category or "All Movies"

    is_filtering = not (category == "All Movies" and (not selected_genres or selected_genres == ["All"]))
    if not is_filtering:
        return recommend_similar_movies(
            df,
            similarity_matrix,
            movie_title,
            top_n=top_n,
            fuzzy=fuzzy,
        )

    if "title" not in df.columns:
        raise ValueError("df must contain 'title' column")

    # Find selected movie indices (same fuzzy/exact logic as unfiltered)
    df_titles = df["title"].astype(str)
    matches = df[df_titles.str.lower() == movie_title.lower()]

    if matches.empty and fuzzy:
        s = movie_title.strip().lower()
        partial = df[df_titles.str.lower().str.contains(s, na=False)]
        if not partial.empty:
            matches = partial.head(1)
        else:
            query_words = set(s.split())
            scores = []
            for idx, t in df_titles.items():
                t_words = set(str(t).lower().split())
                inter = len(query_words & t_words)
                scores.append((inter, idx))
            scores.sort(reverse=True)
            if scores:
                best_idx = scores[0][1]
                matches = df.loc[[best_idx]]

    if matches.empty:
        raise ValueError(f"Movie title not found: {movie_title}")

    movie_idx = matches.index[0]

    allowed_mask = _industry_allowed_mask(df, category)
    genre_mask = _genre_allowed_mask(df, selected_genres)
    allowed_mask = allowed_mask & genre_mask

    if not bool(allowed_mask.loc[movie_idx]):
        raise ValueError("Selected movie does not match current filters. Choose a different movie.")

    # Candidate indices
    allowed_indices = np.array(df.index[allowed_mask.values])

    # Similarity scores for selected movie
    sim_row = similarity_matrix[movie_idx]

    # Pair (idx, score) only for allowed
    sim_scores = [(int(i), float(sim_row[i])) for i in allowed_indices]
    sim_scores.sort(key=lambda x: x[1], reverse=True)

    recommendations: List[Dict] = []
    for idx, score in sim_scores:
        if idx == movie_idx:
            continue

        id_val = df.loc[idx, "id"]
        if isinstance(id_val, pd.Series):
            id_val = id_val.iloc[0]

        recommendations.append(
            {
                "id": int(id_val),
                "title": str(df.loc[idx, "title"]),
                "similarity": float(score),
            }
        )

        if len(recommendations) >= top_n:
            break

    return recommendations

