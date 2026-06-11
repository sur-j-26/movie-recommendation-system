"""preprocessing.py

Complete TMDB-5000 preprocessing pipeline for a content-based movie recommender.

Implements the required steps:
1) Load tmdb_5000_movies.csv and tmdb_5000_credits.csv
2) Merge on movie title
3) Keep only required columns
4) Remove null values
5) Extract: top 3 cast, director, genre names, keyword names
6) Remove spaces inside multi-word names
7) Build tags = overview + genres + keywords + cast + director
8) Lowercase tags
9) Porter stemming
10) Output dataframe schema: movies[['id','title','tags']]
11) Cache/save processed dataframe and artifacts for recommendation/app

Downstream compatibility:
- recommendation.py expects df columns: ['id','title', ...]
- app.py uses preprocess_and_vectorize(cfg) and then df['title'] and rec ids from df['id']

Caching:
- models/movies.pkl
- models/vectorizer.pkl
- models/similarity.pkl
"""

from __future__ import annotations

import ast
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Any

import joblib
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "data"
MODELS_DIR = Path(__file__).resolve().parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class PreprocessConfig:
    movies_csv: Path = DATA_DIR / "tmdb_5000_movies.csv"
    credits_csv: Path = DATA_DIR / "tmdb_5000_credits.csv"

    cache_processed_df: Path = MODELS_DIR / "movies.pkl"
    cache_vectorizer: Path = MODELS_DIR / "vectorizer.pkl"
    cache_similarity: Path = MODELS_DIR / "similarity.pkl"

    # Extraction heuristics
    top_cast: int = 3

    # Vectorization params (tuned for performance)
    max_features: int = 20000
    min_df: int = 2


def _require_exists(path: Path, *, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing required dataset file for {label}: {path}. "
            f"Place the TMDB 5000 CSVs into: {DATA_DIR}"
        )


def _safe_literal_eval(x: Any) -> list:
    """Parse stringified list-of-dicts columns safely."""
    if pd.isna(x):
        return []
    if isinstance(x, list):
        return x
    if isinstance(x, str):
        try:
            val = ast.literal_eval(x)
            return val if isinstance(val, list) else []
        except (ValueError, SyntaxError):
            return []
    return []


def _extract_name_list(items: list, *, key: str) -> list[str]:
    """Extract [item[key]] from a list of dicts."""
    out: list[str] = []
    for item in items:
        if isinstance(item, dict):
            name = item.get(key)
            if name:
                out.append(str(name))
    return out


def _remove_spaces_in_name(name: str) -> str:
    """Remove spaces in multi-word names.

    Example: "Sam Worthington" -> "SamWorthington"
    """
    name = re.sub(r"\s+", " ", name.strip())
    return name.replace(" ", "")


def _join_names(names: Iterable[str]) -> str:
    """Join extracted names into a single space-separated token string.

    Each name is space-stripped as per the requirement.
    """
    cleaned = [_remove_spaces_in_name(str(n)) for n in names if str(n).strip()]
    return " ".join(cleaned)


def maybe_download_nltk_resources() -> None:
    """Download NLTK resources if missing."""
    import nltk

    # stopwords used during normalization
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)


def build_processed_movies_df(cfg: PreprocessConfig) -> pd.DataFrame:
    """Load, merge, extract features, and build the final movies dataframe with tags."""

    _require_exists(cfg.movies_csv, label="tmdb_5000_movies.csv")
    _require_exists(cfg.credits_csv, label="tmdb_5000_credits.csv")

    movies = pd.read_csv(cfg.movies_csv)
    credits = pd.read_csv(cfg.credits_csv)

    # Merge ON title (as required). Also align id:
    # We will rename the credits.movie_id -> id after merge.
    required_movies_cols = {"title", "overview", "genres", "keywords"}
    required_credits_cols = {"title", "movie_id", "cast", "crew"}
    missing_movies = required_movies_cols - set(movies.columns)
    missing_credits = required_credits_cols - set(credits.columns)

    if missing_movies:
        raise KeyError(f"tmdb_5000_movies.csv missing columns: {sorted(missing_movies)}")
    if missing_credits:
        raise KeyError(f"tmdb_5000_credits.csv missing columns: {sorted(missing_credits)}")

    merged = movies.merge(
        credits,
        on="title",
        how="inner",
        suffixes=("", "_credits"),
    )

    # Keep only required columns, and rename movie_id -> id
    if "movie_id" not in merged.columns:
        raise KeyError("After merge, expected credits column 'movie_id' to exist")

    merged = merged.rename(columns={"movie_id": "id"})

    keep_cols = ["id", "title", "overview", "genres", "keywords", "cast", "crew"]
    merged = merged[keep_cols].copy()

    # Remove null values
    merged = merged.dropna(subset=keep_cols).reset_index(drop=True)

    # Parse JSON-like columns
    merged["genres"] = merged["genres"].apply(_safe_literal_eval)
    merged["keywords"] = merged["keywords"].apply(_safe_literal_eval)
    merged["cast"] = merged["cast"].apply(_safe_literal_eval)
    merged["crew"] = merged["crew"].apply(_safe_literal_eval)

    # Extract genre/keyword names
    merged["genre_names"] = merged["genres"].apply(lambda items: _extract_name_list(items, key="name"))
    merged["keyword_names"] = merged["keywords"].apply(lambda items: _extract_name_list(items, key="name"))

    # Extract top 3 cast members
    def top_cast(items: list) -> list[str]:
        names = _extract_name_list(items, key="name")
        return names[: cfg.top_cast]

    merged["cast_names"] = merged["cast"].apply(top_cast)

    # Extract director name from crew
    def director_name(items: list) -> list[str]:
        for d in items:
            if isinstance(d, dict) and d.get("job") == "Director" and d.get("name"):
                return [str(d["name"])]
        return []

    merged["director_names"] = merged["crew"].apply(director_name)

    # Build tags: overview + genres + keywords + cast + director
    merged["overview"] = merged["overview"].astype(str)

    genres_str = merged["genre_names"].apply(lambda x: _join_names(x))
    keywords_str = merged["keyword_names"].apply(lambda x: _join_names(x))
    cast_str = merged["cast_names"].apply(lambda x: _join_names(x))
    director_str = merged["director_names"].apply(lambda x: _join_names(x))

    merged["tags"] = (
        merged["overview"].astype(str).fillna("")
        + " "
        + genres_str
        + " "
        + keywords_str
        + " "
        + cast_str
        + " "
        + director_str
    ).str.strip()

    # Lowercase tags
    merged["tags"] = merged["tags"].str.lower()

    # Language metadata (preserve if present)
    # TMDB 5000 movies dataset commonly has: original_language (e.g., 'en', 'hi', 'ta', 'te')
    if "original_language" in merged.columns:
        merged["language"] = merged["original_language"]
    else:
        # Backward-compatible fallback: keep column but null/unknown
        merged["language"] = None

    # Genres list metadata (preserve original genre names)
    merged["genres_list"] = merged["genre_names"].apply(lambda x: list(x) if isinstance(x, list) else [])

    # Final schema requirement (keep original columns for compatibility)
    movies_out = merged[["id", "title", "tags", "language", "genres_list"]].copy()

    # Ensure no nulls in final schema for required columns.
    movies_out = movies_out.dropna(subset=["id", "title", "tags"]).reset_index(drop=True)

    return movies_out



def normalize_and_stem_tags(df: pd.DataFrame) -> pd.DataFrame:
    """Apply Porter stemming to tags, after token normalization."""

    maybe_download_nltk_resources()

    stop_words = set(stopwords.words("english"))
    stemmer = PorterStemmer()

    def normalize(text: str) -> str:
        # keep alphanumerics and spaces
        text = re.sub(r"[^a-z0-9\s]", " ", str(text).lower())
        tokens = [t for t in text.split() if t and t not in stop_words]
        stemmed = [stemmer.stem(t) for t in tokens]
        return " ".join(stemmed)

    out = df.copy()
    out["tags"] = out["tags"].apply(normalize)
    return out


def preprocess_and_vectorize(cfg: PreprocessConfig):
    """Main entry point used by app.py.

    Returns:
        (movies_df, vectorizer, similarity_matrix)

    Notes:
        - This function is cached by Streamlit in app.py.
        - For filter UI, `movies_df` may include extra metadata columns
          like `language` and `genres_list`.
    """


    # Load cached artifacts if available
    if cfg.cache_processed_df.exists() and cfg.cache_vectorizer.exists() and cfg.cache_similarity.exists():
        movies = joblib.load(cfg.cache_processed_df)
        vectorizer = joblib.load(cfg.cache_vectorizer)
        similarity = joblib.load(cfg.cache_similarity)
        return movies, vectorizer, similarity

    movies = build_processed_movies_df(cfg)
    movies = normalize_and_stem_tags(movies)

    # Vectorize from tags using the required configuration
    vectorizer = CountVectorizer(
        max_features=5000,
        stop_words="english",
    )

    vectors = vectorizer.fit_transform(movies["tags"].values)
    similarity = cosine_similarity(vectors)

    # Cache artifacts (required)
    joblib.dump(movies, cfg.cache_processed_df)  # models/movies.pkl
    joblib.dump(similarity, cfg.cache_similarity)  # models/similarity.pkl

    # Cache the fitted vectorizer as well (optional but useful for future extensions)
    joblib.dump(vectorizer, cfg.cache_vectorizer)

    return movies, vectorizer, similarity


if __name__ == "__main__":
    print("Starting preprocessing...")

    cfg = PreprocessConfig()
    movies, vectorizer, similarity = preprocess_and_vectorize(cfg)

    print(f"Movies processed: {len(movies)}")
    print(f"Similarity matrix shape: {similarity.shape}")

    print(f"Saved: {cfg.cache_processed_df}")
    print(f"Saved: {cfg.cache_vectorizer}")
    print(f"Saved: {cfg.cache_similarity}")

    print("Preprocessing completed successfully!")

