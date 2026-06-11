# TODO - TMDB preprocessing pipeline

- [ ] Update `movie-recommender/preprocessing.py` to satisfy the exact preprocessing requirements (merge on title, tags column, multi-word joining, PorterStemmer).
- [ ] Ensure output dataframe is exactly `movies[['id','title','tags']]`.
- [ ] Ensure similarity matrix is computed from `tags` and cached to `models/similarity.pkl`.
- [ ] Ensure vectorizer is cached to `models/vectorizer.pkl`.
- [ ] Smoke test: run Streamlit app or import preprocessing to ensure caches build.

