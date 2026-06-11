# TODO - Filtering support implementation

- [ ] Step 1: Update `preprocessing.py`
  - [ ] Extract and preserve `language` metadata (with fallback if column missing)
  - [ ] Extract and preserve structured `genres_list`
  - [ ] Keep `tags` generation unchanged
  - [ ] Ensure backward compatibility when loading older `movies.pkl`

- [ ] Step 2: Update `recommendation.py`
  - [ ] Add filtered recommendation function supporting:
    - [ ] Industry/category filtering (All/Hollywood/Bollywood/Tollywood/Kollywood)
    - [ ] Genre filtering (Action/Comedy/...)
  - [ ] Ensure existing `recommend_similar_movies` remains unchanged
  - [ ] Ensure fallback behavior when metadata columns are absent

- [ ] Step 3: Update `app.py`
  - [ ] Add sidebar filters (category + genres)
  - [ ] Restrict movie dropdown based on filters
  - [ ] Use filtered recommendation only when filters are applied
  - [ ] Show warning when (Bollywood + Tollywood) count < 50

- [ ] Step 4: Rebuild artifacts + verify
  - [ ] Run preprocessing via app (ensure artifacts rebuild if schema changes)
  - [ ] Run `streamlit run app.py` and confirm UI works


