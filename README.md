# Movie Recommendation System

A content-based **Movie Recommendation System** built with **Streamlit**. Given a movie title, the app recommends the **Top 5** most similar movies using cosine similarity over vectorized “tags” (overview + genres + keywords + cast + director). Optionally, it can show **TMDB posters** when `TMDB_API_KEY` is configured.

---

## Project Overview
This project implements content-based filtering:
- Preprocesses the TMDB 5000 dataset.
- Builds a text feature representation (“tags”) for each movie.
- Uses `CountVectorizer` to vectorize tags.
- Computes a cosine similarity matrix between all movies.
- Recommends the most similar movies to a selected title.

The Streamlit UI makes it interactive and fast via caching of preprocessed artifacts.

---

## Features
- ✅ Movie title dropdown (search/select by title)
- ✅ “Recommend” button
- ✅ Top 5 recommendations with similarity scores
- ✅ Cosine similarity over vectorized movie tags
- ✅ Streamlit-based modern UI (responsive layout)
- ✅ Optional TMDB poster integration
- ✅ Graceful fallback when `TMDB_API_KEY` is missing (recommendations still work)

---

## Technologies Used
- **Python**
- **Pandas**
- **NumPy**
- **scikit-learn**
- **NLTK** (Porter stemming + stopwords)
- **Streamlit**
- **Requests** (TMDB poster fetching)
- **Joblib** (loading/saving cached artifacts)

---

## Project Structure
```text
Movie-Recommendation-System/
│
├── app.py
├── movies.pkl
├── similarity.pkl
├── preprocessing.py
├── recommendation.py
├── requirements.txt
├── README.md
├── tmdb_5000_movies.csv
├── tmdb_5000_credits.csv
└── assets/
```
> Note: cached artifacts are stored under `./models/` in this repo (e.g., `models/movies.pkl`, `models/similarity.pkl`).

---

## Installation Steps

### 1) Clone the repository
```bash
git clone <your-repo-url>
cd movie-recommender
```

### 2) Create and activate a virtual environment
**Windows (PowerShell):**
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3) Install dependencies
```bash
pip install -r requirements.txt
```

### 4) Add dataset files
Place these files into `./data`:
- `tmdb_5000_movies.csv`
- `tmdb_5000_credits.csv`

### 5) Run the app (preprocessing happens automatically)
On first run, the app builds and caches:
- `models/movies.pkl`
- `models/vectorizer.pkl`
- `models/similarity.pkl`

Then it starts Streamlit.
```bash
streamlit run app.py
```

### 6) (Optional) Enable TMDB posters
Create `.streamlit/secrets.toml`:
```toml
TMDB_API_KEY = "YOUR_TMDB_API_KEY"
```
Or set an environment variable:
```bash
set TMDB_API_KEY=YOUR_TMDB_API_KEY
```

If no TMDB key is provided, posters are replaced with a placeholder, and recommendations still work.

---

## How Recommendation Works

### 1) Data preprocessing
Implemented in `preprocessing.py`:
- Loads `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv`
- Merges on **movie title**
- Extracts:
  - Top 3 cast
  - Director
  - Genres
  - Keywords
- Builds a `tags` field:
  - `tags = overview + genres + keywords + cast + director`
- Normalizes `tags`:
  - lowercase
  - removes punctuation
  - removes English stopwords
  - applies Porter stemming

### 2) Vectorization
The system uses:
- `CountVectorizer(max_features=5000, stop_words='english')`

### 3) Similarity computation
- Computes cosine similarity between movie vectors
- Produces a similarity matrix used for fast lookup

### 4) Top 5 selection logic
Implemented in `recommendation.py` (used by `app.py`):
- Finds the selected movie’s index in the processed dataframe
- Sorts similarity scores descending
- Excludes the movie itself
- Returns the **Top 5** recommendations (movie id, title, similarity)

---

## Screenshots
> Add screenshots from your Streamlit app here.

- Screenshot 1: Movie selection and recommendation results

![App Screenshot 1](assets/screenshot1.png)

- Screenshot 2: Poster-enabled view (optional)

![App Screenshot 2](assets/screenshot2.png)

---

## Deployment Instructions

### Streamlit Cloud
1. Push your repository to GitHub.
2. Create a **new app** in [Streamlit Community Cloud](https://streamlit.io/cloud).
3. Set the entrypoint to:
   - `app.py`
4. Add secrets if you want posters:
   - `TMDB_API_KEY`

**Important notes:**
- Ensure `data/tmdb_5000_movies.csv` and `data/tmdb_5000_credits.csv` are included in the repo.
- Streamlit Cloud will run preprocessing on first start and cache artifacts under `models/`.

---

### Render
1. Create a new **Web Service** on Render.
2. Choose **Python** environment.
3. Set the start command:
   ```bash
   streamlit run app.py --server.port $PORT --server.enableCORS false
   ```
4. Ensure your Render project sets the correct build/run settings:
   - Build Command: leave blank (or set to nothing)
   - Start Command: the Streamlit command above

**Add environment variables (optional):**
- `TMDB_API_KEY`

**Files required at runtime:**
- `data/tmdb_5000_movies.csv`
- `data/tmdb_5000_credits.csv`

---

## Future Improvements
- Collaborative filtering
- Hybrid recommendations (content + collaborative)
- User accounts and saved recommendations
- Ratings integration / feedback loop

---

## Resume Description
Built a content-based Movie Recommendation System using Python, Pandas, NumPy, scikit-learn, and Streamlit that recommends similar movies using cosine similarity. Implemented TMDB poster support with graceful fallback when no API key is configured.

