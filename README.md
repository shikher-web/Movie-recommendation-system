# Movie Recommender System (TMDB 5000)

Content-based movie recommender built from `tmdb_5000_movies.xlsx` and `tmdb_5000_credits..xlsx` using TF-IDF + cosine similarity, with a Streamlit frontend.

## Features
- Content-based recommendations
- Search by movie title
- Genre/year/rating filters
- Movie details view
- Favorites
- Favorites persisted to disk (`artifacts/favorites.json`)
- Export recommendations (CSV)
- Statistics dashboard
- FastAPI endpoints for search/recommend/stats
- Runtime model profile switcher (default or merged)

## Project Structure
```text
recommender sys/
├── app.py
├── recommender/
│   ├── config.py
│   ├── data_processing.py
│   └── model.py
├── scripts/
│   ├── preprocess.py
│   ├── train.py
│   ├── benchmark.py
│   ├── health_check.py
│   └── bootstrap_artifacts.py
├── api.py
├── tests/
│   └── test_recommender.py
├── .streamlit/config.toml
├── .github/workflows/ci.yml
├── Procfile
├── runtime.txt
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── requirements.txt
└── README.md
```

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Quick Commands
```bash
make bootstrap
make test
make run
make api
make evaluate
make validate_expanded
```

## Data Preprocessing
```bash
python scripts/preprocess.py
```

This writes:
- `data/processed/movies_processed.csv`

## Expanded Database (TMDB 1950-2025)
```bash
python scripts/download_expanded_dataset.py
python scripts/preprocess.py --use-expanded
python scripts/train.py
```

This uses:
- Kaggle dataset: `ashrafkhetran/the-movies-database-tmdb-1950-2025`
- Local path: `data/raw/expanded/`

## Merge Default + Expanded
```bash
python scripts/preprocess.py --use-expanded --merge-default --output-file data/processed/movies_processed_merged.csv
python scripts/train.py --input-file data/processed/movies_processed_merged.csv --output-model artifacts/recommender_merged.pkl
```

## Train Recommender
```bash
python scripts/train.py
```

This writes:
- `artifacts/recommender.pkl`

## Run App
```bash
streamlit run app.py
```
Use sidebar `Model Profile` to switch between default and merged artifacts.

## Testing
```bash
pytest -q
```

## Benchmark
```bash
python scripts/benchmark.py
```

## Health Check
```bash
python scripts/health_check.py
```

## Bootstrap Artifacts
```bash
python scripts/bootstrap_artifacts.py
```

## Deployment
### Streamlit Cloud
1. Push this repository to GitHub.
2. In Streamlit Cloud, set app entrypoint to `app.py`.
3. Ensure data files are present in repo root:
   - `tmdb_5000_movies.xlsx`
   - `tmdb_5000_credits..xlsx`
4. Build artifacts once:
```bash
python scripts/bootstrap_artifacts.py
```
5. Run command:
```bash
streamlit run app.py
```

### PaaS (Procfile-based)
Use included `Procfile` and `runtime.txt`.

### Docker
```bash
docker compose up --build
```

## API Service
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

Endpoints:
- `GET /health`
- `GET /search?q=avatar&limit=10`
- `POST /recommend`
- `GET /stats`

Profile switch options:
- Query param: `?profile=default` or `?profile=merged`
- Env vars:
  - `RECOMMENDER_PROFILE=merged`
  - or explicit paths: `RECOMMENDER_MODEL_PATH`, `RECOMMENDER_DATA_PATH`

## Offline Evaluation
```bash
python scripts/evaluate.py
```
Outputs `artifacts/evaluation_report.json`.

## Expanded Dataset Validation
```bash
python scripts/validate_expanded_dataset.py
```
Use `--strict` to fail on low-quality datasets.
