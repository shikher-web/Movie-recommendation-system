# Changelog

## 1.0.0 - 2026-02-17
- Created complete recommender project structure
- Added preprocessing pipeline for TMDB Excel files
- Implemented TF-IDF + cosine-similarity recommender engine
- Added Streamlit UI with recommendations, favorites, export, and stats
- Added unit tests
- Added README and project documentation
- Added weighted metadata tags and hybrid ranking score
- Added benchmark and health check scripts
- Added CI workflow and deployment configs (`Procfile`, `runtime.txt`, `.streamlit/config.toml`)
- Added Docker deployment (`Dockerfile`, `docker-compose.yml`)
- Added Makefile automation targets
- Expanded unit tests for search and filter behavior
- Added persistent favorites storage in `artifacts/favorites.json`
- Enhanced health check with processed-data schema validation
- Added FastAPI service (`api.py`) with health/search/recommend/stats endpoints
- Added offline evaluation script and report output (`scripts/evaluate.py`)
- Added support for expanded Kaggle TMDB dataset download and preprocessing
- Added merge workflow and custom input/output paths for preprocess/train scripts
- Added runtime model profile switching in Streamlit app and API
- Added expanded-dataset quality validator script
- Expanded evaluation metrics (coverage, novelty proxy, popularity)
- Strengthened CI with merged pipeline and compile checks
