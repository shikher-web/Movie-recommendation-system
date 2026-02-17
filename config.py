from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = BASE_DIR
EXPANDED_RAW_DATA_DIR = BASE_DIR / "data" / "raw" / "expanded"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

MOVIES_FILE = RAW_DATA_DIR / "tmdb_5000_movies.xlsx"
CREDITS_FILE = RAW_DATA_DIR / "tmdb_5000_credits..xlsx"

PROCESSED_DATA_FILE = PROCESSED_DATA_DIR / "movies_processed.csv"
MERGED_PROCESSED_DATA_FILE = PROCESSED_DATA_DIR / "movies_processed_merged.csv"
MODEL_FILE = ARTIFACTS_DIR / "recommender.pkl"
MERGED_MODEL_FILE = ARTIFACTS_DIR / "recommender_merged.pkl"
FAVORITES_FILE = ARTIFACTS_DIR / "favorites.json"
