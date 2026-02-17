import ast
import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from recommender.config import MERGED_MODEL_FILE, MERGED_PROCESSED_DATA_FILE, MODEL_FILE, PROCESSED_DATA_FILE
from recommender.model import MovieRecommender


class RecommendRequest(BaseModel):
    title: str
    top_n: int = 10
    genre: str | None = None
    min_year: int | None = None
    min_rating: float | None = None


app = FastAPI(title="Movie Recommender API", version="1.0.0")


def _resolve_profile(profile: str | None) -> tuple[Path, Path]:
    env_model = os.getenv("RECOMMENDER_MODEL_PATH", "").strip()
    env_data = os.getenv("RECOMMENDER_DATA_PATH", "").strip()
    if env_model and env_data:
        return Path(env_model), Path(env_data)

    p = (profile or os.getenv("RECOMMENDER_PROFILE", "default")).strip().lower()
    if p == "merged":
        return MERGED_MODEL_FILE, MERGED_PROCESSED_DATA_FILE
    return MODEL_FILE, PROCESSED_DATA_FILE


def _load_movies(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    df["genres_list"] = df["genres_list"].fillna("[]").apply(ast.literal_eval)
    return df


def _load_model(model_path: Path) -> MovieRecommender:
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact missing: {model_path}")
    return MovieRecommender.load(model_path)


@app.get("/health")
def health(profile: str | None = Query(default=None, description="default or merged")) -> dict:
    model_path, data_path = _resolve_profile(profile)
    if not data_path.exists() or not model_path.exists():
        raise HTTPException(status_code=503, detail="Artifacts not ready")
    return {"status": "ok", "profile": (profile or "default"), "model": str(model_path), "data": str(data_path)}


@app.get("/search")
def search(q: str = Query(..., min_length=1), limit: int = 10, profile: str | None = Query(default=None)) -> dict:
    model_path, _ = _resolve_profile(profile)
    model = _load_model(model_path)
    return {"results": model.search(q, limit=limit)}


@app.post("/recommend")
def recommend(req: RecommendRequest, profile: str | None = Query(default=None)) -> dict:
    try:
        model_path, _ = _resolve_profile(profile)
        model = _load_model(model_path)
        recs = model.recommend(
            title=req.title,
            top_n=req.top_n,
            genre=req.genre,
            min_year=req.min_year,
            min_rating=req.min_rating,
        )
        cols = ["title", "release_year", "vote_average", "similarity_score", "score", "genres_text", "overview"]
        cols = [c for c in cols if c in recs.columns]
        return {"results": recs[cols].to_dict(orient="records")}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/stats")
def stats(profile: str | None = Query(default=None)) -> dict:
    model_path, data_path = _resolve_profile(profile)
    model = _load_model(model_path)
    movies = _load_movies(data_path)
    s = model.stats()
    s["profile"] = profile or "default"
    s["rows"] = int(len(movies))
    return s
