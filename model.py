import pickle
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


@dataclass
class RecommenderArtifacts:
    movies: pd.DataFrame
    tfidf_matrix: any
    similarity: any
    vectorizer: TfidfVectorizer


class MovieRecommender:
    def __init__(self, artifacts: RecommenderArtifacts):
        self.movies = artifacts.movies.reset_index(drop=True)
        self.tfidf_matrix = artifacts.tfidf_matrix
        self.similarity = artifacts.similarity
        self.vectorizer = artifacts.vectorizer
        self.title_to_index = pd.Series(self.movies.index, index=self.movies["title"].str.lower()).groupby(level=0).first()

    @classmethod
    def train(cls, movies_df: pd.DataFrame, max_features: int = 7000) -> "MovieRecommender":
        vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform(movies_df["tags"].fillna(""))
        similarity = linear_kernel(tfidf_matrix, tfidf_matrix)
        artifacts = RecommenderArtifacts(
            movies=movies_df,
            tfidf_matrix=tfidf_matrix,
            similarity=similarity,
            vectorizer=vectorizer,
        )
        return cls(artifacts)

    def save(self, model_path: Path) -> None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "movies": self.movies,
            "tfidf_matrix": self.tfidf_matrix,
            "similarity": self.similarity,
            "vectorizer": self.vectorizer,
        }
        with model_path.open("wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, model_path: Path) -> "MovieRecommender":
        with model_path.open("rb") as f:
            payload = pickle.load(f)
        artifacts = RecommenderArtifacts(
            movies=payload["movies"],
            tfidf_matrix=payload["tfidf_matrix"],
            similarity=payload["similarity"],
            vectorizer=payload["vectorizer"],
        )
        return cls(artifacts)

    def search(self, query: str, limit: int = 10) -> list[str]:
        if not query:
            return []
        q = query.lower().strip()
        matches = [title for title in self.movies["title"].tolist() if q in title.lower()]
        return matches[:limit]

    def recommend(
        self,
        title: str,
        top_n: int = 10,
        genre: str | None = None,
        min_year: int | None = None,
        min_rating: float | None = None,
    ) -> pd.DataFrame:
        if title.lower() not in self.title_to_index:
            raise ValueError(f"Movie '{title}' not found.")

        idx = self.title_to_index[title.lower()]
        sim_scores = list(enumerate(self.similarity[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1 : top_n + 100]

        candidate_idx = [i[0] for i in sim_scores]
        recs = self.movies.iloc[candidate_idx].copy()
        recs["similarity_score"] = [i[1] for i in sim_scores]

        if genre:
            recs = recs[recs["genres_list"].apply(lambda gs: genre in gs)]
        if min_year is not None:
            recs = recs[recs["release_year"].fillna(0) >= min_year]
        if min_rating is not None:
            recs = recs[recs["vote_average"].fillna(0) >= min_rating]

        vote_count_scale = recs["vote_count"].fillna(0).clip(lower=0)
        if vote_count_scale.max() > 0:
            vote_count_scale = vote_count_scale / vote_count_scale.max()
        rating_scale = recs["vote_average"].fillna(0) / 10.0
        recs["quality_score"] = 0.7 * rating_scale + 0.3 * vote_count_scale
        recs["score"] = 0.85 * recs["similarity_score"] + 0.15 * recs["quality_score"]

        return recs.sort_values("score", ascending=False).head(top_n).reset_index(drop=True)

    def stats(self) -> dict:
        genres = self.movies["genres_list"].explode().dropna()
        top_genres = genres.value_counts().head(10).to_dict()
        return {
            "total_movies": int(len(self.movies)),
            "year_min": int(self.movies["release_year"].dropna().min()) if self.movies["release_year"].notna().any() else None,
            "year_max": int(self.movies["release_year"].dropna().max()) if self.movies["release_year"].notna().any() else None,
            "avg_rating": float(self.movies["vote_average"].fillna(0).mean()),
            "top_genres": top_genres,
        }
