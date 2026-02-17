import ast
import re
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def _safe_parse_json_list(value: Any) -> list[dict]:
    if pd.isna(value):
        return []
    if isinstance(value, list):
        return value
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def _extract_names(value: Any, top_n: int | None = None) -> list[str]:
    items = _safe_parse_json_list(value)
    names = [item.get("name", "") for item in items if isinstance(item, dict)]
    names = [name for name in names if name]
    if top_n is not None:
        names = names[:top_n]
    return names


def _extract_director(crew_value: Any) -> str:
    crew_list = _safe_parse_json_list(crew_value)
    for member in crew_list:
        if isinstance(member, dict) and member.get("job") == "Director":
            return member.get("name", "")
    return ""


def _clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = [token for token in text.split() if token not in ENGLISH_STOP_WORDS]
    return " ".join(tokens)


def _normalize_name_tokens(items: list[str]) -> list[str]:
    return [item.replace(" ", "").lower() for item in items if item]


def preprocess_data(movies_df: pd.DataFrame, credits_df: pd.DataFrame) -> pd.DataFrame:
    merged = movies_df.merge(credits_df[["title", "cast", "crew"]], on="title", how="left")
    selected = merged[
        [
            "id",
            "title",
            "overview",
            "genres",
            "keywords",
            "cast",
            "crew",
            "release_date",
            "vote_average",
            "vote_count",
            "popularity",
        ]
    ].copy()
    selected.dropna(subset=["overview", "title"], inplace=True)

    selected["genres_list"] = selected["genres"].apply(_extract_names)
    selected["keywords_list"] = selected["keywords"].apply(_extract_names)
    selected["cast_list"] = selected["cast"].apply(lambda x: _extract_names(x, top_n=3))
    selected["director"] = selected["crew"].apply(_extract_director)

    selected["overview_clean"] = selected["overview"].astype(str).apply(_clean_text)
    selected["tags"] = selected.apply(
        lambda row: " ".join(
            _normalize_name_tokens(row["genres_list"]) * 2
            + _normalize_name_tokens(row["keywords_list"]) * 2
            + _normalize_name_tokens(row["cast_list"]) * 3
            + _normalize_name_tokens([row["director"]]) * 4
            + row["overview_clean"].split()
        ),
        axis=1,
    )
    selected["tags"] = selected["tags"].str.strip()

    selected["release_year"] = pd.to_datetime(selected["release_date"], errors="coerce").dt.year
    selected["genres_text"] = selected["genres_list"].apply(lambda x: ", ".join(x))
    selected["keywords_text"] = selected["keywords_list"].apply(lambda x: ", ".join(x))
    selected["cast_text"] = selected["cast_list"].apply(lambda x: ", ".join(x))

    return selected[
        [
            "id",
            "title",
            "overview",
            "tags",
            "genres_list",
            "genres_text",
            "keywords_text",
            "cast_text",
            "director",
            "release_year",
            "vote_average",
            "vote_count",
            "popularity",
        ]
    ].reset_index(drop=True)
