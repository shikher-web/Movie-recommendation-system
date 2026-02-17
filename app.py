import ast
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from recommender.config import (
    FAVORITES_FILE,
    MERGED_MODEL_FILE,
    MERGED_PROCESSED_DATA_FILE,
    MODEL_FILE,
    PROCESSED_DATA_FILE,
)
from recommender.model import MovieRecommender


st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")
st.markdown(
    """
    <style>
    :root {
      --bg-a: #f2f7ff;
      --bg-b: #e8f0ff;
      --bg-c: #dce8ff;
      --text-main: #0b1b3f;
      --text-sub: #314a7a;
      --accent: #0d7cff;
      --accent-2: #00a7c8;
      --card: rgba(255, 255, 255, 0.86);
      --card-border: rgba(13, 124, 255, 0.24);
    }
    .stApp {
      color: var(--text-main);
      background:
        radial-gradient(circle at 12% 10%, rgba(13, 124, 255, 0.20), transparent 28%),
        radial-gradient(circle at 88% 8%, rgba(0, 167, 200, 0.18), transparent 30%),
        radial-gradient(circle at 50% 80%, rgba(99, 102, 241, 0.12), transparent 30%),
        linear-gradient(145deg, var(--bg-a), var(--bg-b) 48%, var(--bg-c));
      min-height: 100vh;
    }
    .block-container { padding-top: 1.2rem; }
    .cosmic-hero {
      background: linear-gradient(120deg, rgba(13,124,255,0.14), rgba(0,167,200,0.12));
      border: 1px solid var(--card-border);
      border-radius: 18px;
      padding: 20px 22px;
      margin-bottom: 14px;
      box-shadow: 0 10px 30px rgba(13, 52, 130, 0.14), inset 0 0 20px rgba(13,124,255,0.06);
      backdrop-filter: blur(8px);
    }
    .cosmic-title {
      margin: 0;
      font-size: 1.8rem;
      letter-spacing: 0.4px;
      color: #08204b;
    }
    .cosmic-sub {
      margin: 6px 0 0 0;
      color: var(--text-sub);
      font-size: 0.98rem;
    }
    div[data-testid="stMetric"] {
      background: var(--card);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 10px;
      box-shadow: inset 0 0 18px rgba(13,124,255,0.05);
    }
    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricValue"] {
      color: var(--text-main);
    }
    div[data-testid="stDataFrame"] {
      border: 1px solid var(--card-border);
      border-radius: 12px;
      overflow: hidden;
    }
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="textarea"] > div {
      background: var(--card);
      border-color: var(--card-border);
    }
    div[data-baseweb="select"] * {
      color: #0b1b3f !important;
    }
    div[data-baseweb="popover"] ul {
      background: #ffffff !important;
      border: 1px solid #9fc4ff !important;
    }
    div[data-baseweb="popover"] li {
      color: #0b1b3f !important;
      background: #ffffff !important;
    }
    div[data-baseweb="popover"] li[aria-selected="true"] {
      background: #dce8ff !important;
      color: #0a2a5f !important;
    }
    div[data-baseweb="popover"] li:hover {
      background: #eef4ff !important;
      color: #0a2a5f !important;
    }
    label, .stCaption, .stMarkdown, p, h1, h2, h3 {
      color: var(--text-main) !important;
    }
    .stTabs [role="tablist"] {
      gap: 8px;
      border-bottom: 0;
      margin-bottom: 8px;
    }
    .stTabs [role="tab"] {
      background: rgba(255, 255, 255, 0.75);
      border: 1px solid var(--card-border);
      border-radius: 10px;
      color: var(--text-main);
      padding: 6px 14px;
    }
    .stTabs [aria-selected="true"] {
      box-shadow: 0 0 0 1px rgba(13,124,255,0.28), 0 0 12px rgba(13,124,255,0.16);
      background: rgba(221, 234, 255, 0.95);
    }
    .stDownloadButton button, .stButton button {
      background: linear-gradient(100deg, #0d7cff, #00a7c8);
      color: #f5f9ff;
      border: 0;
      border-radius: 10px;
    }
    .stDownloadButton button:hover, .stButton button:hover {
      filter: brightness(1.08);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_available_profiles() -> dict[str, dict[str, Path]]:
    profiles = {
        "Default (TMDB 5000)": {"model": MODEL_FILE, "data": PROCESSED_DATA_FILE},
    }
    if MERGED_MODEL_FILE.exists() and MERGED_PROCESSED_DATA_FILE.exists():
        profiles["Merged (TMDB 5000 + Expanded)"] = {"model": MERGED_MODEL_FILE, "data": MERGED_PROCESSED_DATA_FILE}
    return profiles


@st.cache_resource
def load_model(model_path: str) -> MovieRecommender:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    return MovieRecommender.load(path)


@st.cache_data
def load_movies_df(data_path: str) -> pd.DataFrame:
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Processed data not found: {path}")
    df = pd.read_csv(path)
    df["genres_list"] = df["genres_list"].fillna("[]").apply(ast.literal_eval)
    return df


def init_state() -> None:
    if "favorites" not in st.session_state:
        st.session_state.favorites = load_favorites()
    if "latest_recommendations" not in st.session_state:
        st.session_state.latest_recommendations = pd.DataFrame()


def load_favorites() -> set[str]:
    if not FAVORITES_FILE.exists():
        return set()
    try:
        data = json.loads(FAVORITES_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return set(str(item) for item in data)
    except Exception:
        return set()
    return set()


def save_favorites(favorites: set[str]) -> None:
    FAVORITES_FILE.parent.mkdir(parents=True, exist_ok=True)
    FAVORITES_FILE.write_text(json.dumps(sorted(favorites), ensure_ascii=True, indent=2), encoding="utf-8")


def render_recommend_tab(recommender: MovieRecommender, movies_df: pd.DataFrame) -> None:
    st.subheader("Find Similar Movies")
    col1, col2 = st.columns([2, 1])
    with col1:
        query = st.text_input("Enter movie name", placeholder="Type exact title, e.g. Avatar")
        search_results = recommender.search(query, limit=100) if query else []
        selected_title = None
        if search_results:
            selected_title = st.selectbox("Matching titles (optional)", options=search_results)
        elif query:
            st.caption("No direct matches found in suggestions. You can still try exact title spelling.")
    with col2:
        genre_options = sorted(set(g for gs in movies_df["genres_list"] for g in gs))
        genre = st.selectbox("Genre filter", ["All"] + genre_options)
        min_year = st.number_input("Min year", min_value=1900, max_value=2100, value=2000)
        min_rating = st.slider("Min rating", min_value=0.0, max_value=10.0, value=5.0, step=0.1)

    if st.button("Recommend", type="primary"):
        try:
            if query and query.strip().lower() in recommender.title_to_index:
                movie_title = movies_df.iloc[recommender.title_to_index[query.strip().lower()]]["title"]
            elif selected_title:
                movie_title = selected_title
            else:
                st.error("Enter a valid movie title or choose one from the matching titles list.")
                return

            recs = recommender.recommend(
                movie_title,
                top_n=10,
                genre=None if genre == "All" else genre,
                min_year=int(min_year),
                min_rating=float(min_rating),
            )
            st.session_state.latest_recommendations = recs
        except Exception as exc:
            st.error(str(exc))

    recs = st.session_state.latest_recommendations
    if not recs.empty:
        st.dataframe(
            recs[
                [
                    "title",
                    "release_year",
                    "vote_average",
                    "genres_text",
                    "similarity_score",
                    "score",
                    "overview",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
        csv = recs.to_csv(index=False).encode("utf-8")
        st.download_button("Export recommendations (CSV)", csv, file_name="recommendations.csv", mime="text/csv")

        for movie in recs["title"].tolist():
            c1, c2 = st.columns([4, 1])
            with c1:
                st.write(movie)
            with c2:
                if st.button("Favorite", key=f"fav_{movie}"):
                    st.session_state.favorites.add(movie)
                    save_favorites(st.session_state.favorites)
                    st.success(f"Saved {movie} to favorites.")


def render_favorites_tab(movies_df: pd.DataFrame) -> None:
    st.subheader("Favorites")
    favs = sorted(st.session_state.favorites)
    if not favs:
        st.info("No favorites yet.")
        return
    col1, col2 = st.columns([2, 1])
    with col2:
        if st.button("Clear Favorites"):
            st.session_state.favorites = set()
            save_favorites(st.session_state.favorites)
            st.rerun()
    fav_df = movies_df[movies_df["title"].isin(favs)][["title", "release_year", "vote_average", "genres_text"]]
    st.dataframe(fav_df, use_container_width=True, hide_index=True)


def render_stats_tab(recommender: MovieRecommender) -> None:
    st.subheader("Dataset Statistics")
    stats = recommender.stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Movies", stats["total_movies"])
    c2.metric("Year Range", f"{stats['year_min']} - {stats['year_max']}")
    c3.metric("Avg Rating", f"{stats['avg_rating']:.2f}")
    c4.metric("Top Genres Tracked", len(stats["top_genres"]))
    st.bar_chart(pd.Series(stats["top_genres"]), use_container_width=True)


def main() -> None:
    init_state()
    st.markdown(
        """
        <div class="cosmic-hero">
          <h1 class="cosmic-title">Cosmic Movie Recommender</h1>
          <p class="cosmic-sub">Discover nearby titles in the cinematic universe using TF-IDF and cosine similarity.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        profiles = get_available_profiles()
        selected = st.sidebar.selectbox("Model Profile", list(profiles.keys()), index=len(profiles) - 1)
        st.sidebar.caption(f"Model: `{profiles[selected]['model'].name}`")
        st.sidebar.caption(f"Data: `{profiles[selected]['data'].name}`")

        recommender = load_model(str(profiles[selected]["model"]))
        movies_df = load_movies_df(str(profiles[selected]["data"]))
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    tabs = st.tabs(["Recommend", "Favorites", "Statistics"])
    with tabs[0]:
        render_recommend_tab(recommender, movies_df)
    with tabs[1]:
        render_favorites_tab(movies_df)
    with tabs[2]:
        render_stats_tab(recommender)


if __name__ == "__main__":
    main()
