import streamlit as st
from movie_recommender import (
    download_data,
    load_data,
    build_content_model,
    build_collab_model,
    hybrid_recommend
)


st.set_page_config(
    page_title="🎬 CineLens",
    page_icon="🎬",
    layout="wide"
)


st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg,#0f0c29,#141E30,#000000);
}

.main .block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

.title {
    text-align:center;
    font-size:55px;
    font-weight:800;
    color:white;
    margin-bottom:5px;
}

.subtitle {
    text-align:center;
    color:#cfcfcf;
    margin-bottom:30px;
    font-size:18px;
}

.recommend-card {
    background:rgba(25,25,25,0.95);
    border-radius:20px;
    padding:20px;
    margin-bottom:20px;
    border:1px solid rgba(255,255,255,0.08);
    box-shadow:0px 5px 20px rgba(0,0,0,0.4);
}

.genre-pill {
    display:inline-block;
    background:#E50914;
    color:white;
    padding:5px 12px;
    border-radius:20px;
    margin:4px;
    font-size:13px;
}

.score {
    color:#00FF99;
    font-size:20px;
    font-weight:bold;
}

div[data-testid="stButton"] button {
    width:100%;
    height:55px;
    border-radius:15px;
    font-size:18px;
    font-weight:bold;
    background:#E50914;
    color:white;
}

div[data-testid="stButton"] button:hover {
    background:#ff2d3a;
}

</style>
""", unsafe_allow_html=True)


with st.sidebar:

    st.title("🎬 CineLens")

    st.markdown("---")

    st.markdown("""
### Features

✅ TF-IDF Content Filtering

✅ Cosine Similarity

✅ SVD Collaborative Filtering

✅ Hybrid Recommendation Engine

✅ MovieLens Dataset

✅ Streamlit Web Interface
""")

    st.markdown("---")

    st.caption("Built using Python, Scikit-Learn, SciPy and Streamlit")

st.markdown(
    "<div class='title'>🎬 CineLens</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Hybrid Movie Recommendation System</div>",
    unsafe_allow_html=True
)

@st.cache_resource
def initialize():

    download_data()

    movies, ratings = load_data()

    cosine_sim, indices = build_content_model(movies)

    preds_df, user_movie = build_collab_model(movies, ratings)

    return movies, cosine_sim, indices, preds_df, user_movie


movies, cosine_sim, indices, preds_df, user_movie = initialize()


movie_name = st.selectbox(
    "🎥 Select a Movie",
    sorted(movies["title"].tolist())
)

if st.button("🚀 Recommend Movies"):

    recs = hybrid_recommend(
        movie_name,
        1,
        movies,
        cosine_sim,
        indices,
        preds_df,
        user_movie
    )

    if recs.empty:

        st.error("Movie not found!")

    else:

        st.subheader("🎯 Top Recommendations")

        for i, row in recs.iterrows():

            genres = str(row["genres"]).split("|")

            genre_html = ""

            for g in genres:
                genre_html += f"<span class='genre-pill'>{g}</span>"

            st.markdown(
                f"""
                <div class='recommend-card'>

                <h3>#{i+1} {row['title']}</h3>

                {genre_html}

                <br><br>

                <span class='score'>
                ⭐ Hybrid Score: {row['hybrid_score']:.3f}
                </span>

                </div>
                """,
                unsafe_allow_html=True
            )