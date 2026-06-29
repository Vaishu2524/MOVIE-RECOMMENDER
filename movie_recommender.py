import os
import zipfile
import urllib.request
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds


MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = "ml-latest-small"

def download_data():
    if not os.path.exists(DATA_DIR):
        print("📥 Downloading MovieLens dataset...")
        urllib.request.urlretrieve(MOVIELENS_URL, "movielens.zip")
        with zipfile.ZipFile("movielens.zip", "r") as z:
            z.extractall(".")
        os.remove("movielens.zip")
        print("✅ Dataset downloaded!\n")
    else:
        print("✅ Dataset already present.\n")

def load_data():
    movies  = pd.read_csv(f"{DATA_DIR}/movies.csv")   # movieId, title, genres
    ratings = pd.read_csv(f"{DATA_DIR}/ratings.csv")  # userId, movieId, rating, timestamp

    movies["genre_text"] = movies["genres"].str.replace("|", " ", regex=False)

    print(f"🎬 Films loaded     : {len(movies):,}")
    print(f"⭐ Ratings loaded   : {len(ratings):,}")
    print(f"👤 Unique users     : {ratings['userId'].nunique():,}")
    print(f"🎭 Genre dimensions : {movies['genres'].str.split('|').explode().nunique()}\n")

    return movies, ratings


def build_content_model(movies):
    """
    Encodes each movie as a TF-IDF vector over genre text.
    Cosine similarity measures how close two films are in genre space.
    """
    print("📐 Building Content-Based model (TF-IDF + Cosine Similarity)...")
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(movies["genre_text"])  # sparse matrix

    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    indices = pd.Series(movies.index, index=movies["title"].str.lower()).drop_duplicates()

    print(f"   Matrix shape : {tfidf_matrix.shape}  (films × genre features)")
    print(f"   Sparsity     : {1 - tfidf_matrix.nnz / (tfidf_matrix.shape[0]*tfidf_matrix.shape[1]):.2%}\n")
    return cosine_sim, indices

def content_recommend(title_query, movies, cosine_sim, indices, top_n=10):
    """Return top-N content-similar films for a given title."""
    key = title_query.lower()
    if key not in indices:
        matches = [t for t in indices.index if key in t]
        if not matches:
            return pd.DataFrame()
        key = matches[0]
        print(f"   (Matched to: '{key}')")

    idx  = indices[key]
    sims = list(enumerate(cosine_sim[idx]))
    sims = sorted(sims, key=lambda x: x[1], reverse=True)[1:top_n+1]
    film_indices = [i for i, _ in sims]
    scores       = [round(s, 4) for _, s in sims]

    result = movies.iloc[film_indices][["title","genres"]].copy()
    result["cosine_score"] = scores
    return result


def build_collab_model(movies, ratings, n_factors=50):
    """
    Builds a user × movie rating matrix.
    Applies SVD (matrix factorisation) to discover latent taste factors.
    Predicts missing ratings from the factorised matrices.
    """
    print("👥 Building Collaborative Filtering model (SVD Matrix Factorisation)...")

    user_movie = ratings.pivot_table(index="userId", columns="movieId", values="rating").fillna(0)
    sparse_mat = csr_matrix(user_movie.values)

    U, sigma, Vt = svds(sparse_mat, k=n_factors)
    sigma_diag   = np.diag(sigma)

    predicted = np.dot(np.dot(U, sigma_diag), Vt)
    preds_df   = pd.DataFrame(predicted, columns=user_movie.columns, index=user_movie.index)

    print(f"   User-movie matrix  : {sparse_mat.shape}")
    print(f"   Latent factors (k) : {n_factors}")
    print(f"   Sparsity           : {1 - sparse_mat.nnz / (sparse_mat.shape[0]*sparse_mat.shape[1]):.2%}\n")

    return preds_df, user_movie

def collab_recommend(user_id, preds_df, user_movie, movies, top_n=10):
    """Return top-N films predicted for a given user, excluding already-rated."""
    if user_id not in preds_df.index:
        print(f"   User {user_id} not found.")
        return pd.DataFrame()

    user_preds   = preds_df.loc[user_id]
    already_seen = user_movie.loc[user_id][user_movie.loc[user_id] > 0].index

    recs = (user_preds.drop(labels=already_seen, errors="ignore")
                      .sort_values(ascending=False)
                      .head(top_n))

    result = movies[movies["movieId"].isin(recs.index)][["movieId","title","genres"]].copy()
    result = result.set_index("movieId")
    result["predicted_rating"] = recs
    return result.sort_values("predicted_rating", ascending=False)

    if not content_recs.empty and "cosine_score" in content_recs.columns:
        content_recs["norm_content"] = (content_recs["cosine_score"] - content_recs["cosine_score"].min()) / \
                                       (content_recs["cosine_score"].max() - content_recs["cosine_score"].min() + 1e-9)

    if not collab_recs.empty and "predicted_rating" in collab_recs.columns:
        collab_recs["norm_collab"] = (collab_recs["predicted_rating"] - collab_recs["predicted_rating"].min()) / \
                                     (collab_recs["predicted_rating"].max() - collab_recs["predicted_rating"].min() + 1e-9)
def hybrid_recommend(title_query, user_id, movies, cosine_sim,
                     indices, preds_df, user_movie, top_n=10):
    """
    Merges content-based and collaborative signals.
    Content score weighted 0.4, collaborative score weighted 0.6.
    """

    content_recs = content_recommend(
        title_query, movies, cosine_sim, indices, top_n=30
    )

    collab_recs = collab_recommend(
        user_id, preds_df, user_movie, movies, top_n=30
    )

    if content_recs.empty:
        return collab_recs.head(top_n)

    if "cosine_score" in content_recs.columns:
        mn = content_recs["cosine_score"].min()
        mx = content_recs["cosine_score"].max()

        content_recs["norm_content"] = (
            content_recs["cosine_score"] - mn
        ) / (mx - mn + 1e-9)

    if (not collab_recs.empty and
            "predicted_rating" in collab_recs.columns):

        mn = collab_recs["predicted_rating"].min()
        mx = collab_recs["predicted_rating"].max()

        collab_recs["norm_collab"] = (
            collab_recs["predicted_rating"] - mn
        ) / (mx - mn + 1e-9)

    if not collab_recs.empty:
        collab_subset = (
            collab_recs.reset_index()[["title", "norm_collab"]]
        )
    else:
        collab_subset = pd.DataFrame(
            columns=["title", "norm_collab"]
        )

    merged = content_recs.merge(
        collab_subset,
        on="title",
        how="outer"
    )

    if "norm_content" not in merged.columns:
        merged["norm_content"] = 0

    if "norm_collab" not in merged.columns:
        merged["norm_collab"] = 0

    merged["norm_content"] = merged["norm_content"].fillna(0)
    merged["norm_collab"] = merged["norm_collab"].fillna(0)

    merged["genres"] = merged["genres"].fillna("Unknown")

    merged["hybrid_score"] = (
        0.4 * merged["norm_content"] +
        0.6 * merged["norm_collab"]
    )

    merged = merged.sort_values(
        "hybrid_score",
        ascending=False
    ).head(top_n)

    return merged[
        [
            "title",
            "genres",
            "norm_content",
            "norm_collab",
            "hybrid_score"
        ]
    ].reset_index(drop=True)
def mean_average_precision(ratings, preds_df, user_movie, movies, n_users=50, k=10):
    """
    For a sample of users, holds out their top-rated films as ground truth.
    Computes MAP@k over collaborative filtering predictions.
    """
    print("📊 Evaluating system — computing MAP@10...")
    sample_users = ratings["userId"].unique()[:n_users]
    ap_scores    = []

    for uid in sample_users:
        if uid not in user_movie.index or uid not in preds_df.index:
            continue

        rated = user_movie.loc[uid]
        ground_truth = set(rated[rated >= 4].index)   # films user rated ≥ 4
        if len(ground_truth) < 2:
            continue

        predictions  = preds_df.loc[uid].sort_values(ascending=False).head(k).index
        hits, prec_sum = 0, 0.0

        for rank, movie_id in enumerate(predictions, 1):
            if movie_id in ground_truth:
                hits += 1
                prec_sum += hits / rank

        ap = prec_sum / min(len(ground_truth), k) if hits > 0 else 0.0
        ap_scores.append(ap)

    map_score = np.mean(ap_scores) if ap_scores else 0.0
    print(f"   Users evaluated : {len(ap_scores)}")
    print(f"   MAP@{k} Score   : {map_score:.4f}\n")
    return map_score


def main():
    print("=" * 55)
    print("  CineLens — ML Movie Recommendation Engine")
    print("=" * 55 + "\n")

    download_data()

    movies, ratings = load_data()

    cosine_sim, indices = build_content_model(movies)

    preds_df, user_movie = build_collab_model(movies, ratings)

    map_score = mean_average_precision(ratings, preds_df, user_movie, movies)

    print("─" * 55)
    print("  Ready! Enter a movie title to get recommendations.")
    print("  (Type 'quit' to exit)\n")

    while True:
        title = input("🎬 Movie title: ").strip()
        if title.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break
        if not title:
            continue

        user_id = 1   

        print(f"\n🔍 Hybrid Recommendations for: '{title}'")
        print(f"   (User profile: #{user_id} | MAP@10: {map_score:.4f})\n")

        recs = hybrid_recommend(title, user_id, movies, cosine_sim, indices, preds_df, user_movie)

        if recs.empty:
            print("   No results found. Try another title.\n")
        else:
            for i, row in recs.iterrows():
                signal = ""
                if row.get("norm_collab", 0) > 0 and row.get("norm_content", 0) > 0:
                    signal = "[Hybrid]"
                elif row.get("norm_collab", 0) > 0:
                    signal = "[Collab]"
                else:
                    signal = "[Content]"

                print(f"  {i+1:2}. {signal:10} {row['title']}")
                print(f"         Genres: {row['genres']}")
                print(f"         Score : {row['hybrid_score']:.4f}\n")

        print("─" * 55)


if __name__ == "__main__":
    main()