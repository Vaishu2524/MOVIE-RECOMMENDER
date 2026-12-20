# CineLens: Hybrid Movie Recommender

A hybrid recommender built on the MovieLens dataset (100,836 ratings, 610 users, 9,742 films). It combines content-based filtering (TF-IDF on genres, cosine similarity) with collaborative filtering (truncated SVD matrix factorisation), and has a Streamlit UI.

## Evaluation (honest holdout)

For every user, 20% of their ratings are hidden and the model trains on the other 80%. For each user it ranks the films they have not rated and checks how many of their hidden films rated 4 or higher appear in the top 10. The numbers below are the mean of 4 random splits. Run `python -c "import movie_recommender as m; print(m.evaluate_holdout(m.load_data()[1]))"` to reproduce them.

| Model | MAP@10 | precision@10 |
| --- | --- | --- |
| Popularity baseline | 0.085 | 0.11 |
| SVD, mean-centred | 0.087 | 0.12 |
| **SVD, plain (used in the app)** | **0.159** | **0.19** |

Plain SVD gets **about 1.9x the MAP of the popularity baseline**.

## Bugs I found and fixed

1. **Data leakage in the evaluation.** Version 1 computed MAP@10 on the same ratings the SVD was trained on, so the model was graded on answers it had already seen. Evaluation now uses a proper per-user 20% holdout, excludes films the user rated in training, and compares against a popularity baseline.
2. **Unreachable code** after a `return` in `collab_recommend` was removed.
3. **A committed `__pycache__`** folder was removed and is now ignored through `.gitignore`. `requirements.txt` was added.

**A surprising result:** mean-centring the ratings (the textbook fix for harsh and generous raters) made top-10 ranking *worse*, close to the popularity baseline. Plain SVD on the 0-filled matrix also learns *which* films a user is likely to watch, and that is exactly what top-N ranking rewards. Centring removes that signal. Mean-centring would be the right choice for predicting a rating value (RMSE) instead.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py            # UI
python movie_recommender.py     # CLI: evaluation + interactive recommendations
```

## How the hybrid works

- **Content:** each film's genres become a TF-IDF vector, and the closest films by cosine similarity are returned.
- **Collaborative:** the user × film matrix is factorised with truncated SVD (k = 50), and the reconstructed scores are used to rank unseen films.
- **Hybrid score:** 0.4 × normalised content score + 0.6 × normalised collaborative score.

## Known limitations

- Content features are genres only (no plot, cast or tags yet).
- The hybrid weights (0.4 / 0.6) are fixed, not learned.
- Cold start: a brand-new user has no collaborative signal and falls back to content similarity.
