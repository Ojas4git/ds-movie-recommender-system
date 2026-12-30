"""Content-based recommender: a weighted blend of five cosine similarities."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

FIELDS = {"overview": "Plot", "keywords": "Themes", "genres": "Genre", "director": "Director", "cast": "Cast"}
DEFAULT_WEIGHTS = {"overview": 25, "keywords": 30, "genres": 20, "director": 15, "cast": 10}


def load(path="movies.csv"):
    df = pd.read_csv(path)
    for column in FIELDS:
        df[column] = df[column].fillna("")
    # Weighted rating: films with few votes are pulled towards the average
    votes, rating = df["vote_count"], df["vote_average"]
    minimum, mean = votes.quantile(0.70), rating[votes > 0].mean()
    df["score"] = (votes * rating + minimum * mean) / (votes + minimum)
    label = df["title"] + df["year"].map(lambda y: "" if pd.isna(y) else f" ({int(y)})")
    df["label"] = label.where(~label.duplicated(keep=False), label + " #" + df["id"].astype(str))
    return df


def split(text):
    return [part for part in text.split("|") if part]


def vectorise(df):
    matrices = {}
    for field in FIELDS:
        if field == "overview":
            model = TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True)
        else:  # each name or tag is one token: "James Cameron" stays together
            model = TfidfVectorizer(tokenizer=split, token_pattern=None)
        matrices[field] = model.fit_transform(df[field])
    return matrices


def similarity(matrices, picks, weights):
    """Average similarity of every film to the picked films, from 0 to 1."""
    total = sum(weights.values()) or 1
    scores = 0
    for field, weight in weights.items():
        if weight:
            scores = scores + weight / total * linear_kernel(matrices[field][picks], matrices[field]).mean(axis=0)
    return np.zeros(matrices["genres"].shape[0]) + scores


def recommend(df, matrices, picks, weights=DEFAULT_WEIGHTS, quality=0.15, allowed=None, n=10):
    """Return (row numbers, similarity) for the best n films, excluding the picks."""
    sim = similarity(matrices, picks, weights)
    best = sim.max() if sim.max() > 0 else 1
    rank = (1 - quality) * sim / best + quality * df["score"].to_numpy() / 10
    rank[sim <= 0] = -1
    rank[picks] = -1
    if allowed is not None:
        rank[~np.asarray(allowed)] = -1
    order = [int(i) for i in np.argsort(rank)[::-1][:n] if rank[i] >= 0]
    return order, sim


def reasons(df, picks, other):
    """Plain-language overlap between the picked films and one recommendation."""
    out = []
    for field, label in [("director", "Director"), ("cast", "Cast"), ("keywords", "Themes"), ("genres", "Genre")]:
        mine = {item for i in picks for item in split(df.at[i, field])}
        shared = [item for item in split(df.at[other, field]) if item in mine]
        if shared:
            out.append(f"{label}: {', '.join(shared[:3])}")
    return out[:3] or ["Similar plot description"]
