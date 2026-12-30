"""Build movies.csv from the TMDB 5000 files.

Usage: python build_data.py tmdb_5000_movies.csv tmdb_5000_credits.csv
"""
import json
import sys

import pandas as pd


def names(text, limit=None):
    """'[{"name": "Action"}, ...]' -> 'Action|...'"""
    return "|".join(item["name"] for item in json.loads(text)[:limit])


def directors(text):
    return "|".join(p["name"] for p in json.loads(text) if p["job"] == "Director")


def build(movies_path, credits_path):
    movies = pd.read_csv(movies_path)
    credits = pd.read_csv(credits_path).drop(columns="title")
    # Merge on the movie ID: several different films share a title
    df = movies.merge(credits, left_on="id", right_on="movie_id", validate="one_to_one")
    for column in ["genres", "keywords"]:
        df[column] = df[column].map(names)
    df["cast"] = df["cast"].map(lambda t: names(t, 4))
    df["director"] = df["crew"].map(directors)
    df["year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year.astype("Int64")
    keep = ["id", "title", "year", "overview", "genres", "keywords", "cast", "director",
            "vote_average", "vote_count", "runtime", "original_language", "budget", "revenue"]
    return df[keep]


if __name__ == "__main__":
    out = build(*sys.argv[1:3])
    out.to_csv("movies.csv", index=False)
    print(f"Saved {len(out):,} films to movies.csv")
