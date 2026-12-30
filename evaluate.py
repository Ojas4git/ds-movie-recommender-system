"""Sanity check: given one film in a series, how many of the others appear in the top 10?

Titles are not used as features, so the recommender cannot match on the name.
The series list is small and hand-picked, so treat the result as a smoke test.
"""
from recommender import load, recommend, vectorise

SERIES = [
    ["Alien", "Aliens", "Alien³", "Alien: Resurrection"],
    ["Toy Story", "Toy Story 2", "Toy Story 3"],
    ["The Lord of the Rings: The Fellowship of the Ring", "The Lord of the Rings: The Two Towers",
     "The Lord of the Rings: The Return of the King"],
    ["Batman Begins", "The Dark Knight", "The Dark Knight Rises"],
    ["Spider-Man", "Spider-Man 2", "Spider-Man 3"],
    ["The Bourne Identity", "The Bourne Supremacy", "The Bourne Ultimatum"],
    ["Ocean's Eleven", "Ocean's Twelve", "Ocean's Thirteen"],
    ["The Matrix", "The Matrix Reloaded", "The Matrix Revolutions"],
    ["Iron Man", "Iron Man 2", "Iron Man 3"],
    ["Back to the Future", "Back to the Future Part II", "Back to the Future Part III"],
    ["The Godfather", "The Godfather: Part II", "The Godfather: Part III"],
    ["Shrek", "Shrek 2", "Shrek the Third", "Shrek Forever After"],
]


def recall_at_10(titles, top10):
    """titles: list of film titles; top10(row) -> row numbers of its recommendations."""
    found = possible = 0
    for series in SERIES:
        for seed in series:
            picks = {titles[i] for i in top10(titles.index(seed))}
            others = [t for t in series if t != seed and t in titles]
            found += sum(t in picks for t in others)
            possible += len(others)
    return found / possible, found, possible


if __name__ == "__main__":
    df = load()
    matrices = vectorise(df)
    result = recall_at_10(df["title"].tolist(), lambda i: recommend(df, matrices, [i])[0])
    print("Recall@10: {:.0%} ({} of {})".format(*result))
