<div align="center">

# 🎬 CineMatch

**Explainable, content-based movie recommendations across 4,803 films**

### [🚀 Open the live app](https://ds-movie-recommender-system.streamlit.app)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

<img src="cinematch-preview.png" alt="CineMatch showing recommendations for Inception with reasons" width="800">

</div>

---

## Features

| Feature | Description |
|---|---|
| Taste profile | Combine up to five favourite films |
| Explanations | Each suggestion shows the shared director, cast, themes or genres |
| Tuning | Adjust how much plot, themes, genre, director, cast and rating matter |
| Filters | Genre, release year and minimum rating |
| Top rated | Weighted rating, so films with few votes do not dominate |
| Compare | See how two films are similar, field by field |
| Watchlist | Save films and download the list |
| Insights | Genres, release years, ratings, budget and revenue |
| Posters | Optional, using a free TMDB API key |

## How it works

```mermaid
flowchart LR
    A[TMDB 5000] --> B[Cleaning]
    B --> C[TF-IDF per field:<br>plot, themes, genre,<br>director, cast]
    C --> D[Weighted cosine similarity]
    D --> E[Blend with weighted rating]
    E --> F[Recommendations and reasons]
```

## Evaluation

Given one film in a series, how often do the other films appear in the top 10?

| Version | Recall@10 |
|---|---:|
| First version | 89% |
| Current | 100% |

This is a small, hand-picked check on 12 series, not a measure of user satisfaction. Run it with `python evaluate.py`.

## Bugs fixed from the first version

- Row labels were used as row positions, so **2,148 of 4,806 films looked up a different film**.
- The plot summary was discarded during preprocessing.
- The director was extracted for only a small share of films.
- Multi-word names were split into separate words.

## Run locally

```bash
git clone https://github.com/Ojas4git/DS-Movie-Recommender-System.git
cd DS-Movie-Recommender-System
pip install -r requirements.txt
streamlit run app.py
```

For posters, create `.streamlit/secrets.toml` containing `TMDB_API_KEY = "your key"`. Do not commit this file.

To rebuild the data from the original TMDB files:

```bash
python build_data.py tmdb_5000_movies.csv tmdb_5000_credits.csv
```

## Project structure

```text
├── .streamlit/config.toml
├── app.py
├── recommender.py
├── evaluate.py
├── build_data.py
├── movies.csv
├── movies-recommender-system.ipynb
├── requirements.txt
└── README.md
```

## Limitations

- No user ratings, so taste is not learned from behaviour.
- The data ends in 2017.
- Field weights were chosen by judgement, not tuned.

## Data source

TMDB 5000 Movie Dataset. This product uses TMDB data but is not endorsed or certified by TMDB.

## Author

**Ojas Savkar**
[GitHub](https://github.com/Ojas4git)
