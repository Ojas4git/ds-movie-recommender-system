import hashlib
import html
import random

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from evaluate import recall_at_10
from recommender import DEFAULT_WEIGHTS, FIELDS, load, reasons, recommend, split, vectorise

st.set_page_config(page_title="CineMatch · Movie Recommender", page_icon="🎬", layout="wide")

GOLD, ROSE, SKY, GRID = "#FFB020", "#F4436C", "#38BDF8", "rgba(220,210,190,.12)"

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background:
  radial-gradient(circle at 10% 0%, rgba(255,176,32,.20), transparent 36%),
  radial-gradient(circle at 90% 6%, rgba(244,67,108,.22), transparent 38%),
  #0B0A10;}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1220px; padding-top: 3rem;}
.pill {display: inline-block; padding: .3rem .9rem; border-radius: 99px; font-size: .78rem; color: #FFD58A;
       border: 1px solid rgba(255,176,32,.45); background: rgba(255,176,32,.10);}
.hero h1 {font-size: clamp(2.1rem, 5.5vw, 3.7rem); line-height: 1.12; margin: .9rem 0 .5rem; color: #fff;}
.hero h1 .grad {font-style: normal; background: linear-gradient(90deg, #FFB020, #F4436C);
                -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.hero p {color: #B9B3C6; max-width: 640px;}
.movie {border: 1px solid rgba(220,210,190,.16); border-radius: 18px; overflow: hidden;
        background: rgba(23,20,31,.92); height: 100%; transition: transform .2s, border-color .2s;}
.movie:hover {transform: translateY(-6px); border-color: #FFB020;}
.poster {aspect-ratio: 2/3; display: flex; align-items: flex-end; padding: .9rem; background-size: cover;
         background-position: center; font-size: 1.35rem; font-weight: 800; color: #fff; line-height: 1.2;
         text-shadow: 0 2px 10px rgba(0,0,0,.8);}
.body {padding: .8rem .9rem 1rem; min-height: 13rem;}
.body b {color: #fff; display: block; line-height: 1.3;}
.body small {color: #B9B3C6; display: block; margin: .25rem 0 .5rem;}
.match {color: #FFB020; font-weight: 700; font-size: .8rem;}
.chip {display: inline-block; font-size: .72rem; border-radius: 8px; padding: .12rem .45rem; margin: 0 .25rem .25rem 0;
       background: rgba(56,189,248,.13); color: #BAE6FD;}
.body a {color: #FFD58A; font-size: .8rem; text-decoration: none;}
.footer {text-align: center; color: #8F899E; font-size: .82rem; padding-top: 2.5rem;}
.footer a {color: #FFD58A;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def movies():
    return load()


@st.cache_resource(show_spinner="Preparing the recommender...")
def model():
    return vectorise(movies())


@st.cache_data
def evaluation():
    df, matrices = movies(), model()
    return recall_at_10(df["title"].tolist(), lambda i: recommend(df, matrices, [i])[0])


def api_key():
    try:
        return st.secrets.get("TMDB_API_KEY")
    except FileNotFoundError:
        return None


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_poster(movie_id, key):
    response = requests.get(f"https://api.themoviedb.org/3/movie/{movie_id}", params={"api_key": key}, timeout=4)
    response.raise_for_status()
    path = response.json().get("poster_path")
    return f"https://image.tmdb.org/t/p/w342{path}" if path else None


def poster(movie_id):
    """Poster URL if a TMDB key is set up, otherwise None."""
    key = api_key()
    if not key:
        return None
    try:
        return fetch_poster(movie_id, key)
    except (requests.RequestException, ValueError):
        return None  # not cached, so it is tried again later


df = movies()
matrices = model()
st.session_state.setdefault("watchlist", [])
st.session_state.setdefault("picks", [int(df.index[df["title"] == "Inception"][0])])


def add_to_watchlist(i):
    if i not in st.session_state.watchlist:
        st.session_state.watchlist.append(i)


def use_as_pick(i):
    st.session_state.picks = [i]
    st.toast(f"Now showing films like {df.at[i, 'title']}. See the Recommend tab.")


def surprise():
    pool = df[(df["vote_count"] > 1000) & (df["score"] > 7)].index.tolist()
    st.session_state.picks = [int(random.choice(pool))]


def show_cards(rows, key, picks=None, match=None):
    for start in range(0, len(rows), 5):
        for column, i in zip(st.columns(5), rows[start:start + 5]):
            movie = df.loc[i]
            url = poster(int(movie["id"]))
            if url:
                face, name = f"background-image:url('{url}')", ""
            else:  # a colour of its own for each film
                hue = int(hashlib.md5(movie["title"].encode()).hexdigest()[:4], 16) % 360
                face = f"background:linear-gradient(160deg,hsl({hue},55%,38%),hsl({(hue + 55) % 360},60%,13%))"
                name = html.escape(movie["title"])
            year = "" if pd.isna(movie["year"]) else f"{int(movie['year'])} · "
            similarity = f'<span class="match">{match[i]:.0%} similarity</span>' if match is not None else ""
            why = "".join(f'<span class="chip">{html.escape(r)}</span>' for r in reasons(df, picks, i)) if picks else ""
            with column:
                st.markdown(
                    f'<div class="movie"><div class="poster" style="{face}">{name}</div><div class="body">'
                    f'{similarity}<b>{html.escape(movie["title"])}</b>'
                    f'<small>{year}⭐ {movie["vote_average"]:.1f} · {int(movie["vote_count"]):,} votes</small>{why}'
                    f'<br><a href="https://www.themoviedb.org/movie/{int(movie["id"])}" target="_blank">Details ↗</a>'
                    f'</div></div>', unsafe_allow_html=True)
                st.button("＋ Watchlist", key=f"{key}w{i}", on_click=add_to_watchlist, args=(i,), width="stretch")
                st.button("More like this", key=f"{key}m{i}", on_click=use_as_pick, args=(i,), width="stretch")


def style(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#F4F1EA"), legend=dict(orientation="h", y=1.12))
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


st.markdown(f"""
<div class="hero">
  <div class="pill">● {len(df):,} films · Explainable recommendations</div>
  <h1>Find your next <em class="grad">favourite film</em></h1>
  <p>Pick one film or a few you love. CineMatch compares plot, themes, genre, director and cast,
     and shows why each suggestion was made.</p>
</div>
""", unsafe_allow_html=True)

genres = sorted({g for text in df["genres"] for g in split(text)})
first, last = int(df["year"].min()), int(df["year"].max())

with st.sidebar:
    st.header("🎚️ Tune your matches")
    weights = {field: st.slider(name, 0, 50, DEFAULT_WEIGHTS[field], 5) for field, name in FIELDS.items()}
    quality = st.slider("Favour highly rated films", 0.0, 0.6, 0.15, 0.05)
    st.header("🔍 Filters")
    wanted = st.multiselect("Genre", genres)
    years = st.slider("Release year", first, last, (first, last))
    rating = st.slider("Minimum rating", 0.0, 8.0, 0.0, 0.5)

allowed = (df["vote_average"] >= rating) & (df["year"].between(*years).fillna(False) | (years == (first, last)))
if wanted:
    allowed &= df["genres"].map(lambda text: bool(set(split(text)) & set(wanted)))
allowed = allowed.to_numpy(dtype=bool)

tab_rec, tab_top, tab_vs, tab_list, tab_data = st.tabs(
    ["✨ Recommend", "🏆 Top rated", "⚖️ Compare", f"📌 Watchlist ({len(st.session_state.watchlist)})", "📊 Insights"])

with tab_rec:
    left, right = st.columns([5, 1], vertical_alignment="bottom")
    picks = left.multiselect("Films you love (up to 5)", df.index, key="picks", max_selections=5,
                             format_func=lambda i: df.at[i, "label"])
    right.button("🎲 Surprise me", on_click=surprise, width="stretch")
    if not picks:
        st.info("Pick at least one film to get recommendations.")
    elif not sum(weights.values()):
        st.info("Turn up at least one slider in the sidebar.")
    else:
        for i in picks[:3]:
            movie = df.loc[i]
            with st.expander(f"About {movie['label']}", expanded=False):
                st.write(movie["overview"] or "No description available.")
                st.caption(f"Director: {movie['director'].replace('|', ', ') or 'unknown'} · "
                           f"Cast: {movie['cast'].replace('|', ', ') or 'unknown'}")
        rows, match = recommend(df, matrices, picks, weights, quality, allowed, n=10)
        if rows:
            show_cards(rows, "r", picks, match)
            table = df.loc[rows, ["title", "year", "vote_average", "genres", "director"]]
            st.download_button("⬇️ Download this list", table.to_csv(index=False), "recommendations.csv", "text/csv")
        else:
            st.warning("No films match these filters.")

with tab_top:
    st.caption("Ranked by a weighted rating, so a film with a handful of votes cannot top the list.")
    best = df[allowed].nlargest(10, "score").index.tolist()
    if best:
        show_cards(best, "t")
    else:
        st.warning("No films match these filters.")

with tab_vs:
    a, b = st.columns(2)
    one = a.selectbox("First film", df.index, index=int(df.index[df["title"] == "Interstellar"][0]),
                      format_func=lambda i: df.at[i, "label"])
    two = b.selectbox("Second film", df.index, index=int(df.index[df["title"] == "Gravity"][0]),
                      format_func=lambda i: df.at[i, "label"])
    parts = {}
    for field, name in FIELDS.items():
        parts[name] = float((matrices[field][one] @ matrices[field][two].T).toarray()[0, 0]) * 100
    fig = go.Figure(go.Bar(x=list(parts.values()), y=list(parts), orientation="h", marker_color=GOLD,
                           text=[f"{v:.0f}%" for v in parts.values()], textposition="auto"))
    fig.update_xaxes(range=[0, 100], title="Similarity")
    fig.update_yaxes(autorange="reversed")
    style(fig, 320)
    for reason in reasons(df, [one], two):
        st.write(f"• {reason}")

with tab_list:
    saved = st.session_state.watchlist
    if not saved:
        st.info("Use **＋ Watchlist** on any film to save it here. The list lasts until you close the page.")
    else:
        table = df.loc[saved, ["title", "year", "vote_average", "runtime", "director"]]
        st.dataframe(table, width="stretch", hide_index=True)
        hours = df.loc[saved, "runtime"].sum() / 60
        st.caption(f"{len(saved)} films · about {hours:.0f} hours of viewing")
        a, b, _ = st.columns([1, 1, 3])
        a.download_button("⬇️ Download", table.to_csv(index=False), "watchlist.csv", "text/csv", width="stretch")
        b.button("Clear", on_click=st.session_state.watchlist.clear, width="stretch")

with tab_data:
    recall, found, possible = evaluation()
    a, b, c = st.columns(3)
    a.metric("Films", f"{len(df):,}", border=True)
    b.metric("Release years", f"{first}–{last}", border=True)
    c.metric("Series recall@10", f"{recall:.0%}", border=True,
             help=f"Given one film in a series, {found} of {possible} other films appear in the top 10.")
    st.caption("Series recall is a small, hand-picked check with default settings, not a measure of user satisfaction.")
    left, right = st.columns(2)
    with left:
        st.subheader("Films by genre")
        counts = df["genres"].str.split("|").explode().replace("", pd.NA).dropna().value_counts().head(10).iloc[::-1]
        style(go.Figure(go.Bar(x=counts.values, y=counts.index, orientation="h", marker_color=ROSE)))
    with right:
        st.subheader("Films by release year")
        yearly = df.loc[df["year"] >= 1970, "year"].value_counts().sort_index()
        style(go.Figure(go.Scatter(x=yearly.index, y=yearly.values, fill="tozeroy", line_color=GOLD)))
        st.caption("The dataset ends in 2017, so the last years are incomplete.")
    left, right = st.columns(2)
    with left:
        st.subheader("Rating distribution")
        style(go.Figure(go.Histogram(x=df.loc[df["vote_count"] >= 50, "vote_average"], marker_color=SKY)))
        st.caption("Films with at least 50 votes.")
    with right:
        st.subheader("Budget and revenue")
        money = df[(df["budget"] > 1e6) & (df["revenue"] > 1e6)]
        fig = go.Figure(go.Scattergl(x=money["budget"], y=money["revenue"], mode="markers", text=money["title"],
                                     marker=dict(color=money["vote_average"], colorscale="YlOrRd", size=6,
                                                 opacity=.65, colorbar=dict(title="Rating"))))
        fig.update_xaxes(type="log", title="Budget (US$)")
        fig.update_yaxes(type="log", title="Revenue (US$)")
        style(fig)

st.markdown('<div class="footer">Built by <b>Ojas Savkar</b> · '
            '<a href="https://github.com/Ojas4git/DS-Movie-Recommender-System">Source on GitHub</a><br>'
            'Data: TMDB 5000 dataset. This product uses TMDB data but is not endorsed or certified by TMDB.</div>',
            unsafe_allow_html=True)
