







import streamlit as st
import pandas as pd
import ast

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from tmdb import get_movie_poster


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="CineMatch | Movie Recommendation",
    page_icon="🎬",
    layout="wide"
)


# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #10051f, #1b0b2e, #090414);
    color: white;
}

h1, h2, h3 {
    color: #ffffff;
}

.main-title {
    text-align: center;
    font-size: 45px;
    font-weight: bold;
    color: #d6a5ff;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #c9b5dd;
    font-size: 18px;
    margin-bottom: 35px;
}

.movie-title {
    color: #e0b3ff;
    font-size: 22px;
    font-weight: bold;
}

.stButton > button {
    background: linear-gradient(90deg, #8e44ad, #c039a8);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 25px;
    font-weight: bold;
    width: 100%;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #a569bd, #d252b8);
    color: white;
}

.footer {
    text-align: center;
    color: #aaaaaa;
    padding: 25px 10px;
}
</style>
""", unsafe_allow_html=True)


# -----------------------------------
# LOAD DATASET
# -----------------------------------

@st.cache_data
def load_data():

    movies = pd.read_csv("tmdb_5000_movies.csv")
    credits = pd.read_csv("tmdb_5000_credits.csv")

    return movies, credits


movies, credits = load_data()


# -----------------------------------
# DATA EXTRACTION FUNCTIONS
# -----------------------------------

def get_names(data):

    try:
        items = ast.literal_eval(data)

        return " ".join(
            item["name"] for item in items
        )

    except (ValueError, TypeError, SyntaxError):
        return ""


def get_cast(data):

    try:
        cast = ast.literal_eval(data)

        return " ".join(
            person["name"] for person in cast[:3]
        )

    except (ValueError, TypeError, SyntaxError):
        return ""


def get_director(data):

    try:
        crew = ast.literal_eval(data)

        for person in crew:

            if person["job"] == "Director":
                return person["name"]

        return ""

    except (ValueError, TypeError, SyntaxError):
        return ""


# -----------------------------------
# PREPARE MOVIE DATA
# -----------------------------------

@st.cache_data
def prepare_data(movies, credits):

    movies = movies.copy()
    credits = credits.copy()

    # FIX: Preserve original movie columns
    movies = movies.merge(
        credits,
        left_on="id",
        right_on="movie_id",
        suffixes=("", "_credits")
    )

    # Extract genres
    movies["genres"] = movies["genres"].apply(get_names)

    # Extract keywords
    movies["keywords"] = movies["keywords"].apply(get_names)

    # Extract cast
    movies["cast"] = movies["cast"].apply(get_cast)

    # Extract director
    movies["director"] = movies["crew"].apply(get_director)

    # Handle missing overview
    movies["overview"] = movies["overview"].fillna("")

    # Combine features
    movies["combined_features"] = (
        movies["overview"] + " " +
        movies["genres"] + " " +
        movies["keywords"] + " " +
        movies["cast"] + " " +
        movies["director"]
    )

    movies["combined_features"] = (
        movies["combined_features"].fillna("")
    )

    return movies


movies = prepare_data(movies, credits)


# -----------------------------------
# CREATE MACHINE LEARNING MODEL
# -----------------------------------

@st.cache_resource
def create_model(features):

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    matrix = vectorizer.fit_transform(features)

    similarity = cosine_similarity(matrix)

    return similarity


similarity = create_model(movies["combined_features"])


# -----------------------------------
# RECOMMENDATION FUNCTION
# -----------------------------------

def recommend_movies(movie_name):

    movie_name = movie_name.lower()

    matches = movies[
        movies["title"].str.lower() == movie_name
    ]

    if matches.empty:
        return pd.DataFrame()

    movie_index = matches.index[0]

    scores = list(
        enumerate(similarity[movie_index])
    )

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    # Get top 5 similar movies
    scores = scores[1:6]

    movie_indices = [
        item[0] for item in scores
    ]

    return movies.iloc[movie_indices]


# -----------------------------------
# FETCH MOVIE POSTERS
# -----------------------------------

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_poster(movie_title):

    try:
        return get_movie_poster(movie_title)

    except Exception:
        return None


# -----------------------------------
# HEADER
# -----------------------------------

st.markdown("""
<div class="main-title">
    🎬 CineMatch
</div>

<div class="subtitle">
    Discover movies you'll love!
    <br>
    Powered by Python, Machine Learning and Streamlit
</div>
""", unsafe_allow_html=True)


st.divider()


# -----------------------------------
# MOVIE SELECTION
# -----------------------------------

st.subheader("🍿 Find Your Next Favourite Movie")

movie_list = movies["title"].dropna().unique()

selected_movie = st.selectbox(
    "Choose a movie you like:",
    sorted(movie_list)
)


# -----------------------------------
# RECOMMEND BUTTON
# -----------------------------------

if st.button("✨ Recommend Movies"):

    recommendations = recommend_movies(selected_movie)

    if recommendations.empty:

        st.error("Sorry! Movie not found.")

    else:

        st.success(
            f"Movies similar to {selected_movie}"
        )

        st.markdown("## 🎥 Recommended Movies")

        columns = st.columns(3)

        for i, (_, movie) in enumerate(
            recommendations.iterrows()
        ):

            title = movie["title"]

            year = str(movie["release_date"])[:4]

            rating = movie["vote_average"]

            genres = movie["genres"]

            overview = movie["overview"]

            # Get poster from dataset if available
            poster_url = None

            if "poster_path" in movie.index:

                poster_path = movie["poster_path"]

                if pd.notna(poster_path) and poster_path:
                    poster_url = (
                        "https://image.tmdb.org/t/p/w500"
                        + poster_path
                    )

            # Fetch poster using TMDB API
            if not poster_url:
                poster_url = fetch_poster(title)

            # Display movie card
            with columns[i % 3]:

                with st.container(border=True):

                    if poster_url:
                        st.image(
                            poster_url,
                            use_container_width=True
                        )
                    else:
                        st.info("🎬 No Poster Available")

                    st.markdown(f"### {title}")

                    st.write(f"📅 Year: {year}")

                    st.write(f"⭐ Rating: {rating}/10")

                    st.write(f"🎭 Genre: {genres}")

                    st.write(
                        overview if overview
                        else "No description available."
                    )


# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.markdown("""
<div class="footer">
    <h4>🎬 CineMatch | Movie Recommendation System</h4>
    <p>Powered by Python, Machine Learning and Streamlit</p>
    <small>
        This product uses the TMDB API but is not endorsed or certified by TMDB.
    </small>
</div>
""", unsafe_allow_html=True)
