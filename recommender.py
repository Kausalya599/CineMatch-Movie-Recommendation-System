



import pandas as pd
import ast

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==================================
# 1. Load datasets
# ==================================

movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")

print("Movies:", movies.shape)
print("Credits:", credits.shape)


# ==================================
# 2. Extract genres
# ==================================

def get_genres(genre_data):
    try:
        genres = ast.literal_eval(genre_data)
        return " ".join(genre["name"] for genre in genres)
    except (ValueError, TypeError):
        return ""


# ==================================
# 3. Extract keywords
# ==================================

def get_keywords(keyword_data):
    try:
        keywords = ast.literal_eval(keyword_data)
        return " ".join(
            keyword["name"] for keyword in keywords
        )
    except (ValueError, TypeError):
        return ""


# ==================================
# 4. Extract top 3 actors
# ==================================

def get_cast(cast_data):
    try:
        cast = ast.literal_eval(cast_data)
        return " ".join(
            actor["name"] for actor in cast[:3]
        )
    except (ValueError, TypeError):
        return ""


# ==================================
# 5. Extract director
# ==================================

def get_director(crew_data):
    try:
        crew = ast.literal_eval(crew_data)

        for person in crew:
            if person["job"] == "Director":
                return person["name"]

        return ""

    except (ValueError, TypeError):
        return ""


# ==================================
# 6. Clean missing values
# ==================================

movies["overview"] = movies["overview"].fillna("")
movies["genres"] = movies["genres"].fillna("[]")
movies["keywords"] = movies["keywords"].fillna("[]")

credits["cast"] = credits["cast"].fillna("[]")
credits["crew"] = credits["crew"].fillna("[]")


# ==================================
# 7. Extract movie features
# ==================================

movies["genres_text"] = movies["genres"].apply(get_genres)

movies["keywords_text"] = movies["keywords"].apply(get_keywords)

credits["cast"] = credits["cast"].apply(get_cast)

credits["crew"] = credits["crew"].apply(get_director)

# Rename crew column without inplace
credits = credits.rename(
    columns={"crew": "director"}
)


# ==================================
# 8. Merge movies and credits
# ==================================

movies = movies.merge(
    credits[["movie_id", "cast", "director"]],
    left_on="id",
    right_on="movie_id",
    how="left"
)

movies["cast"] = movies["cast"].fillna("")
movies["director"] = movies["director"].fillna("")

print("\nMerged Dataset Shape:")
print(movies.shape)


# ==================================
# 9. Combine all movie features
# ==================================

movies["combined_features"] = (
    movies["overview"] + " " +
    movies["genres_text"] + " " +
    movies["keywords_text"] + " " +
    movies["cast"] + " " +
    movies["director"]
)

print("\nCombined Features Example:")
print(movies[["title", "combined_features"]].head(3))


# ==================================
# 10. Convert text into TF-IDF vectors
# ==================================

tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(
    movies["combined_features"]
)

print("\nTF-IDF Matrix Shape:", tfidf_matrix.shape)


# ==================================
# 11. Recommendation function
# ==================================

def recommend_movies(movie_title, number=5):

    matches = movies[
        movies["title"].str.lower() == movie_title.lower()
    ]

    if matches.empty:
        print("Movie not found. Please check the title.")
        return

    movie_index = matches.index[0]

    similarity_scores = cosine_similarity(
        tfidf_matrix[movie_index],
        tfidf_matrix
    ).flatten()

    similar_movies = similarity_scores.argsort()[::-1]

    print("\nRecommended Movies for:", movie_title)
    print("-" * 40)

    count = 0

    for index in similar_movies:

        if index == movie_index:
            continue

        print(movies.iloc[index]["title"])

        count += 1

        if count == number:
            break


# ==================================
# 12. Get user input
# ==================================

movie_name = input("\nEnter a movie you like: ")

recommend_movies(movie_name)
