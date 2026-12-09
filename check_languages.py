
import pandas as pd

# Load movie dataset
movies = pd.read_csv("tmdb_5000_movies.csv")

# Count movies by original language
language_counts = movies["original_language"].value_counts()

print("Total Movies:", len(movies))

print("\nMovies by Language:")
print(language_counts.head(15))

# Filter Tamil movies
tamil_movies = movies[
    movies["original_language"] == "ta"
]

print("\nTotal Tamil Movies:", len(tamil_movies))

print("\nTamil Movie Titles:")
print(tamil_movies["title"].to_string(index=False))
