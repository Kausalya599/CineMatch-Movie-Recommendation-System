
import os
import requests
from dotenv import load_dotenv

# Load API token from .env file
load_dotenv()

TMDB_TOKEN = os.getenv("TMDB_ACCESS_TOKEN")

def get_movie_poster(movie_name):

    if not TMDB_TOKEN:
        print("TMDB token not found!")
        return None

    url = "https://api.themoviedb.org/3/search/movie"

    headers = {
        "accept": "application/json",
        "Authorization": f"Bearer {TMDB_TOKEN}"
    }

    params = {
        "query": movie_name
    }

    response = requests.get(
        url,
        headers=headers,
        params=params,
        timeout=10
    )

    if response.status_code == 200:
        data = response.json()

        if data["results"]:
            poster_path = data["results"][0]["poster_path"]

            if poster_path:
                return (
                    "https://image.tmdb.org/t/p/w500"
                    + poster_path
                )

    return None

if __name__ == "__main__":
    poster = get_movie_poster("Interstellar")

    if poster:
        print("TMDB API connected successfully!")
        print("Poster URL:", poster)
    else:
        print("Poster not found. Check your API token.")