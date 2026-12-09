
# 🎬 CineMatch – Movie Recommendation System

A content-based movie recommendation system built using Python, Machine Learning, Streamlit and TMDB API. CineMatch helps users discover movies similar to their favourite movies.

## ✨ Features

- 🎥 Movie recommendations based on content similarity.
- 🧠 Machine Learning using TF-IDF Vectorization.
- 📊 Cosine Similarity for finding similar movies.
- 🖼️ Movie posters fetched using TMDB API.
- ⭐ Displays movie ratings, genres, release years and descriptions.
- 💻 Interactive web interface using Streamlit.

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- TMDB API
- TF-IDF Vectorization
- Cosine Similarity

## 📂 Project Structure

MovieRecommendationSystem/
│
├── app.py
├── recommender.py
├── tmdb.py
├── check_languages.py
├── requirements.txt
├── tmdb_5000_movies.csv
├── tmdb_5000_credits.csv
├── .gitignore
└── README.md

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Kausalya599/CineMatch-Movie-Recommendation-System.git
```

### 2. Navigate to the project folder

```bash
cd CineMatch-Movie-Recommendation-System
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure TMDB API

Create a `.env` file in the project folder and add your TMDB API Read Access Token:

```env
TMDB_ACCESS_TOKEN=your_tmdb_access_token
```

Never upload your `.env` file or share your API token publicly.

### 7. Run the application

```bash
python -m streamlit run app.py
```

## 🧠 How It Works

1. Movie information is loaded from the TMDB 5000 Movies and Credits datasets.
2. Genres, keywords, cast and director information are extracted.
3. Movie features are combined into a single text representation.
4. TF-IDF converts the text features into numerical vectors.
5. Cosine Similarity calculates similarities between movies.
6. The system recommends the top 5 similar movies.
7. TMDB API retrieves movie posters for display.

## 📊 Dataset

TMDB 5000 Movie Dataset.

The project uses:
- tmdb_5000_movies.csv
- tmdb_5000_credits.csv

## 👩‍💻 Developer

**Kausalya T**

B.Tech – Computer Science and Engineering  
Specialization: Cyber Security

## 🙏 Acknowledgements

Movie poster images and movie search data are provided through the TMDB API.

This product uses the TMDB API but is not endorsed or certified by TMDB.



## 📸 Application Screenshots

### 🏠 Homepage
![CineMatch Homepage](screenshots/homepage.png)

### 🎬 Movie Recommendations
![Movie Recommendations](screenshots/recommendations.png)

### ⭐ Movie Details
![Movie Details](screenshots/movie-details.png)
