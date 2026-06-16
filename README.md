# 🎬 Movie Recommendation System
### Built by: Pushkar Naresh Nagarmote

---

## What This Project Does
An AI-powered movie recommendation system that suggests similar movies based on what you liked.
- User selects or types a movie name
- System finds similar movies using Cosine Similarity
- Shows match percentage for each recommendation
- Real movie posters for all 30 movies
- Works in terminal AND as a web page

---

## Files in This Project
| File | Purpose |
|------|---------|
| `movie_recommender.py` | Python backend — ML model & Flask server |
| `movie_index.html` | Web UI with movie posters |
| `README.md` | This guide |

---

## How to Run

### Step 1: Install libraries (only once)
```
pip install scikit-learn pandas numpy flask
```

### Step 2A: Run as Web App
```
python movie_recommender.py
```
Open browser → **http://localhost:5002**

### Step 2B: Terminal Mode
```
python movie_recommender.py terminal
```

---

## Dataset
- **30 movies total** — 15 Bollywood + 15 Hollywood
- Each movie has: title, genre, year, language, cast, description

**Bollywood:** 3 Idiots, Dangal, PK, Bajrangi Bhaijaan, Queen, Zindagi Na Milegi Dobara, Taare Zameen Par, Dil Chahta Hai, Gully Boy, Andhadhun, Article 15, Tumbbad, Lagaan, Sholay, Kabir Singh

**Hollywood:** The Dark Knight, Inception, Interstellar, The Shawshank Redemption, Forrest Gump, The Matrix, Avengers Endgame, Parasite, Joker, Titanic, The Godfather, Fight Club, Pulp Fiction, Oppenheimer, Spider-Man No Way Home

---

## How It Works

### 1. Tags Creation
Each movie's title, genre, description, cast and language are combined into a single "tags" string.

### 2. TF-IDF Vectorization
Tags are converted into numerical vectors — words that appear frequently in one movie but rarely in others get higher scores.

### 3. Cosine Similarity
Measures the angle between two movie vectors. The smaller the angle, the more similar the movies.
- Score of 1.0 = identical
- Score of 0.0 = completely different

### 4. Recommendation
Top 6 most similar movies are returned with their match percentage and posters.

---

## Technologies Used
- **Python 3** — Core programming language
- **Pandas** — Dataset management
- **Scikit-learn** — TF-IDF + Cosine Similarity
- **Flask** — Web server
- **HTML/CSS/JS** — Frontend interface

---

## Features
- ✅ 30 movies — Bollywood + Hollywood
- ✅ Real movie posters
- ✅ Autocomplete search
- ✅ Match % similarity bar
- ✅ Language badge (Hindi/English/Korean)
- ✅ Click any result to find similar movies
- ✅ All movies listed as clickable pills
- ✅ Terminal mode support

---

## What I Learned
- How recommendation systems work (used by Netflix, Spotify)
- Content-based filtering technique
- Cosine Similarity for measuring text similarity
- TF-IDF vectorization for feature extraction
- Building end-to-end ML web applications

---

*Built by Pushkar Naresh Nagarmote*
*GitHub: github.com/PushkarNagarmote-stack*
