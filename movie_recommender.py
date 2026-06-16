# ============================================
# Movie Recommendation System
# Built by: Pushkar Naresh Nagarmote
# ============================================

from flask import Flask, request, jsonify, send_from_directory
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import sys

app = Flask(__name__)

# -----------------------------------------------
# DATASET - Bollywood + Hollywood
# -----------------------------------------------

movies_data = [
    {"title": "3 Idiots", "genre": "Comedy Drama", "year": 2009, "language": "Hindi",
     "cast": "Aamir Khan Kareena Kapoor Madhavan Sharman Joshi",
     "description": "Three friends navigate the pressures of engineering college friendship comedy education",
     "poster": "https://www.tallengestore.com/cdn/shop/products/3_Idiots_169ae206-40b7-4c28-83cd-964538827d0c.jpg?v=1582192809"},
    {"title": "Dangal", "genre": "Sports Drama", "year": 2016, "language": "Hindi",
     "cast": "Aamir Khan Fatima Sana Shaikh Sanya Malhotra",
     "description": "A former wrestler trains his daughters to become world class wrestlers sports inspiration family",
     "poster": "https://m.media-amazon.com/images/I/712b+yDoWVL._AC_UF894,1000_QL80_.jpg"},
    {"title": "PK", "genre": "Comedy Drama", "year": 2014, "language": "Hindi",
     "cast": "Aamir Khan Anushka Sharma Sanjay Dutt",
     "description": "An alien visits earth and questions religious beliefs comedy satire religion society",
     "poster": "https://upload.wikimedia.org/wikipedia/en/thumb/c/c3/PK_poster.jpg/250px-PK_poster.jpg"},
    {"title": "Bajrangi Bhaijaan", "genre": "Drama", "year": 2015, "language": "Hindi",
     "cast": "Salman Khan Kareena Kapoor Harshaali Malhotra",
     "description": "A devoted man helps a lost Pakistani girl find her way back home humanity heartwarming",
     "poster": "https://m.media-amazon.com/images/M/MV5BYzVjMjZiNGUtZjZiNy00Yzg4LWEzYzYtMmI1NDg5NWNiNjUwXkEyXkFqcGc@._V1_FMjpg_UX1000_.jpg"},
    {"title": "Queen", "genre": "Drama", "year": 2014, "language": "Hindi",
     "cast": "Kangana Ranaut Raja Kumar",
     "description": "A woman goes on her honeymoon alone and discovers herself independence women empowerment",
     "poster": "https://m.media-amazon.com/images/M/MV5BMTkwOTM1NDY3N15BMl5BanBnXkFtZTgwNzYwNzkwMTE@._V1_.jpg"},
    {"title": "Zindagi Na Milegi Dobara", "genre": "Adventure Drama", "year": 2011, "language": "Hindi",
     "cast": "Hrithik Roshan Farhan Akhtar Abhay Deol Katrina Kaif",
     "description": "Three friends go on a road trip through Spain adventure friendship life goals travel",
     "poster": "https://m.media-amazon.com/images/M/MV5BOGIzYzg5NzItNDRkYS00NmIzLTk3NzQtZWYwY2VlZDhiYWQ4XkEyXkFqcGc@._V1_.jpg"},
    {"title": "Taare Zameen Par", "genre": "Drama", "year": 2007, "language": "Hindi",
     "cast": "Aamir Khan Darsheel Safary",
     "description": "A dyslexic child struggles in school until a caring teacher recognizes his talent education",
     "poster": "https://m.media-amazon.com/images/I/611JgDfdb7L.jpg"},
    {"title": "Dil Chahta Hai", "genre": "Comedy Drama", "year": 2001, "language": "Hindi",
     "cast": "Aamir Khan Saif Ali Khan Akshaye Khanna Preity Zinta",
     "description": "Three best friends navigate love life and friendship youth coming of age comedy",
     "poster": "https://m.media-amazon.com/images/M/MV5BYjY4NzgzNTQtZDhiNi00ZGJiLWIzMWQtNDg3YzkyNTdkZjAyXkEyXkFqcGc@._V1_.jpg"},
    {"title": "Gully Boy", "genre": "Drama Music", "year": 2019, "language": "Hindi",
     "cast": "Ranveer Singh Alia Bhatt Siddhant Chaturvedi",
     "description": "A street rapper from Dharavi rises against all odds music hip hop slum dreams ambition",
     "poster": "https://m.media-amazon.com/images/M/MV5BOWFkY2M3NDctZGEzMS00M2VmLTgzMTAtZWFiNjVmZDc5NWFjXkEyXkFqcGc@._V1_FMjpg_UX1000_.jpg"},
    {"title": "Andhadhun", "genre": "Thriller", "year": 2018, "language": "Hindi",
     "cast": "Ayushmann Khurrana Tabu Radhika Apte",
     "description": "A blind pianist gets entangled in a murder mystery thriller suspense dark comedy crime",
     "poster": "https://mir-s3-cdn-cf.behance.net/project_modules/fs/96245c69898165.5b96482709d56.jpg"},
    {"title": "Article 15", "genre": "Crime Drama", "year": 2019, "language": "Hindi",
     "cast": "Ayushmann Khurrana Nassar Manoj Pahwa",
     "description": "A police officer investigates caste discrimination crime rural India social justice equality",
     "poster": "https://m.media-amazon.com/images/M/MV5BYmNlMWYzN2MtODNhOC00ZTdhLTk3NzAtNzRkMTg3MWE4ZmJhXkEyXkFqcGc@._V1_.jpg"},
    {"title": "Tumbbad", "genre": "Horror Fantasy", "year": 2018, "language": "Hindi",
     "cast": "Sohum Shah Jyoti Malshe",
     "description": "A man seeks a cursed treasure from a forgotten god horror mythology greed supernatural",
     "poster": "https://m.media-amazon.com/images/M/MV5BYmNlMWYzN2MtODNhOC00ZTdhLTk3NzAtNzRkMTg3MWE4ZmJhXkEyXkFqcGc@._V1_.jpg"},
    {"title": "Lagaan", "genre": "Sports Drama", "year": 2001, "language": "Hindi",
     "cast": "Aamir Khan Gracy Singh Rachel Shelley",
     "description": "Villagers challenge British colonizers to a cricket match historical sports patriotism",
     "poster": "https://m.media-amazon.com/images/I/61U2mIts0pL._AC_UF894,1000_QL80_.jpg"},
    {"title": "Sholay", "genre": "Action Adventure", "year": 1975, "language": "Hindi",
     "cast": "Amitabh Bachchan Dharmendra Hema Malini Jaya Bachchan",
     "description": "Two criminals are hired to capture a ruthless dacoit classic action western iconic revenge",
     "poster": "https://m.media-amazon.com/images/I/61NhAcNBC+L._AC_UF894,1000_QL80_.jpg"},
    {"title": "Kabir Singh", "genre": "Romance Drama", "year": 2019, "language": "Hindi",
     "cast": "Shahid Kapoor Kiara Advani",
     "description": "A brilliant surgeon spirals into addiction after his love romance obsession heartbreak",
     "poster": "https://m.media-amazon.com/images/I/51Hhn6+8XoL.jpg"},
    {"title": "The Dark Knight", "genre": "Action Thriller", "year": 2008, "language": "English",
     "cast": "Christian Bale Heath Ledger Aaron Eckhart Michael Caine",
     "description": "Batman faces the Joker a criminal mastermind superhero action crime thriller iconic",
     "poster": "https://rukminim2.flixcart.com/image/480/480/k8xduvk0/poster/j/m/z/medium-the-dark-knight-poster-decorative-wall-poster-wall-d-cor-original-imafqu8evqxuvfvg.jpeg?q=90"},
    {"title": "Inception", "genre": "Sci-Fi Thriller", "year": 2010, "language": "English",
     "cast": "Leonardo DiCaprio Joseph Gordon-Levitt Elliot Page Tom Hardy",
     "description": "A thief enters dreams to plant an idea mind bending sci-fi thriller heist reality",
     "poster": "https://m.media-amazon.com/images/I/61gz2gcfkAL._AC_UF894,1000_QL80_.jpg"},
    {"title": "Interstellar", "genre": "Sci-Fi Drama", "year": 2014, "language": "English",
     "cast": "Matthew McConaughey Anne Hathaway Jessica Chastain Michael Caine",
     "description": "Astronauts travel through a wormhole to find a habitable planet space time love science",
     "poster": "https://www.tallengestore.com/cdn/shop/products/18_dede6bd2-6a23-41f9-a881-bf86e6fc1d5e.jpg?v=1568967564"},
    {"title": "The Shawshank Redemption", "genre": "Drama", "year": 1994, "language": "English",
     "cast": "Tim Robbins Morgan Freeman Bob Gunton",
     "description": "A banker wrongly convicted of murder builds friendship and hope inside prison freedom",
     "poster": "https://rukmini1.flixcart.com/image/1500/1500/jr6o13k0/poster/p/n/7/medium-hope-shawshank-redemption-poster-for-room-office-13-inch-original-imafdfbysget3wb4.jpeg?q=70"},
    {"title": "Forrest Gump", "genre": "Drama Comedy", "year": 1994, "language": "English",
     "cast": "Tom Hanks Robin Wright Gary Sinise",
     "description": "A kind man witnesses historical events in America life journey love destiny",
     "poster": "https://image.tmdb.org/t/p/original/saHP97rTPS5eLmrLQEcANmKrsFl.jpg"},
    {"title": "The Matrix", "genre": "Sci-Fi Action", "year": 1999, "language": "English",
     "cast": "Keanu Reeves Laurence Fishburne Carrie-Anne Moss",
     "description": "A hacker discovers reality is a simulation artificial intelligence sci-fi action cyberpunk",
     "poster": "https://www.tallengestore.com/cdn/shop/products/28_61d38d2c-ab66-4c78-9abd-d33e07c3d462.jpg?v=1485870615"},
    {"title": "Avengers Endgame", "genre": "Action Sci-Fi", "year": 2019, "language": "English",
     "cast": "Robert Downey Jr Chris Evans Scarlett Johansson Mark Ruffalo Chris Hemsworth",
     "description": "Superheroes assemble to reverse Thanos snap Marvel action superhero epic time travel",
     "poster": "https://m.media-amazon.com/images/I/91EmWoPK3+L.jpg"},
    {"title": "Parasite", "genre": "Thriller Drama", "year": 2019, "language": "Korean",
     "cast": "Song Kang-ho Lee Sun-kyun Cho Yeo-jeong Choi Woo-shik",
     "description": "A poor family infiltrates a wealthy household class divide thriller dark humor Oscar winner",
     "poster": "https://m.media-amazon.com/images/I/81-rG+CAzuL._AC_UF894,1000_QL80_.jpg"},
    {"title": "Joker", "genre": "Drama Thriller", "year": 2019, "language": "English",
     "cast": "Joaquin Phoenix Robert De Niro Zazie Beetz",
     "description": "A failed comedian descends into madness psychological thriller dark comic book origin",
     "poster": "https://m.media-amazon.com/images/I/81V0EHAIX+L._AC_UF894,1000_QL80_.jpg"},
    {"title": "Titanic", "genre": "Romance Drama", "year": 1997, "language": "English",
     "cast": "Leonardo DiCaprio Kate Winslet Billy Zane",
     "description": "A love story aboard the ill-fated Titanic ship romance tragedy disaster",
     "poster": "https://rukminim2.flixcart.com/image/480/640/kpmy8i80/painting/c/w/9/13-5-bag-pf-0172-braj-art-gallery-original-imag3u6f7duvh5hg.jpeg?q=90"},
    {"title": "The Godfather", "genre": "Crime Drama", "year": 1972, "language": "English",
     "cast": "Marlon Brando Al Pacino James Caan Robert Duvall",
     "description": "The powerful Corleone mafia family crime power loyalty family drama classic",
     "poster": "https://m.media-amazon.com/images/I/61k7Mx2IjzL.jpg"},
    {"title": "Fight Club", "genre": "Drama Thriller", "year": 1999, "language": "English",
     "cast": "Brad Pitt Edward Norton Helena Bonham Carter",
     "description": "An insomniac forms an underground fight club psychological thriller identity chaos",
     "poster": "https://m.media-amazon.com/images/I/71o1aRN1FJL._AC_UF894,1000_QL80_.jpg"},
    {"title": "Pulp Fiction", "genre": "Crime Drama", "year": 1994, "language": "English",
     "cast": "John Travolta Uma Thurman Samuel L Jackson",
     "description": "Interconnected crime stories in Los Angeles nonlinear narrative dark humor Tarantino",
     "poster": "https://rukmini1.flixcart.com/image/1500/1500/xif0q/poster/r/q/v/medium-pulp-fiction-a-framed-poster-for-room-office-10x13-inch-original-imahbckagmwmcsc9.jpeg?q=70"},
    {"title": "Oppenheimer", "genre": "Drama History", "year": 2023, "language": "English",
     "cast": "Cillian Murphy Emily Blunt Matt Damon Robert Downey Jr",
     "description": "The story of Oppenheimer and the atomic bomb history science war moral dilemma",
     "poster": "https://m.media-amazon.com/images/I/61etSDPZjsL._AC_UF894,1000_QL80_.jpg"},
    {"title": "Spider-Man No Way Home", "genre": "Action Sci-Fi", "year": 2021, "language": "English",
     "cast": "Tom Holland Zendaya Benedict Cumberbatch Willem Dafoe",
     "description": "Spider-Man multiverse chaos superhero action Marvel Doctor Strange",
     "poster": "https://preview.redd.it/new-poster-for-the-spider-man-no-way-home-re-release-v0-wsx5cmsej9j91.jpg?width=1080&crop=smart&auto=webp&s=2fd8e9d0eb73b0f6eb5b8f93e2f78c08d3e8960e"},
]

# -----------------------------------------------
# BUILD MODEL
# -----------------------------------------------

df = pd.DataFrame(movies_data)
df['tags'] = (
    df['title'] + " " + df['genre'] + " " +
    df['description'] + " " + df['cast'] + " " + df['language']
).str.lower()

vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
tfidf_matrix = vectorizer.fit_transform(df['tags'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

print(f"✅ Movie Recommendation System ready!")
print(f"📽️  Total movies: {len(df)}")

# -----------------------------------------------
# RECOMMENDATION
# -----------------------------------------------

def get_recommendations(movie_title, num=6):
    movie_title_lower = movie_title.lower().strip()
    matches = df[df['title'].str.lower().str.contains(movie_title_lower)]
    if matches.empty:
        return None, None, []
    idx = matches.index[0]
    matched_title = df.loc[idx, 'title']
    matched_year = int(df.loc[idx, 'year'])
    sim_scores = sorted(enumerate(cosine_sim[idx]), key=lambda x: x[1], reverse=True)
    sim_scores = [s for s in sim_scores if s[0] != idx][:num]
    recs = []
    for i, score in sim_scores:
        recs.append({
            "title": df.loc[i, 'title'],
            "genre": df.loc[i, 'genre'],
            "year": int(df.loc[i, 'year']),
            "language": df.loc[i, 'language'],
            "similarity": round(float(score) * 100, 1),
            "poster": df.loc[i, 'poster'] if 'poster' in df.columns else "",
        })
    return matched_title, matched_year, recs

# -----------------------------------------------
# ROUTES
# -----------------------------------------------

@app.route("/")
def index():
    return send_from_directory(".", "movie_index.html")

@app.route("/movies", methods=["GET"])
def get_movies():
    return jsonify({"movies": df['title'].tolist()})

@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.get_json()
    movie_title = data.get("movie", "").strip()
    if not movie_title:
        return jsonify({"error": "Please enter a movie name!"})
    matched_title, matched_year, recs = get_recommendations(movie_title)
    if matched_title is None:
        return jsonify({"error": f"Movie '{movie_title}' not found! Try another title."})
    searched_poster = df.loc[df['title'] == matched_title, 'poster'].values[0] if 'poster' in df.columns else ""
    return jsonify({
        "searched": matched_title,
        "searched_year": matched_year,
        "searched_poster": searched_poster,
        "recommendations": recs,
        "total": len(recs)
    })

# -----------------------------------------------
# TERMINAL MODE
# -----------------------------------------------

def terminal_mode():
    print("=" * 55)
    print("  Movie Recommender — Pushkar Naresh Nagarmote")
    print("  Type 'list' to see all movies | 'quit' to exit")
    print("=" * 55)
    while True:
        user_input = input("\nEnter movie name: ").strip()
        if user_input.lower() in ["quit", "exit"]: break
        if user_input.lower() == "list":
            for i, t in enumerate(df['title'].tolist(), 1):
                print(f"  {i}. {t}")
            continue
        if not user_input: continue
        matched, year, recs = get_recommendations(user_input)
        if not matched:
            print("Movie not found! Type 'list' to see available movies.")
            continue
        print(f"\n{'='*45}")
        print(f"Because you liked: {matched}")
        print(f"{'='*45}")
        for i, r in enumerate(recs, 1):
            print(f"{i}. {r['title']} ({r['year']}) — {r['genre']} | Match: {r['similarity']}%")

# -----------------------------------------------
# RUN
# -----------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "terminal":
        terminal_mode()
    else:
        print("🎬 Movie Recommender starting at http://localhost:5002")
        app.run(debug=True, port=5002)
