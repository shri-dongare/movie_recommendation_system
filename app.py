from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

print("Loading movie model and similarity matrix...")
movies_df = pickle.load(open('model/movie_list.pkl', 'rb'))
similarity = pickle.load(open('model/similarity.pkl', 'rb'))
print(f"Loaded {len(movies_df)} movies into memory.")

def movie_to_dict(row):
    return {
        'id': int(row['movie_id']),
        'title': str(row['title']),
        'overview': str(row['overview']),
        'genres': row['genres'] if isinstance(row['genres'], list) else [],
        'cast': row['cast'] if isinstance(row['cast'], list) else [],
        'director': str(row['director']),
        'vote_average': float(row['vote_average']),
        'release_year': int(row['release_year']),
        'runtime': str(row['runtime']),
        'popularity': float(row['popularity'])
    }

def get_recommendations_by_id(movie_id, top_n=6):
    try:
        idx_matches = movies_df.index[movies_df['movie_id'] == movie_id].tolist()
        if not idx_matches:
            return []
        movie_idx = idx_matches[0]
        distances = similarity[movie_idx]
        sim_indices = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:top_n+1]
        
        recs = []
        for i in sim_indices:
            row = movies_df.iloc[i[0]]
            recs.append(movie_to_dict(row))
        return recs
    except Exception as e:
        print("Recommendation error:", e)
        return []

def get_recommendations_by_title(title_query, top_n=6):
    try:
        matches = movies_df[movies_df['title'].str.lower() == title_query.lower()]
        if matches.empty:
            matches = movies_df[movies_df['title'].str.lower().str.contains(title_query.lower())]
        if matches.empty:
            return []
        movie_idx = matches.index[0]
        distances = similarity[movie_idx]
        sim_indices = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:top_n+1]
        
        recs = []
        for i in sim_indices:
            row = movies_df.iloc[i[0]]
            recs.append(movie_to_dict(row))
        return recs
    except Exception as e:
        print("Recommendation by title error:", e)
        return []


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/init', methods=['GET'])
def api_init():
    # Hero movies (top popular with high ratings)
    hero_df = movies_df.sort_values(by=['popularity', 'vote_average'], ascending=[False, False]).head(10)
    hero_movies = [movie_to_dict(row) for _, row in hero_df.iterrows()]

    # Trending Now
    trending_df = movies_df.sort_values(by='popularity', ascending=False).head(12)
    trending_movies = [movie_to_dict(row) for _, row in trending_df.iterrows()]

    # Top Rated
    top_df = movies_df[movies_df['vote_average'] >= 7.5].sort_values(by=['vote_average', 'popularity'], ascending=[False, False]).head(12)
    top_movies = [movie_to_dict(row) for _, row in top_df.iterrows()]

    # New Releases
    new_df = movies_df.sort_values(by=['release_year', 'popularity'], ascending=[False, False]).head(12)
    new_movies = [movie_to_dict(row) for _, row in new_df.iterrows()]

    # Genres Helper
    def get_by_genre(genre_name, limit=12):
        mask = movies_df['genres'].apply(lambda gl: genre_name in gl if isinstance(gl, list) else False)
        filtered = movies_df[mask].sort_values(by='popularity', ascending=False).head(limit)
        return [movie_to_dict(row) for _, row in filtered.iterrows()]

    scifi_movies = get_by_genre('Sci-Fi')
    action_movies = get_by_genre('Action')
    drama_movies = get_by_genre('Drama')
    comedy_movies = get_by_genre('Comedy')
    thriller_movies = get_by_genre('Thriller')
    adventure_movies = get_by_genre('Adventure')
    animation_movies = get_by_genre('Animation')

    return jsonify({
        'hero': hero_movies,
        'rows': [
            {'id': 'trending', 'title': 'Trending Now', 'movies': trending_movies},
            {'id': 'top_rated', 'title': 'Top Rated Masterpieces', 'movies': top_movies},
            {'id': 'new_releases', 'title': 'Recent Releases', 'movies': new_movies},
            {'id': 'scifi', 'title': '🔴 Sci-Fi & Technology', 'movies': scifi_movies},
            {'id': 'action', 'title': '⚡ Action & High Voltage Thrills', 'movies': action_movies},
            {'id': 'drama', 'title': '🎭 Drama & Deep Emotion', 'movies': drama_movies},
            {'id': 'comedy', 'title': '😂 Comedy & Laughs', 'movies': comedy_movies},
            {'id': 'thriller', 'title': '🕵️ Suspense & Thrillers', 'movies': thriller_movies},
            {'id': 'animation', 'title': '🎨 Animation & Imagination', 'movies': animation_movies},
            {'id': 'adventure', 'title': '🌍 Epic Adventures', 'movies': adventure_movies}
        ]
    })


@app.route('/api/movie/<int:movie_id>', methods=['GET'])
def api_movie_detail(movie_id):
    matches = movies_df[movies_df['movie_id'] == movie_id]
    if matches.empty:
        return jsonify({'error': 'Movie not found'}), 404
    
    movie = movie_to_dict(matches.iloc[0])
    recommendations = get_recommendations_by_id(movie_id, top_n=8)
    
    return jsonify({
        'movie': movie,
        'recommendations': recommendations
    })


@app.route('/api/recommend', methods=['GET', 'POST'])
def api_recommend():
    if request.method == 'POST':
        data = request.get_json(silent=True) or request.form
        title = data.get('movie') or data.get('title') or data.get('movie_title')
        movie_id = data.get('movie_id')
    else:
        title = request.args.get('movie') or request.args.get('title')
        movie_id = request.args.get('movie_id')

    if movie_id:
        try:
            movie_id = int(movie_id)
            recs = get_recommendations_by_id(movie_id, top_n=10)
            return jsonify({'recommendations': recs})
        except ValueError:
            pass

    if title:
        recs = get_recommendations_by_title(title, top_n=10)
        return jsonify({'recommendations': recs})

    return jsonify({'error': 'Please provide a movie title or movie_id'}), 400


@app.route('/api/search', methods=['GET'])
def api_search():
    query = request.args.get('q', '').strip().lower()
    if not query:
        return jsonify({'results': []})

    # Search in title, genres, cast, director, overview
    def matches_query(row):
        if query in str(row['title']).lower():
            return True
        if query in str(row['overview']).lower():
            return True
        if query in str(row['director']).lower():
            return True
        if isinstance(row['genres'], list) and any(query in g.lower() for g in row['genres']):
            return True
        if isinstance(row['cast'], list) and any(query in c.lower() for c in row['cast']):
            return True
        return False

    mask = movies_df.apply(matches_query, axis=1)
    results_df = movies_df[mask].sort_values(by='popularity', ascending=False).head(36)
    results = [movie_to_dict(row) for _, row in results_df.iterrows()]

    return jsonify({
        'query': query,
        'count': len(results),
        'results': results
    })


@app.route('/api/top_picks', methods=['POST'])
def api_top_picks():
    data = request.get_json(silent=True) or {}
    liked_genres = data.get('liked_genres', {}) # dict of {genre_name: count}
    
    if not liked_genres:
        top_df = movies_df.sort_values(by=['popularity', 'vote_average'], ascending=[False, False]).head(10)
        return jsonify({'picks': [movie_to_dict(r) for _, r in top_df.iterrows()]})

    # Score movies by liked genre weights + vote_average
    def score_movie(row):
        g_score = sum(liked_genres.get(g, 0) for g in row['genres']) if isinstance(row['genres'], list) else 0
        return g_score * 2.0 + float(row['vote_average']) / 10.0 + float(row['popularity']) / 100.0

    scores = movies_df.apply(score_movie, axis=1)
    top_indices = scores.sort_values(ascending=False).head(10).index
    picks = [movie_to_dict(movies_df.iloc[idx]) for idx in top_indices]

    return jsonify({'picks': picks})


if __name__ == '__main__':
    app.run(debug=True, port=5000)