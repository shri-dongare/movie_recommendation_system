import pandas as pd
import numpy as np
import pickle
from ast import literal_eval
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("Loading TMDB 5000 dataset...")
movies = pd.read_csv("data/tmdb_5000_movies.csv")
credits = pd.read_csv("data/tmdb_5000_credits.csv")

# Merge on title and ensure clean unique records
df = movies.merge(credits, on="title")
df = df.drop_duplicates(subset=['id']).reset_index(drop=True)

# Rename column


df.dropna(subset=['overview', 'title'], inplace=True)
df = df.reset_index(drop=True)

df['vote_average'] = df['vote_average'].fillna(7.0)
df['runtime'] = df['runtime'].fillna(120)

ps = PorterStemmer()

def parse_genres(obj):
    try:
        return [i['name'] for i in literal_eval(obj)]
    except:
        return []

def parse_keywords(obj):
    try:
        return [i['name'] for i in literal_eval(obj)]
    except:
        return []

def parse_cast(obj):
    try:
        return [i['name'] for i in literal_eval(obj)[:4]]
    except:
        return []

def parse_director(obj):
    try:
        for i in literal_eval(obj):
            if i.get('job') == 'Director':
                return i['name']
        return ""
    except:
        return ""

def format_runtime(minutes):
    try:
        m = int(minutes)
        hours = m // 60
        mins = m % 60
        if hours > 0:
            return f"{hours}h {mins:02d}m"
        return f"{mins}m"
    except:
        return "2h"

def extract_year(date_str):
    try:
        if pd.isna(date_str) or not date_str:
            return 2020
        return int(str(date_str).split('-')[0])
    except:
        return 2020

print("Extracting metadata...")
df['parsed_genres'] = df['genres'].apply(parse_genres)
df['parsed_keywords'] = df['keywords'].apply(parse_keywords)
df['parsed_cast'] = df['cast'].apply(parse_cast)
df['parsed_director'] = df['crew'].apply(parse_director)
df['release_year'] = df['release_date'].apply(extract_year)
df['runtime_str'] = df['runtime'].apply(format_runtime)

# Generate real TMDB image URLs

# Prepare text tags for ML content-based filtering
def create_tags(row):
    overview_words = str(row['overview']).split()
    genres_cleaned = [g.replace(" ", "") for g in row['parsed_genres']]
    keywords_cleaned = [k.replace(" ", "") for k in row['parsed_keywords']]
    cast_cleaned = [c.replace(" ", "") for c in row['parsed_cast']]
    director_cleaned = [row['parsed_director'].replace(" ", "")] if row['parsed_director'] else []
    
    tags_list = overview_words + genres_cleaned + keywords_cleaned + cast_cleaned + director_cleaned
    return " ".join(tags_list)

print("Building feature tags...")
df['tags'] = df.apply(create_tags, axis=1)

def stem(text):
    return " ".join([ps.stem(word) for word in text.split()])

print("Stemming tags...")
df['stemmed_tags'] = df['tags'].apply(stem)

# Build CountVectorizer and Cosine Similarity Matrix
print("Building CountVectorizer & Cosine Similarity Matrix...")
cv = CountVectorizer(max_features=5000, stop_words='english')
vector = cv.fit_transform(df['stemmed_tags']).toarray()
similarity = cosine_similarity(vector)

# Clean DataFrame to save in model/movie_list.pkl
processed_df = pd.DataFrame({
    'movie_id': df['id'],
    'title': df['title'],
    'overview': df['overview'],
    'genres': df['parsed_genres'],
    'keywords': df['parsed_keywords'],
    'cast': df['parsed_cast'],
    'director': df['parsed_director'],
    'vote_average': df['vote_average'],
    'release_year': df['release_year'],
    'runtime': df['runtime_str'],
    'popularity': df['popularity'],
    'tags': df['stemmed_tags']
})
print("Saving models to pickle files...")
pickle.dump(processed_df, open('model/movie_list.pkl', 'wb'))
pickle.dump(similarity, open('model/similarity.pkl', 'wb'))
pickle.dump(cv, open('model/vectorizer.pkl', 'wb'))

print(f"Successfully processed {len(processed_df)} movies!")