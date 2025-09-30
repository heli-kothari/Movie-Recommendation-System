import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse.linalg import svds
import warnings
warnings.filterwarnings('ignore')

class MovieRecommender:
    def __init__(self):
        self.movies_df = None
        self.ratings_df = None
        self.user_movie_matrix = None
        self.content_similarity = None
        self.user_predictions = None
        
    def load_data(self, movies_path=None, ratings_path=None):
        if movies_path and ratings_path:
            self.movies_df = pd.read_csv(movies_path)
            self.ratings_df = pd.read_csv(ratings_path)
        else:
            # Generate sample data for demonstration
            self.movies_df, self.ratings_df = self._generate_sample_data()
        
        print(f"Loaded {len(self.movies_df)} movies and {len(self.ratings_df)} ratings")
        return self
    
    def _generate_sample_data(self):
        movies = pd.DataFrame({
            'movieId': range(1, 21),
            'title': [
                'The Shawshank Redemption', 'The Godfather', 'The Dark Knight',
                'Pulp Fiction', 'Forrest Gump', 'Inception', 'The Matrix',
                'Goodfellas', 'The Silence of the Lambs', 'Saving Private Ryan',
                'Interstellar', 'The Green Mile', 'Parasite', 'Gladiator',
                'The Departed', 'Whiplash', 'The Prestige', 'The Lion King',
                'Back to the Future', 'Star Wars'
            ],
            'genres': [
                'Drama', 'Crime|Drama', 'Action|Crime|Drama', 'Crime|Drama',
                'Drama|Romance', 'Action|Sci-Fi|Thriller', 'Action|Sci-Fi',
                'Crime|Drama', 'Crime|Drama|Thriller', 'Drama|War',
                'Adventure|Drama|Sci-Fi', 'Crime|Drama', 'Comedy|Drama|Thriller',
                'Action|Adventure|Drama', 'Crime|Drama|Thriller', 'Drama|Music',
                'Drama|Mystery|Sci-Fi', 'Animation|Adventure|Drama', 
                'Adventure|Comedy|Sci-Fi', 'Action|Adventure|Fantasy'
            ],
            'description': [
                'Two imprisoned men bond over years finding redemption',
                'Aging patriarch of crime dynasty transfers control to son',
                'Batman must accept greatest psychological and physical tests',
                'Lives of two mob hitmen, a boxer, and pair of diner bandits',
                'Man with low IQ witnesses and influences several historical events',
                'Thief who steals secrets through dream-sharing technology',
                'Computer hacker learns reality as he knows it is simulation',
                'Story of Henry Hill and his life in the mob',
                'FBI trainee seeks help of incarcerated cannibal killer',
                'Captain leads his squad behind enemy lines to rescue a soldier',
                'Team of explorers travel through a wormhole in space',
                'Death row corrections officer witnesses supernatural events',
                'Greed and class discrimination threaten a family',
                'Roman general seeks to avenge the murder of his family',
                'Undercover cop and mole try to identify each other',
                'Young drummer at music conservatory under abusive instructor',
                'Two stage magicians engage in competitive rivalry',
                'Lion prince flees his kingdom only to learn true destiny',
                'Teenager is accidentally sent thirty years into the past',
                'Luke Skywalker joins forces to rescue princess'
            ]
        })
        
        # Generate ratings (userId, movieId, rating)
        np.random.seed(42)
        n_users = 100
        n_ratings = 2000
        
        ratings = pd.DataFrame({
            'userId': np.random.randint(1, n_users + 1, n_ratings),
            'movieId': np.random.randint(1, 21, n_ratings),
            'rating': np.random.choice([1, 2, 3, 4, 5], n_ratings, 
                                      p=[0.05, 0.1, 0.2, 0.35, 0.3])
        })
        
        # Remove duplicates
        ratings = ratings.drop_duplicates(subset=['userId', 'movieId'])
        
        return movies, ratings
    
    def prepare_collaborative_filtering(self):
        # Create user-movie matrix
        self.user_movie_matrix = self.ratings_df.pivot_table(
            index='userId',
            columns='movieId',
            values='rating'
        ).fillna(0)
        
        print(f"User-Movie Matrix shape: {self.user_movie_matrix.shape}")
        
        # Perform SVD (Singular Value Decomposition)
        matrix = self.user_movie_matrix.values
        mean = np.mean(matrix, axis=1)
        matrix_normalized = matrix - mean.reshape(-1, 1)
        
        # SVD with k factors
        k = min(15, min(matrix.shape) - 1)
        U, sigma, Vt = svds(matrix_normalized, k=k)
        
        sigma = np.diag(sigma)
        self.user_predictions = np.dot(np.dot(U, sigma), Vt) + mean.reshape(-1, 1)
        self.user_predictions_df = pd.DataFrame(
            self.user_predictions,
            columns=self.user_movie_matrix.columns,
            index=self.user_movie_matrix.index
        )
        
        print("Collaborative filtering model prepared!")
        return self
    
    def prepare_content_based_filtering(self):
        # Combine genres and description for content features
        self.movies_df['content'] = (
            self.movies_df['genres'].str.replace('|', ' ') + ' ' +
            self.movies_df['description']
        )
        
        # Create TF-IDF matrix
        tfidf = TfidfVectorizer(stop_words='english', max_features=100)
        tfidf_matrix = tfidf.fit_transform(self.movies_df['content'])
        
        # Calculate cosine similarity between movies
        self.content_similarity = cosine_similarity(tfidf_matrix, tfidf_matrix)
        
        print("Content-based filtering model prepared!")
        return self
    
    def get_collaborative_recommendations(self, user_id, n=5):
        if user_id not in self.user_predictions_df.index:
            return f"User {user_id} not found in the system"
        
        # Get user's predicted ratings
        user_pred = self.user_predictions_df.loc[user_id]
        
        # Get movies user hasn't rated
        user_ratings = self.user_movie_matrix.loc[user_id]
        unrated = user_ratings[user_ratings == 0].index
        
        # Get top predictions for unrated movies
        recommendations = user_pred[unrated].sort_values(ascending=False).head(n)
        
        # Get movie details
        rec_movies = self.movies_df[self.movies_df['movieId'].isin(recommendations.index)]
        rec_movies = rec_movies.copy()
        rec_movies['predicted_rating'] = rec_movies['movieId'].map(recommendations)
        
        return rec_movies[['title', 'genres', 'predicted_rating']].sort_values(
            'predicted_rating', ascending=False
        )
    
    def get_content_based_recommendations(self, movie_title, n=5):
        # Find movie index
        movie_idx = self.movies_df[self.movies_df['title'] == movie_title].index
        
        if len(movie_idx) == 0:
            return f"Movie '{movie_title}' not found"
        
        movie_idx = movie_idx[0]
        
        # Get similarity scores
        sim_scores = list(enumerate(self.content_similarity[movie_idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top n similar movies (excluding the movie itself)
        sim_scores = sim_scores[1:n+1]
        movie_indices = [i[0] for i in sim_scores]
        similarity_scores = [i[1] for i in sim_scores]
        
        # Get movie details
        recommendations = self.movies_df.iloc[movie_indices].copy()
        recommendations['similarity_score'] = similarity_scores
        
        return recommendations[['title', 'genres', 'similarity_score']]
    
    def get_hybrid_recommendations(self, user_id, n=5, alpha=0.5):
        if user_id not in self.user_predictions_df.index:
            return f"User {user_id} not found"
        
        # Get user's top rated movie for content-based
        user_ratings = self.ratings_df[self.ratings_df['userId'] == user_id]
        if len(user_ratings) == 0:
            return self.get_collaborative_recommendations(user_id, n)
        
        top_movie_id = user_ratings.nlargest(1, 'rating')['movieId'].values[0]
        top_movie = self.movies_df[self.movies_df['movieId'] == top_movie_id]['title'].values[0]
        
        # Get both types of recommendations
        collab_recs = self.get_collaborative_recommendations(user_id, n*2)
        content_recs = self.get_content_based_recommendations(top_movie, n*2)
        
        if isinstance(collab_recs, str) or isinstance(content_recs, str):
            return "Unable to generate hybrid recommendations"
        
        # Normalize scores
        collab_recs['score'] = (
            (collab_recs['predicted_rating'] - collab_recs['predicted_rating'].min()) /
            (collab_recs['predicted_rating'].max() - collab_recs['predicted_rating'].min())
        ) * alpha
        
        content_recs['score'] = (
            (content_recs['similarity_score'] - content_recs['similarity_score'].min()) /
            (content_recs['similarity_score'].max() - content_recs['similarity_score'].min())
        ) * (1 - alpha)
        
        # Combine recommendations
        hybrid = pd.concat([
            collab_recs[['title', 'genres', 'score']],
            content_recs[['title', 'genres', 'score']]
        ]).groupby('title').agg({'genres': 'first', 'score': 'sum'}).reset_index()
        
        return hybrid.sort_values('score', ascending=False).head(n)
    
    def evaluate_model(self, test_size=0.2):
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import mean_squared_error
        
        # Split data
        train, test = train_test_split(self.ratings_df, test_size=test_size, random_state=42)
        
        # Create training matrix
        train_matrix = train.pivot_table(
            index='userId',
            columns='movieId',
            values='rating'
        ).fillna(0)
        
        # Predict on test set
        predictions = []
        actuals = []
        
        for _, row in test.iterrows():
            user_id = row['userId']
            movie_id = row['movieId']
            
            if user_id in self.user_predictions_df.index and movie_id in self.user_predictions_df.columns:
                pred = self.user_predictions_df.loc[user_id, movie_id]
                predictions.append(pred)
                actuals.append(row['rating'])
        
        rmse = np.sqrt(mean_squared_error(actuals, predictions))
        print(f"Model RMSE: {rmse:.4f}")
        return rmse


# Example usage
if __name__ == "__main__":
    # Initialize recommender
    recommender = MovieRecommender()
    
    # Load data (uses sample data if no paths provided)
    recommender.load_data()
    
    # Prepare both models
    recommender.prepare_collaborative_filtering()
    recommender.prepare_content_based_filtering()
    
    print("\n" + "="*70)
    print("COLLABORATIVE FILTERING RECOMMENDATIONS")
    print("="*70)
    user_id = 1
    print(f"\nTop 5 recommendations for User {user_id}:")
    print(recommender.get_collaborative_recommendations(user_id, n=5))
    
    print("\n" + "="*70)
    print("CONTENT-BASED FILTERING RECOMMENDATIONS")
    print("="*70)
    movie = "The Shawshank Redemption"
    print(f"\nMovies similar to '{movie}':")
    print(recommender.get_content_based_recommendations(movie, n=5))
    
    print("\n" + "="*70)
    print("HYBRID RECOMMENDATIONS")
    print("="*70)
    print(f"\nHybrid recommendations for User {user_id}:")
    print(recommender.get_hybrid_recommendations(user_id, n=5))
    
    print("\n" + "="*70)
    print("MODEL EVALUATION")
    print("="*70)
    recommender.evaluate_model()
