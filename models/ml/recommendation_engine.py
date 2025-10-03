"""
Recommendation Engine
KNN-based personalized content recommendations
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import os

class RecommendationEngine:
    """
    KNN-based recommendation system for personalized learning content
    """
    
    def __init__(self, n_neighbors=5, metric='cosine'):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.model = NearestNeighbors(
            n_neighbors=n_neighbors, 
            metric=metric,
            algorithm='brute'
        )
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.user_features = None
        self.content_features = None
    
    def fit(self, user_data, content_data, interaction_matrix):
        """
        Train the recommendation model
        
        Args:
            user_data (pd.DataFrame): User profiles and preferences
            content_data (pd.DataFrame): Content features and metadata
            interaction_matrix (pd.DataFrame): User-content interactions
        """
        
        # Store data
        self.user_features = user_data.copy()
        self.content_features = content_data.copy()
        
        # Prepare user feature matrix for KNN
        user_matrix = self._prepare_user_matrix(user_data, interaction_matrix)
        
        # Scale features
        user_matrix_scaled = self.scaler.fit_transform(user_matrix)
        
        # Fit the KNN model
        self.model.fit(user_matrix_scaled)
        self.is_fitted = True
        
        print(f"Recommendation engine trained with {len(user_data)} users and {len(content_data)} content items")
    
    def _prepare_user_matrix(self, user_data, interaction_matrix):
        """Prepare user feature matrix for KNN"""
        # TODO: Implement feature engineering
        # Combine user demographics, preferences, and interaction patterns
        return user_data.select_dtypes(include=[np.number]).fillna(0)
    
    def recommend(self, user_id, n_recommendations=5, exclude_seen=True):
        """
        Generate recommendations for a user
        
        Args:
            user_id (int): User ID
            n_recommendations (int): Number of recommendations to return
            exclude_seen (bool): Whether to exclude previously seen content
            
        Returns:
            list: Recommended content with scores
        """
        
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making recommendations")
        
        # TODO: Implement actual recommendation logic
        # For now, return mock recommendations
        mock_recommendations = [
            {
                'content_id': i + 1,
                'title': f'Recommended Content {i + 1}',
                'score': np.random.uniform(0.6, 0.95),
                'type': 'course' if i % 2 == 0 else 'resource',
                'difficulty': ['beginner', 'intermediate', 'advanced'][i % 3],
                'estimated_duration': f'{np.random.randint(1, 10)} hours'
            }
            for i in range(n_recommendations)
        ]
        
        # Sort by score
        mock_recommendations.sort(key=lambda x: x['score'], reverse=True)
        
        return mock_recommendations
    
    def get_similar_users(self, user_id, n_similar=5):
        """
        Find users with similar learning patterns
        
        Args:
            user_id (int): Target user ID
            n_similar (int): Number of similar users to return
            
        Returns:
            list: Similar users with similarity scores
        """
        
        if not self.is_fitted:
            raise ValueError("Model must be fitted before finding similar users")
        
        # TODO: Implement actual similar user finding
        mock_similar = [
            {
                'user_id': i + 100,
                'similarity_score': np.random.uniform(0.7, 0.95),
                'common_interests': ['python', 'machine-learning'],
                'learning_style': 'visual' if i % 2 == 0 else 'hands-on'
            }
            for i in range(n_similar)
        ]
        
        return mock_similar
    
    def explain_recommendation(self, user_id, content_id):
        """
        Explain why a specific recommendation was made
        
        Args:
            user_id (int): User ID
            content_id (int): Content ID
            
        Returns:
            dict: Explanation of the recommendation
        """
        
        # TODO: Implement actual explanation logic using SHAP/LIME
        return {
            'reason': 'Based on your learning history and similar users',
            'factors': [
                {'feature': 'previous_completions', 'importance': 0.4},
                {'feature': 'skill_level', 'importance': 0.3},
                {'feature': 'learning_preferences', 'importance': 0.2},
                {'feature': 'peer_popularity', 'importance': 0.1}
            ],
            'confidence': 0.82
        }
    
    def save_model(self, filepath):
        """Save the trained model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'user_features': self.user_features,
            'content_features': self.content_features,
            'n_neighbors': self.n_neighbors,
            'metric': self.metric
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.user_features = model_data['user_features']
        self.content_features = model_data['content_features']
        self.n_neighbors = model_data['n_neighbors']
        self.metric = model_data['metric']
        self.is_fitted = True
        
        print(f"Model loaded from {filepath}")

# Example usage
if __name__ == "__main__":
    # Create mock data for testing
    np.random.seed(42)
    
    # Mock user data
    user_data = pd.DataFrame({
        'user_id': range(1, 101),
        'age': np.random.randint(18, 65, 100),
        'experience_level': np.random.randint(1, 5, 100),
        'preferred_difficulty': np.random.randint(1, 3, 100),
        'study_hours_per_week': np.random.randint(1, 20, 100)
    })
    
    # Mock content data
    content_data = pd.DataFrame({
        'content_id': range(1, 51),
        'difficulty_level': np.random.randint(1, 3, 50),
        'duration_hours': np.random.randint(1, 10, 50),
        'popularity_score': np.random.uniform(0, 1, 50)
    })
    
    # Mock interaction matrix
    interaction_matrix = pd.DataFrame(
        np.random.choice([0, 1], size=(100, 50), p=[0.8, 0.2]),
        index=range(1, 101),
        columns=range(1, 51)
    )
    
    # Initialize and test the recommendation engine
    engine = RecommendationEngine(n_neighbors=5)
    engine.fit(user_data, content_data, interaction_matrix)
    
    # Get recommendations
    recommendations = engine.recommend(user_id=1, n_recommendations=3)
    print("Sample recommendations:", recommendations)
    
    # Get similar users
    similar_users = engine.get_similar_users(user_id=1, n_similar=3)
    print("Similar users:", similar_users)