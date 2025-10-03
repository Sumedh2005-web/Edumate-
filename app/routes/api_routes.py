"""
API Routes
Core API endpoints for ML functionality
"""

from flask import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required, get_jwt_identity
import json
import sys
import os

# Add the models directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'ml'))

from recommendation_engine import RecommendationEngine
from mastery_predictor import MasteryPredictor
from peer_grouping import PeerGrouping

bp = Blueprint('api', __name__)

# Initialize ML models
recommendation_engine = None
mastery_predictor = None
peer_grouper = None

def initialize_ml_models():
    """Initialize ML models with mock data"""
    global recommendation_engine, mastery_predictor, peer_grouper
    
    try:
        # Initialize recommendation engine
        recommendation_engine = RecommendationEngine(n_neighbors=5)
        # Fit with mock data
        import pandas as pd
        import numpy as np
        np.random.seed(42)
        
        user_data = pd.DataFrame({
            'user_id': range(1, 101),
            'age': np.random.randint(18, 65, 100),
            'experience_level': np.random.randint(1, 5, 100),
            'preferred_difficulty': np.random.randint(1, 3, 100),
            'study_hours_per_week': np.random.randint(1, 20, 100)
        })
        
        content_data = pd.DataFrame({
            'content_id': range(1, 51),
            'difficulty_level': np.random.randint(1, 3, 50),
            'duration_hours': np.random.randint(1, 10, 50),
            'popularity_score': np.random.uniform(0, 1, 50)
        })
        
        interaction_matrix = pd.DataFrame(
            np.random.choice([0, 1], size=(100, 50), p=[0.8, 0.2]),
            index=range(1, 101),
            columns=range(1, 51)
        )
        
        recommendation_engine.fit(user_data, content_data, interaction_matrix)
        
        # Initialize mastery predictor
        mastery_predictor = MasteryPredictor()
        mastery_predictor.fit(None)  # Uses mock data
        
        # Initialize peer grouper
        peer_grouper = PeerGrouping(n_clusters=5)
        peer_grouper.fit(None)  # Uses mock data
        
        print("ML models initialized successfully!")
        
    except Exception as e:
        print(f"Error initializing ML models: {e}")
        # Models will remain None, and API will return mock data

# Initialize models when module is imported
initialize_ml_models()

@bp.route('/recommendations/<int:user_id>', methods=['GET'])
@jwt_required(optional=True)
def get_recommendations(user_id):
    """Get personalized recommendations for a user"""
    try:
        from datetime import datetime
        
        if recommendation_engine is not None:
            # Use real ML model
            recommendations = recommendation_engine.recommend(user_id, n_recommendations=5)
            
            # Format recommendations for API response
            formatted_recommendations = []
            for rec in recommendations:
                formatted_recommendations.append({
                    'id': rec['content_id'],
                    'title': rec['title'],
                    'type': rec['type'],
                    'score': round(rec['score'], 3),
                    'difficulty': rec['difficulty'],
                    'estimated_duration': rec['estimated_duration'],
                    'reason': recommendation_engine.explain_recommendation(user_id, rec['content_id'])['reason']
                })
            
            # Get similar users for additional insights
            similar_users = recommendation_engine.get_similar_users(user_id, n_similar=3)
            
        else:
            # Fallback to mock data if ML model not available
            formatted_recommendations = [
                {
                    'id': 1,
                    'title': 'Introduction to Machine Learning',
                    'type': 'course',
                    'score': 0.95,
                    'difficulty': 'intermediate',
                    'estimated_duration': '8 hours',
                    'reason': 'Based on your progress in Data Science fundamentals'
                },
                {
                    'id': 2,
                    'title': 'Python for Data Analysis',
                    'type': 'resource',
                    'score': 0.87,
                    'difficulty': 'beginner',
                    'estimated_duration': '6 hours',
                    'reason': 'Complements your current learning path'
                },
                {
                    'id': 3,
                    'title': 'Advanced Statistics',
                    'type': 'course',
                    'score': 0.82,
                    'difficulty': 'advanced',
                    'estimated_duration': '12 hours',
                    'reason': 'Builds on your mathematical foundation'
                }
            ]
            similar_users = []
        
        return jsonify({
            'user_id': user_id,
            'recommendations': formatted_recommendations,
            'similar_users': similar_users,
            'generated_at': datetime.now().isoformat(),
            'algorithm': 'KNN',
            'model_status': 'active' if recommendation_engine is not None else 'mock_data'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@bp.route('/mastery/<int:user_id>', methods=['GET'])
@jwt_required(optional=True)
def get_mastery_prediction(user_id):
    """Get mastery predictions for a user"""
    try:
        from datetime import datetime
        import random
        
        if mastery_predictor is not None:
            # Generate realistic student features based on user_id
            random.seed(user_id)  # Consistent features for same user
            
            student_features = {
                'study_hours_weekly': random.uniform(5, 15),
                'previous_scores': random.uniform(0.6, 0.95),
                'engagement_rate': random.uniform(0.7, 0.95),
                'peer_interaction': random.uniform(0.5, 0.9),
                'assignment_completion': random.uniform(0.8, 1.0),
                'quiz_scores': random.uniform(0.7, 0.9),
                'time_on_platform': random.uniform(1.0, 3.0),
                'course_progress': random.uniform(0.3, 0.8),
                'help_seeking_frequency': random.uniform(0.1, 0.6)
            }
            
            # Get prediction from ML model
            prediction = mastery_predictor.predict_mastery(student_features)
            
            # Add skill-specific predictions
            skills = ['python', 'statistics', 'machine_learning', 'data_analysis', 'programming']
            skill_levels = {}
            
            for skill in skills:
                # Generate skill-specific predictions based on overall mastery
                skill_score = prediction['overall_score'] * random.uniform(0.8, 1.2)
                skill_score = max(0, min(1, skill_score))
                
                if skill_score < 0.4:
                    level = 'beginner'
                elif skill_score < 0.7:
                    level = 'intermediate'
                else:
                    level = 'advanced'
                
                skill_levels[skill] = {
                    'level': level,
                    'confidence': round(random.uniform(0.6, 0.95), 2),
                    'score': round(skill_score, 3)
                }
            
            # Get feature importance
            feature_importance = mastery_predictor.get_feature_importance()[:5]
            
            mastery_data = {
                'overall_score': round(prediction['overall_score'], 3),
                'skill_level': prediction['skill_level'],
                'confidence': round(prediction['confidence'], 3),
                'skill_levels': skill_levels,
                'predicted_completion': prediction['predicted_completion'],
                'recommendations': prediction['recommendations'],
                'feature_importance': feature_importance,
                'model': 'RandomForestRegressor + RandomForestClassifier'
            }
            
        else:
            # Fallback to mock data
            mastery_data = {
                'overall_score': 0.73,
                'skill_level': 'intermediate',
                'confidence': 0.84,
                'skill_levels': {
                    'python': {'level': 'intermediate', 'confidence': 0.84, 'score': 0.72},
                    'statistics': {'level': 'beginner', 'confidence': 0.67, 'score': 0.45},
                    'machine_learning': {'level': 'beginner', 'confidence': 0.45, 'score': 0.38}
                },
                'predicted_completion': '2024-12-15',
                'recommendations': ['Focus on foundational concepts', 'Practice regularly'],
                'feature_importance': [],
                'model': 'Mock Model'
            }
        
        return jsonify({
            'user_id': user_id,
            'mastery': mastery_data,
            'generated_at': datetime.now().isoformat(),
            'model_status': 'active' if mastery_predictor is not None else 'mock_data'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@bp.route('/groups/<int:user_id>', methods=['GET'])
@jwt_required(optional=True)  
def get_peer_groups(user_id):
    """Get peer group suggestions for a user"""
    try:
        from datetime import datetime
        
        if peer_grouper is not None:
            # Use real ML model for peer grouping
            groups = peer_grouper.find_peer_groups(user_id, n_groups=3, group_size_range=(4, 8))
            
            # Format groups for API response
            formatted_groups = []
            for group in groups:
                formatted_groups.append({
                    'group_id': group['group_id'],
                    'name': group['name'],
                    'size': group['size'],
                    'compatibility_score': round(group['compatibility_score'], 3),
                    'common_interests': group['common_interests'],
                    'learning_style': group['learning_style'],
                    'members_preview': [member['name'] for member in group['members'][:3]],
                    'total_members': len(group['members'])
                })
            
            # Get cluster analysis for insights
            cluster_analysis = peer_grouper.get_cluster_analysis()
            
        else:
            # Fallback to mock data
            formatted_groups = [
                {
                    'group_id': 'g1',
                    'name': 'Python Beginners Study Group',
                    'size': 8,
                    'compatibility_score': 0.92,
                    'common_interests': ['python', 'data-analysis'],
                    'learning_style': 'Visual',
                    'members_preview': ['Alice', 'Bob', 'Charlie'],
                    'total_members': 8
                },
                {
                    'group_id': 'g2', 
                    'name': 'ML Enthusiasts',
                    'size': 12,
                    'compatibility_score': 0.78,
                    'common_interests': ['machine-learning', 'statistics'],
                    'learning_style': 'Kinesthetic',
                    'members_preview': ['David', 'Eve', 'Frank'],
                    'total_members': 12
                },
                {
                    'group_id': 'g3',
                    'name': 'Data Science Squad',
                    'size': 6,
                    'compatibility_score': 0.85,
                    'common_interests': ['programming', 'statistics', 'math'],
                    'learning_style': 'Auditory',
                    'members_preview': ['Grace', 'Henry', 'Ivy'],
                    'total_members': 6
                }
            ]
            cluster_analysis = []
        
        return jsonify({
            'user_id': user_id,
            'suggested_groups': formatted_groups,
            'cluster_analysis': cluster_analysis,
            'algorithm': 'K-Means Clustering',
            'generated_at': datetime.now().isoformat(),
            'model_status': 'active' if peer_grouper is not None else 'mock_data'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@bp.route('/explanations/<prediction_id>', methods=['GET'])
@jwt_required(optional=True)
def get_explanation(prediction_id):
    """Get explanation for an AI prediction"""
    try:
        # TODO: Implement SHAP/LIME explanations
        mock_explanation = {
            'prediction_id': prediction_id,
            'method': 'SHAP',
            'feature_importance': [
                {'feature': 'study_time_weekly', 'importance': 0.35, 'value': '12 hours'},
                {'feature': 'previous_scores', 'importance': 0.28, 'value': '78%'},
                {'feature': 'engagement_rate', 'importance': 0.22, 'value': '85%'},
                {'feature': 'peer_interaction', 'importance': 0.15, 'value': 'High'}
            ],
            'explanation_text': 'Your high study time and consistent engagement are the strongest predictors for success.',
            'confidence_interval': [0.68, 0.82]
        }
        
        return jsonify({
            'explanation': mock_explanation,
            'generated_at': 'now'  # TODO: Use actual timestamp
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@bp.route('/feedback', methods=['POST'])
@jwt_required(optional=True)
def submit_feedback():
    """Submit learning feedback"""
    try:
        data = request.get_json()
        
        # TODO: Process and store feedback for model improvement
        feedback_response = {
            'status': 'received',
            'feedback_id': 'fb_123',  # TODO: Generate actual ID
            'message': 'Thank you for your feedback!'
        }
        
        return jsonify(feedback_response), 201
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400