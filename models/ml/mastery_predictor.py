"""
Mastery Prediction Model
Regression and classification models for predicting student mastery
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
import joblib
import os

class MasteryPredictor:
    """
    AI model for predicting student mastery levels and performance
    """
    
    def __init__(self):
        self.regression_model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.classification_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.is_fitted = False
        
    def fit(self, student_data):
        """
        Train the mastery prediction models
        
        Args:
            student_data (pd.DataFrame): Student learning data with features and targets
        """
        
        # Prepare features and targets
        feature_columns = [
            'study_hours_weekly', 'previous_scores', 'engagement_rate',
            'peer_interaction', 'assignment_completion', 'quiz_scores',
            'time_on_platform', 'course_progress', 'help_seeking_frequency'
        ]
        
        # Create mock data if not provided
        if student_data is None:
            student_data = self._generate_mock_data()
        
        X = student_data[feature_columns]
        y_regression = student_data['mastery_score']  # Continuous score (0-1)
        y_classification = student_data['skill_level']  # Categorical (beginner/intermediate/advanced)
        
        # Encode categorical target
        y_classification_encoded = self.label_encoder.fit_transform(y_classification)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train_reg, y_test_reg = train_test_split(
            X_scaled, y_regression, test_size=0.2, random_state=42
        )
        _, _, y_train_clf, y_test_clf = train_test_split(
            X_scaled, y_classification_encoded, test_size=0.2, random_state=42
        )
        
        # Train models
        self.regression_model.fit(X_train, y_train_reg)
        self.classification_model.fit(X_train, y_train_clf)
        
        # Evaluate models
        reg_pred = self.regression_model.predict(X_test)
        clf_pred = self.classification_model.predict(X_test)
        
        reg_score = mean_squared_error(y_test_reg, reg_pred)
        clf_score = accuracy_score(y_test_clf, clf_pred)
        
        print(f"Regression model MSE: {reg_score:.4f}")
        print(f"Classification model accuracy: {clf_score:.4f}")
        
        self.is_fitted = True
        self.feature_columns = feature_columns
        
    def _generate_mock_data(self, n_samples=1000):
        """Generate mock student data for training"""
        np.random.seed(42)
        
        data = {
            'study_hours_weekly': np.random.normal(8, 3, n_samples),
            'previous_scores': np.random.uniform(0.3, 1.0, n_samples),
            'engagement_rate': np.random.uniform(0.2, 1.0, n_samples),
            'peer_interaction': np.random.uniform(0.1, 1.0, n_samples),
            'assignment_completion': np.random.uniform(0.4, 1.0, n_samples),
            'quiz_scores': np.random.uniform(0.3, 1.0, n_samples),
            'time_on_platform': np.random.uniform(0.5, 3.0, n_samples),
            'course_progress': np.random.uniform(0.1, 1.0, n_samples),
            'help_seeking_frequency': np.random.uniform(0.0, 1.0, n_samples)
        }
        
        # Generate targets based on features
        mastery_score = (
            data['study_hours_weekly'] * 0.1 +
            data['previous_scores'] * 0.3 +
            data['engagement_rate'] * 0.2 +
            data['peer_interaction'] * 0.1 +
            data['assignment_completion'] * 0.2 +
            data['quiz_scores'] * 0.1 +
            np.random.normal(0, 0.1, n_samples)
        )
        
        # Normalize mastery score to 0-1
        mastery_score = np.clip(mastery_score, 0, 1)
        
        # Generate skill level based on mastery score
        skill_level = []
        for score in mastery_score:
            if score < 0.4:
                skill_level.append('beginner')
            elif score < 0.7:
                skill_level.append('intermediate')
            else:
                skill_level.append('advanced')
        
        data['mastery_score'] = mastery_score
        data['skill_level'] = skill_level
        
        return pd.DataFrame(data)
    
    def predict_mastery(self, student_features):
        """
        Predict student mastery level and score
        
        Args:
            student_features (dict): Student feature data
            
        Returns:
            dict: Mastery predictions with confidence scores
        """
        
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Convert features to array
        feature_array = np.array([
            student_features.get('study_hours_weekly', 8),
            student_features.get('previous_scores', 0.7),
            student_features.get('engagement_rate', 0.8),
            student_features.get('peer_interaction', 0.6),
            student_features.get('assignment_completion', 0.9),
            student_features.get('quiz_scores', 0.75),
            student_features.get('time_on_platform', 1.5),
            student_features.get('course_progress', 0.6),
            student_features.get('help_seeking_frequency', 0.3)
        ]).reshape(1, -1)
        
        # Scale features
        feature_array_scaled = self.scaler.transform(feature_array)
        
        # Make predictions
        mastery_score = self.regression_model.predict(feature_array_scaled)[0]
        skill_level_encoded = self.classification_model.predict(feature_array_scaled)[0]
        skill_level = self.label_encoder.inverse_transform([skill_level_encoded])[0]
        
        # Get confidence scores
        skill_probabilities = self.classification_model.predict_proba(feature_array_scaled)[0]
        confidence = max(skill_probabilities)
        
        return {
            'overall_score': float(mastery_score),
            'skill_level': skill_level,
            'confidence': float(confidence),
            'predicted_completion': self._predict_completion_date(mastery_score),
            'recommendations': self._generate_recommendations(mastery_score, skill_level)
        }
    
    def _predict_completion_date(self, mastery_score):
        """Predict when student will complete their learning goals"""
        # Simple heuristic based on mastery score
        weeks_remaining = max(1, int((1 - mastery_score) * 12))
        from datetime import datetime, timedelta
        return (datetime.now() + timedelta(weeks=weeks_remaining)).strftime('%Y-%m-%d')
    
    def _generate_recommendations(self, mastery_score, skill_level):
        """Generate personalized recommendations based on mastery prediction"""
        if skill_level == 'beginner':
            return [
                'Focus on foundational concepts',
                'Practice basic exercises regularly',
                'Join beginner study groups'
            ]
        elif skill_level == 'intermediate':
            return [
                'Tackle more complex projects',
                'Teach others to reinforce learning',
                'Explore advanced topics'
            ]
        else:
            return [
                'Mentor other students',
                'Work on portfolio projects',
                'Consider specialized certifications'
            ]
    
    def get_feature_importance(self):
        """Get feature importance from the trained models"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting feature importance")
        
        reg_importance = self.regression_model.feature_importances_
        clf_importance = self.classification_model.feature_importances_
        
        importance_data = []
        for i, feature in enumerate(self.feature_columns):
            importance_data.append({
                'feature': feature,
                'regression_importance': float(reg_importance[i]),
                'classification_importance': float(clf_importance[i]),
                'combined_importance': float((reg_importance[i] + clf_importance[i]) / 2)
            })
        
        # Sort by combined importance
        importance_data.sort(key=lambda x: x['combined_importance'], reverse=True)
        
        return importance_data
    
    def save_model(self, filepath):
        """Save the trained models"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        model_data = {
            'regression_model': self.regression_model,
            'classification_model': self.classification_model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_columns': self.feature_columns
        }
        
        joblib.dump(model_data, filepath)
        print(f"Mastery predictor saved to {filepath}")
    
    def load_model(self, filepath):
        """Load trained models"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        
        self.regression_model = model_data['regression_model']
        self.classification_model = model_data['classification_model']
        self.scaler = model_data['scaler']
        self.label_encoder = model_data['label_encoder']
        self.feature_columns = model_data['feature_columns']
        self.is_fitted = True
        
        print(f"Mastery predictor loaded from {filepath}")

# Example usage
if __name__ == "__main__":
    predictor = MasteryPredictor()
    predictor.fit(None)  # Use mock data
    
    # Test prediction
    test_features = {
        'study_hours_weekly': 10,
        'previous_scores': 0.8,
        'engagement_rate': 0.9,
        'peer_interaction': 0.7,
        'assignment_completion': 0.95,
        'quiz_scores': 0.85,
        'time_on_platform': 2.0,
        'course_progress': 0.7,
        'help_seeking_frequency': 0.2
    }
    
    prediction = predictor.predict_mastery(test_features)
    print("Mastery prediction:", prediction)
    
    importance = predictor.get_feature_importance()
    print("Feature importance:", importance[:3])
