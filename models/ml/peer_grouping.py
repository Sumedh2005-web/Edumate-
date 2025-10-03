"""
Peer Grouping Model
K-Means clustering for optimal study group formation
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import joblib
import os

class PeerGrouping:
    """
    K-Means clustering model for forming optimal study groups
    """
    
    def __init__(self, n_clusters=5, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.model = KMeans(n_clusters=n_clusters, random_state=random_state)
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.student_features = None
        self.cluster_centers_ = None
        
    def fit(self, student_data):
        """
        Train the clustering model
        
        Args:
            student_data (pd.DataFrame): Student data with features for clustering
        """
        
        # Prepare clustering features
        feature_columns = [
            'skill_level_numeric', 'learning_style_visual', 'learning_style_auditory',
            'learning_style_kinesthetic', 'study_time_preference', 'difficulty_preference',
            'peer_interaction_level', 'subject_interests_math', 'subject_interests_science',
            'subject_interests_programming', 'subject_interests_design', 'timezone_offset'
        ]
        
        # Create mock data if not provided
        if student_data is None:
            student_data = self._generate_mock_data()
        
        # Ensure all feature columns exist
        for col in feature_columns:
            if col not in student_data.columns:
                student_data[col] = np.random.uniform(0, 1, len(student_data))
        
        X = student_data[feature_columns]
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Fit the clustering model
        self.model.fit(X_scaled)
        self.student_features = student_data.copy()
        self.cluster_centers_ = self.model.cluster_centers_
        
        # Calculate silhouette score
        labels = self.model.labels_
        silhouette_avg = silhouette_score(X_scaled, labels)
        
        print(f"Clustering completed with {self.n_clusters} clusters")
        print(f"Silhouette score: {silhouette_avg:.3f}")
        
        self.is_fitted = True
        self.feature_columns = feature_columns
        
    def _generate_mock_data(self, n_samples=500):
        """Generate mock student data for clustering"""
        np.random.seed(42)
        
        # Generate diverse student profiles
        data = {
            'student_id': range(1, n_samples + 1),
            'name': [f'Student_{i}' for i in range(1, n_samples + 1)],
            'skill_level_numeric': np.random.uniform(0, 1, n_samples),
            'learning_style_visual': np.random.uniform(0, 1, n_samples),
            'learning_style_auditory': np.random.uniform(0, 1, n_samples),
            'learning_style_kinesthetic': np.random.uniform(0, 1, n_samples),
            'study_time_preference': np.random.uniform(0, 1, n_samples),  # 0=morning, 1=evening
            'difficulty_preference': np.random.uniform(0, 1, n_samples),  # 0=easy, 1=challenging
            'peer_interaction_level': np.random.uniform(0, 1, n_samples),
            'subject_interests_math': np.random.uniform(0, 1, n_samples),
            'subject_interests_science': np.random.uniform(0, 1, n_samples),
            'subject_interests_programming': np.random.uniform(0, 1, n_samples),
            'subject_interests_design': np.random.uniform(0, 1, n_samples),
            'timezone_offset': np.random.uniform(-12, 12, n_samples)
        }
        
        # Create some realistic patterns
        # Visual learners tend to have higher visual scores
        visual_learners = data['learning_style_visual'] > 0.7
        data['learning_style_visual'] = np.where(visual_learners, 
                                               data['learning_style_visual'] + 0.2, 
                                               data['learning_style_visual'])
        
        # Programmers tend to like math and programming
        programmers = (data['subject_interests_programming'] > 0.7) & (data['subject_interests_math'] > 0.5)
        data['subject_interests_math'] = np.where(programmers, 
                                                data['subject_interests_math'] + 0.3, 
                                                data['subject_interests_math'])
        
        return pd.DataFrame(data)
    
    def find_peer_groups(self, student_id, n_groups=3, group_size_range=(3, 8)):
        """
        Find optimal peer groups for a student
        
        Args:
            student_id (int): Target student ID
            n_groups (int): Number of group options to return
            group_size_range (tuple): Min and max group size
            
        Returns:
            list: Suggested peer groups with compatibility scores
        """
        
        if not self.is_fitted:
            raise ValueError("Model must be fitted before finding peer groups")
        
        # Get target student features
        target_student = self.student_features[self.student_features['student_id'] == student_id]
        if target_student.empty:
            # If student not found, create a mock student
            target_student = self._create_mock_student(student_id)
        
        # Get target student's cluster
        target_features = target_student[self.feature_columns].values
        target_features_scaled = self.scaler.transform(target_features)
        target_cluster = self.model.predict(target_features_scaled)[0]
        
        # Find students in the same cluster (excluding target student)
        cluster_mask = self.model.labels_ == target_cluster
        cluster_students = self.student_features[cluster_mask]
        cluster_students = cluster_students[cluster_students['student_id'] != student_id]
        
        # Calculate compatibility scores
        compatibility_scores = []
        for _, student in cluster_students.iterrows():
            score = self._calculate_compatibility(target_student.iloc[0], student)
            compatibility_scores.append({
                'student_id': student['student_id'],
                'name': student['name'],
                'compatibility_score': score
            })
        
        # Sort by compatibility
        compatibility_scores.sort(key=lambda x: x['compatibility_score'], reverse=True)
        
        # Form groups
        suggested_groups = []
        used_students = set()
        
        for i in range(n_groups):
            group_size = np.random.randint(group_size_range[0], group_size_range[1] + 1)
            group_members = []
            
            # Add compatible students to group
            for student_data in compatibility_scores:
                if (student_data['student_id'] not in used_students and 
                    len(group_members) < group_size):
                    group_members.append(student_data)
                    used_students.add(student_data['student_id'])
            
            if group_members:
                avg_compatibility = np.mean([s['compatibility_score'] for s in group_members])
                common_interests = self._get_common_interests(target_student.iloc[0], group_members)
                
                suggested_groups.append({
                    'group_id': f'group_{i+1}',
                    'name': self._generate_group_name(target_cluster, i),
                    'size': len(group_members),
                    'compatibility_score': float(avg_compatibility),
                    'common_interests': common_interests,
                    'members': group_members,
                    'learning_style': self._get_group_learning_style(group_members)
                })
        
        return suggested_groups
    
    def _create_mock_student(self, student_id):
        """Create a mock student for testing"""
        mock_data = {
            'student_id': [student_id],
            'name': [f'Student_{student_id}'],
            'skill_level_numeric': [np.random.uniform(0, 1)],
            'learning_style_visual': [np.random.uniform(0, 1)],
            'learning_style_auditory': [np.random.uniform(0, 1)],
            'learning_style_kinesthetic': [np.random.uniform(0, 1)],
            'study_time_preference': [np.random.uniform(0, 1)],
            'difficulty_preference': [np.random.uniform(0, 1)],
            'peer_interaction_level': [np.random.uniform(0, 1)],
            'subject_interests_math': [np.random.uniform(0, 1)],
            'subject_interests_science': [np.random.uniform(0, 1)],
            'subject_interests_programming': [np.random.uniform(0, 1)],
            'subject_interests_design': [np.random.uniform(0, 1)],
            'timezone_offset': [np.random.uniform(-12, 12)]
        }
        return pd.DataFrame(mock_data)
    
    def _calculate_compatibility(self, student1, student2):
        """Calculate compatibility score between two students"""
        # Weighted similarity based on key factors
        skill_similarity = 1 - abs(student1['skill_level_numeric'] - student2['skill_level_numeric'])
        
        learning_style_similarity = (
            1 - abs(student1['learning_style_visual'] - student2['learning_style_visual']) +
            1 - abs(student1['learning_style_auditory'] - student2['learning_style_auditory']) +
            1 - abs(student1['learning_style_kinesthetic'] - student2['learning_style_kinesthetic'])
        ) / 3
        
        interest_similarity = (
            1 - abs(student1['subject_interests_math'] - student2['subject_interests_math']) +
            1 - abs(student1['subject_interests_science'] - student2['subject_interests_science']) +
            1 - abs(student1['subject_interests_programming'] - student2['subject_interests_programming']) +
            1 - abs(student1['subject_interests_design'] - student2['subject_interests_design'])
        ) / 4
        
        timezone_compatibility = 1 - abs(student1['timezone_offset'] - student2['timezone_offset']) / 24
        
        # Weighted combination
        compatibility = (
            skill_similarity * 0.3 +
            learning_style_similarity * 0.25 +
            interest_similarity * 0.25 +
            timezone_compatibility * 0.2
        )
        
        return max(0, min(1, compatibility))  # Clamp between 0 and 1
    
    def _get_common_interests(self, target_student, group_members):
        """Get common interests among group members"""
        interests = ['math', 'science', 'programming', 'design']
        common_interests = []
        
        for interest in interests:
            target_score = target_student[f'subject_interests_{interest}']
            member_scores = [member['subject_interests_' + interest] for member in group_members 
                           if f'subject_interests_{interest}' in member]
            
            if member_scores:
                avg_score = np.mean(member_scores)
                if target_score > 0.6 and avg_score > 0.5:
                    common_interests.append(interest)
        
        return common_interests[:3]  # Return top 3 interests
    
    def _generate_group_name(self, cluster_id, group_index):
        """Generate a descriptive group name"""
        group_names = [
            "Study Squad Alpha", "Learning Legends", "Knowledge Seekers",
            "Academic Achievers", "Study Warriors", "Brain Boosters",
            "Wisdom Warriors", "Learning Champions", "Study Stars",
            "Knowledge Knights"
        ]
        return group_names[(cluster_id * 3 + group_index) % len(group_names)]
    
    def _get_group_learning_style(self, group_members):
        """Determine the dominant learning style in the group"""
        visual_scores = [m.get('learning_style_visual', 0.5) for m in group_members]
        auditory_scores = [m.get('learning_style_auditory', 0.5) for m in group_members]
        kinesthetic_scores = [m.get('learning_style_kinesthetic', 0.5) for m in group_members]
        
        avg_visual = np.mean(visual_scores)
        avg_auditory = np.mean(auditory_scores)
        avg_kinesthetic = np.mean(kinesthetic_scores)
        
        if avg_visual >= max(avg_auditory, avg_kinesthetic):
            return "Visual"
        elif avg_auditory >= avg_kinesthetic:
            return "Auditory"
        else:
            return "Kinesthetic"
    
    def get_cluster_analysis(self):
        """Get analysis of the formed clusters"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before cluster analysis")
        
        cluster_analysis = []
        for i in range(self.n_clusters):
            cluster_students = self.student_features[self.model.labels_ == i]
            
            analysis = {
                'cluster_id': i,
                'size': len(cluster_students),
                'avg_skill_level': float(cluster_students['skill_level_numeric'].mean()),
                'dominant_learning_style': self._get_cluster_learning_style(cluster_students),
                'common_interests': self._get_cluster_interests(cluster_students),
                'avg_timezone': float(cluster_students['timezone_offset'].mean())
            }
            cluster_analysis.append(analysis)
        
        return cluster_analysis
    
    def _get_cluster_learning_style(self, cluster_students):
        """Get dominant learning style for a cluster"""
        visual_avg = cluster_students['learning_style_visual'].mean()
        auditory_avg = cluster_students['learning_style_auditory'].mean()
        kinesthetic_avg = cluster_students['learning_style_kinesthetic'].mean()
        
        if visual_avg >= max(auditory_avg, kinesthetic_avg):
            return "Visual"
        elif auditory_avg >= kinesthetic_avg:
            return "Auditory"
        else:
            return "Kinesthetic"
    
    def _get_cluster_interests(self, cluster_students):
        """Get common interests for a cluster"""
        interests = ['math', 'science', 'programming', 'design']
        common_interests = []
        
        for interest in interests:
            avg_score = cluster_students[f'subject_interests_{interest}'].mean()
            if avg_score > 0.6:
                common_interests.append(interest)
        
        return common_interests
    
    def save_model(self, filepath):
        """Save the trained model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'student_features': self.student_features,
            'feature_columns': self.feature_columns,
            'n_clusters': self.n_clusters,
            'random_state': self.random_state
        }
        
        joblib.dump(model_data, filepath)
        print(f"Peer grouping model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load trained model"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.student_features = model_data['student_features']
        self.feature_columns = model_data['feature_columns']
        self.n_clusters = model_data['n_clusters']
        self.random_state = model_data['random_state']
        self.is_fitted = True
        
        print(f"Peer grouping model loaded from {filepath}")

# Example usage
if __name__ == "__main__":
    grouper = PeerGrouping(n_clusters=5)
    grouper.fit(None)  # Use mock data
    
    # Find peer groups for student 1
    groups = grouper.find_peer_groups(student_id=1, n_groups=3)
    print("Suggested peer groups:", groups)
    
    # Get cluster analysis
    analysis = grouper.get_cluster_analysis()
    print("Cluster analysis:", analysis)
