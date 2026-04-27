"""
Machine Learning Models for Afya Pap
Wait time prediction and overcrowding detection
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WaitTimePredictor:
    def __init__(self):
        self.model = None
        self.label_encoders = {}
        self.feature_importance = None
        self.training_score = 0
        
    def prepare_features(self, df):
        """Prepare features for ML model"""
        df_processed = df.copy()
        
        # Encode categorical variables
        categorical_cols = ['Triage_Level', 'Department', 'DayOfWeek']
        
        for col in categorical_cols:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
            df_processed[f'{col}_encoded'] = self.label_encoders[col].fit_transform(df_processed[col])
        
        # Create time-based features
        df_processed['Hour'] = pd.to_datetime(df_processed['Arrival_Time']).dt.hour
        df_processed['DayOfMonth'] = pd.to_datetime(df_processed['Arrival_Time']).dt.day
        df_processed['Month'] = pd.to_datetime(df_processed['Arrival_Time']).dt.month
        df_processed['IsWeekend'] = pd.to_datetime(df_processed['Arrival_Time']).dt.dayofweek.isin([5,6]).astype(int)
        
        # Create peak hour flag (9-11 AM is peak)
        df_processed['IsPeakHour'] = df_processed['Hour'].between(9, 11).astype(int)
        
        feature_cols = [
            'Triage_Level_encoded', 'Department_encoded', 'DayOfWeek_encoded',
            'Hour', 'DayOfMonth', 'Month', 'IsWeekend', 'IsPeakHour'
        ]
        
        X = df_processed[feature_cols]
        y = df_processed['Wait_Mins']
        
        return X, y, feature_cols
    
    def train(self, df):
        """Train the Random Forest model"""
        logger.info("Training wait time prediction model...")
        
        X, y, feature_cols = self.prepare_features(df)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train Random Forest
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        self.training_score = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        # Feature importance
        self.feature_importance = pd.DataFrame({
            'feature': feature_cols,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        logger.info(f"Model trained - R² Score: {self.training_score:.3f}, MAE: {mae:.1f} mins")
        
        return self.training_score, mae
    
    def predict(self, triage_level, department, hour, day_of_week):
        """Predict wait time for a single patient"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        # Prepare input features
        input_data = pd.DataFrame({
            'Triage_Level': [triage_level],
            'Department': [department],
            'DayOfWeek': [day_of_week],
            'Hour': [hour],
            'DayOfMonth': [1],  # Default
            'Month': [1],       # Default
            'IsWeekend': [0],   # Assume weekday
            'IsPeakHour': [1 if 9 <= hour <= 11 else 0]
        })
        
        # Encode categorical variables
        for col in ['Triage_Level', 'Department', 'DayOfWeek']:
            if col in self.label_encoders:
                input_data[f'{col}_encoded'] = self.label_encoders[col].transform(input_data[col])
        
        feature_cols = [
            'Triage_Level_encoded', 'Department_encoded', 'DayOfWeek_encoded',
            'Hour', 'DayOfMonth', 'Month', 'IsWeekend', 'IsPeakHour'
        ]
        
        prediction = self.model.predict(input_data[feature_cols])[0]
        return max(5, prediction)  # Minimum 5 minutes wait
    
    def save_model(self, filepath='models/wait_time_model.pkl'):
        """Save trained model"""
        import os
        os.makedirs('models', exist_ok=True)
        joblib.dump({
            'model': self.model,
            'label_encoders': self.label_encoders,
            'feature_importance': self.feature_importance,
            'training_score': self.training_score
        }, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath='models/wait_time_model.pkl'):
        """Load trained model"""
        try:
            saved_model = joblib.load(filepath)
            self.model = saved_model['model']
            self.label_encoders = saved_model['label_encoders']
            self.feature_importance = saved_model['feature_importance']
            self.training_score = saved_model['training_score']
            logger.info(f"Model loaded from {filepath} - R²: {self.training_score:.3f}")
            return True
        except FileNotFoundError:
            logger.warning("No saved model found")
            return False

class OvercrowdingDetector:
    def __init__(self, threshold_high=180, threshold_critical=240):
        self.threshold_high = threshold_high  # 3 hours
        self.threshold_critical = threshold_critical  # 4 hours
        
    def detect_overcrowding(self, wait_minutes, department, triage_level):
        """Detect overcrowding based on wait times"""
        status = 'normal'
        alerts = []
        
        # Check wait time thresholds
        if wait_minutes >= self.threshold_critical:
            status = 'critical'
            alerts.append(f"CRITICAL: {wait_minutes:.0f} min wait in {department}")
        elif wait_minutes >= self.threshold_high:
            status = 'high'
            alerts.append(f"HIGH: {wait_minutes:.0f} min wait in {department}")
        
        # Emergency triage check
        if triage_level == 'Emergency' and wait_minutes > 15:
            alerts.append("MOH VIOLATION: Emergency wait >15 minutes")
            status = 'critical'
        
        # Department specific checks
        if department == 'OPD' and wait_minutes > 120:
            alerts.append("OPD bottleneck detected")
        
        return status, alerts
    
    def get_department_status(self, df):
        """Get overcrowding status for all departments"""
        department_status = {}
        
        for dept in df['Department'].unique():
            dept_data = df[df['Department'] == dept]
            avg_wait = dept_data['Wait_Mins'].mean()
            patient_count = len(dept_data)
            
            if avg_wait >= self.threshold_critical:
                status = 'critical'
            elif avg_wait >= self.threshold_high:
                status = 'high'
            else:
                status = 'normal'
            
            department_status[dept] = {
                'status': status,
                'avg_wait': avg_wait,
                'patient_count': patient_count,
                'recommendation': self.get_recommendation(status, dept, avg_wait)
            }
        
        return department_status
    
    def get_recommendation(self, status, department, avg_wait):
        """Get recommendations based on status"""
        recommendations = {
            'critical': f'URGENT: Deploy 2+ additional doctors to {department}. Consider opening overflow.',
            'high': f'ALERT: Monitor {department} closely. Current wait: {avg_wait:.0f} mins.',
            'normal': f'Normal operations in {department}. Wait time: {avg_wait:.0f} mins.'
        }
        return recommendations.get(status, 'Unknown status')