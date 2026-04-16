import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle
import os
from data_generator import generate_trichy_student_data

MODEL_FILE = 'dropout_model.pkl'
ENCODERS_FILE = 'encoders.pkl'

def prep_data(df, is_training=True, encoders=None, scaler=None):
    df_processed = df.copy()
    
    # Categorical columns
    cat_cols = ['Gender', 'Mid_Day_Meal_Enrolled', 'Parent_Income_Level', 'School_Name']
    
    if is_training:
        encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            # Convert to strings to avoid any missing value type issues, just in case
            df_processed[col] = df_processed[col].astype(str)
            df_processed[col] = le.fit_transform(df_processed[col])
            encoders[col] = le
            
        scaler = StandardScaler()
        # Scale numeric features
        num_cols = ['Age', 'Attendance_Percentage', 'Academic_Score', 'Distance_to_School_km']
        df_processed[num_cols] = scaler.fit_transform(df_processed[num_cols])
        
        return df_processed, encoders, scaler
    else:
        for col in cat_cols:
            # Handle unseen labels gracefully if any
            df_processed[col] = df_processed[col].astype(str)
            df_processed[col] = df_processed[col].apply(lambda x: x if x in encoders[col].classes_ else encoders[col].classes_[0])
            df_processed[col] = encoders[col].transform(df_processed[col])
            
        num_cols = ['Age', 'Attendance_Percentage', 'Academic_Score', 'Distance_to_School_km']
        df_processed[num_cols] = scaler.transform(df_processed[num_cols])
        
        return df_processed

def train_model():
    print("Generating synthetic data for Trichy...")
    df = generate_trichy_student_data(2000)
    df.to_csv("trichy_students_data.csv", index=False)
    
    X = df.drop(['Student_ID', 'Historical_Dropout'], axis=1)
    y = df['Historical_Dropout']
    
    X_processed, encoders, scaler = prep_data(X, is_training=True)
    
    X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)
    
    clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    clf.fit(X_train, y_train)
    
    accuracy = clf.score(X_test, y_test)
    print(f"Model trained with Test Accuracy: {accuracy:.2f}")
    
    # Save the model and preprocessing objects
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(clf, f)
    with open(ENCODERS_FILE, 'wb') as f:
        pickle.dump({'encoders': encoders, 'scaler': scaler}, f)
        
    return clf, encoders, scaler

def load_or_train_model():
    if not os.path.exists(MODEL_FILE) or not os.path.exists("trichy_students_data.csv"):
        return train_model()
    else:
        with open(MODEL_FILE, 'rb') as f:
            clf = pickle.load(f)
        with open(ENCODERS_FILE, 'rb') as f:
            data = pickle.load(f)
            encoders = data['encoders']
            scaler = data['scaler']
        return clf, encoders, scaler

def predict_risk(df, clf, encoders, scaler):
    X = df.drop(['Student_ID'], axis=1, errors='ignore')
    if 'Historical_Dropout' in X.columns:
        X = X.drop(['Historical_Dropout'], axis=1)
        
    X_processed = prep_data(X, is_training=False, encoders=encoders, scaler=scaler)
    
    # Probabilities of class 1 (dropout)
    probs = clf.predict_proba(X_processed)[:, 1]
    
    # Determine risk category
    risk_labels = []
    for p in probs:
        if p < 0.3:
            risk_labels.append("Low")
        elif p < 0.6:
            risk_labels.append("Medium")
        else:
            risk_labels.append("High")
            
    # Get feature importances for explainability (for each prediction, we could use SHAP, 
    # but for simplicity we can use local heuristic based on global feature importance and actual values)
    # Getting base feature names:
    features = X.columns
    
    explanations = []
    interventions = []
    
    for idx, row in df.iterrows():
        exp = []
        inv = []
        
        # Rule based explanation mapping for simplicity and direct interventions:
        if row['Attendance_Percentage'] < 75:
            exp.append(f"Low Attendance ({row['Attendance_Percentage']}%)")
            inv.append("Counseling & Parent Outreach")
        if row['Academic_Score'] < 50:
            exp.append(f"Poor Grades ({row['Academic_Score']} pts)")
            inv.append("Remedial Classes / Peer Tutoring")
        if row['Distance_to_School_km'] > 6:
            exp.append(f"Long Commute ({row['Distance_to_School_km']} km)")
            inv.append("Transport Aid / Bicycle Scheme")
        if row['Parent_Income_Level'] == 'Low':
            exp.append(f"Low Income Family")
            if row['Mid_Day_Meal_Enrolled'] == 'No':
                inv.append("Enroll in Mid-Day Meal Scheme")
            inv.append("Financial Stipend / Scholarship")
            
        if not exp:
            exp.append("General Risk")
            inv.append("Routine Monitoring")
            
        explanations.append(" | ".join(exp[:2])) # Top 2 reasons
        
        # Deduplicate interventions
        inv = list(dict.fromkeys(inv))
        interventions.append(" | ".join(inv[:2]))
        
    return probs, risk_labels, explanations, interventions

if __name__ == "__main__":
    train_model()
