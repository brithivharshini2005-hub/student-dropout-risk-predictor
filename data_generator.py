import pandas as pd
import numpy as np

def generate_trichy_student_data(num_students=1000, seed=42):
    np.random.seed(seed)
    
    schools = [
        "Govt. Syed Murthuza HSS, Town Hall",
        "Govt. Girls HSS, Mela Chinthamani",
        "Govt. ADW HSS, Thuvakudi",
        "Govt. HSS, Srirangam",
        "Govt. HSS, Lalgudi",
        "Govt. Boys HSS, Manapparai",
        "Govt. Girls HSS, Thuraiyur",
        "Govt. HSS, Thottiyam"
    ]
    
    data = []
    for i in range(num_students):
        school = np.random.choice(schools)
        # Add slight bias to different schools (e.g., ADW HSS might have lower income proxy)
        is_rural = "Lalgudi" in school or "Manapparai" in school or "Thuraiyur" in school or "Thottiyam" in school or "ADW" in school
        
        age = np.random.randint(14, 18)
        gender = np.random.choice(['Male', 'Female'])
        
        # Distance to school
        if is_rural:
            distance_km = np.round(np.random.uniform(2.0, 15.0), 1)
        else:
            distance_km = np.round(np.random.uniform(0.5, 6.0), 1)
            
        # Income level distribution
        income_probs = [0.6, 0.3, 0.1] if is_rural else [0.4, 0.4, 0.2]
        parent_income = np.random.choice(['Low', 'Medium', 'High'], p=income_probs)
        
        # Mid day meal (Highly correlated with low income)
        if parent_income == 'Low':
            meal_enrolled = np.random.choice(['Yes', 'No'], p=[0.9, 0.1])
        elif parent_income == 'Medium':
            meal_enrolled = np.random.choice(['Yes', 'No'], p=[0.6, 0.4])
        else:
            meal_enrolled = np.random.choice(['Yes', 'No'], p=[0.2, 0.8])
            
        # Attendance (affected by distance and income)
        base_attendance = 85.0
        if distance_km > 8.0:
            base_attendance -= 8.0
        if parent_income == 'Low':
            base_attendance -= 5.0
            
        attendance = np.round(np.clip(np.random.normal(base_attendance, 12.0), 40.0, 100.0), 1)
        
        # Academics (affected by attendance)
        base_score = 60.0 + (attendance - 70.0) * 0.5
        academic_score = np.round(np.clip(np.random.normal(base_score, 15.0), 0.0, 100.0), 1)
        
        # Target: Historical Dropout
        # We will create a synthetic probability for dropout
        dropout_score = 0
        if attendance < 65:
            dropout_score += 4
        elif attendance < 75:
            dropout_score += 2
            
        if academic_score < 40:
            dropout_score += 3
        elif academic_score < 50:
            dropout_score += 1
            
        if distance_km > 10:
            dropout_score += 2
            
        if parent_income == 'Low':
            dropout_score += 2
            
        prob = min(0.95, dropout_score * 0.1)
        # Introduce some randomness
        prob = max(0.01, min(0.99, np.random.normal(prob, 0.1)))
        
        is_dropout = 1 if np.random.random() < prob else 0
        
        # To simulate our current active cohort, we'll imagine they are still enrolled but we hold history
        
        data.append({
            "Student_ID": f"TR{10000 + i}",
            "School_Name": school,
            "Age": age,
            "Gender": gender,
            "Attendance_Percentage": attendance,
            "Academic_Score": academic_score,
            "Distance_to_School_km": distance_km,
            "Mid_Day_Meal_Enrolled": meal_enrolled,
            "Parent_Income_Level": parent_income,
            "Historical_Dropout": is_dropout
        })
        
    df = pd.DataFrame(data)
    return df

if __name__ == "__main__":
    df = generate_trichy_student_data(1500)
    df.to_csv("trichy_students_data.csv", index=False)
    print("Dataset generated and saved to 'trichy_students_data.csv'")
