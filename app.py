import streamlit as st
import pandas as pd
import plotly.express as px
from ml_model import load_or_train_model, predict_risk

st.set_page_config(page_title="Dropout Risk Predictor - Trichy", page_icon="🎓", layout="wide")

# CSS for styling
st.markdown("""
<style>
    .reportview-container {
        background: #f0f2f6;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #1f77b4;
    }
    .metric-label {
        font-size: 1rem;
        color: #555;
    }
    .high-risk-text {
        color: #d62728;
        font-weight: bold;
    }
    h1, h2, h3 {
        color: #2c3e50;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def get_data_and_predictions():
    # Load model and encoders
    clf, encoders, scaler = load_or_train_model()
    
    # Load Data
    df = pd.read_csv("trichy_students_data.csv")
    
    # Get predictions
    probs, risk_labels, explanations, interventions = predict_risk(df, clf, encoders, scaler)
    
    df['Dropout_Probability'] = probs
    df['Risk_Level'] = risk_labels
    df['Top_Risk_Factors'] = explanations
    df['Recommended_Interventions'] = interventions
    
    return df

st.title("🎓 Student Dropout Risk Predictor Ecosystem")
st.subheader("Early Warning System for Govt. Schools in Trichy District")

# Load data
with st.spinner("Loading Trichy district data and initializing prediction model..."):
    df = get_data_and_predictions()

# Top KPIs
total_students = len(df)
high_risk = len(df[df['Risk_Level'] == 'High'])
avg_attendance = df['Attendance_Percentage'].mean()
schools_covered = df['School_Name'].nunique()

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{total_students}</div><div class="metric-label">Total Students Monitored</div></div>', unsafe_allow_html=True)
with col2:
    st.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#d62728;">{high_risk}</div><div class="metric-label">High Risk Students</div></div>', unsafe_allow_html=True)
with col3:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{avg_attendance:.1f}%</div><div class="metric-label">Avg District Attendance</div></div>', unsafe_allow_html=True)
with col4:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{schools_covered}</div><div class="metric-label">Schools Tracked</div></div>', unsafe_allow_html=True)

st.markdown("---")

tab1, tab2 = st.tabs(["📊 Trichy District Summary", "🧑‍🎓 Student Risk & Intervention Deep Dive"])

with tab1:
    st.header("School-level Risk Aggregation")
    
    c1, c2 = st.columns(2)
    
    with c1:
        # Risk by School
        school_risk = df.groupby(['School_Name', 'Risk_Level']).size().reset_index(name='Count')
        fig_school = px.bar(school_risk, x='School_Name', y='Count', color='Risk_Level', 
                            title="Dropout Risk Profile per School",
                            color_discrete_map={'Low': '#2ca02c', 'Medium': '#ff7f0e', 'High': '#d62728'},
                            barmode='stack')
        fig_school.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_school)
        
    with c2:
        # Distance vs Attendance Scatter
        fig_scatter = px.scatter(df, x='Distance_to_School_km', y='Attendance_Percentage', 
                                 color='Risk_Level', hover_data=['School_Name'],
                                 title="Impact of Distance on Attendance & Risk",
                                 color_discrete_map={'Low': '#2ca02c', 'Medium': '#ff7f0e', 'High': '#d62728'},
                                 opacity=0.7)
        st.plotly_chart(fig_scatter)
        
    st.markdown("### Socioeconomic Proxy Insights")
    c3, c4 = st.columns(2)
    with c3:
        income_risk = df.groupby(['Parent_Income_Level', 'Risk_Level']).size().reset_index(name='Count')
        fig_income = px.bar(income_risk, x='Parent_Income_Level', y='Count', color='Risk_Level',
                            title="Risk Distributed by Parent Income Proxy", barmode='group',
                            color_discrete_map={'Low': '#2ca02c', 'Medium': '#ff7f0e', 'High': '#d62728'})
        st.plotly_chart(fig_income)
        
    with c4:
        meal_risk = df.groupby(['Mid_Day_Meal_Enrolled', 'Risk_Level']).size().reset_index(name='Count')
        fig_meal = px.pie(meal_risk, names='Risk_Level', values='Count', facet_col='Mid_Day_Meal_Enrolled',
                          title="Risk amongst Mid Day Meal Beneficiaries",
                          color='Risk_Level', color_discrete_map={'Low': '#2ca02c', 'Medium': '#ff7f0e', 'High': '#d62728'})
        st.plotly_chart(fig_meal)

with tab2:
    st.header("Individual Student Predictor & Interventions")
    
    # Filters
    st.markdown("**Filter Students**")
    f_col1, f_col2, f_col3 = st.columns(3)
    
    with f_col1:
        school_filter = st.selectbox("Select School", ["All"] + list(df['School_Name'].unique()))
    with f_col2:
        risk_filter = st.selectbox("Risk Level", ["All", "High", "Medium", "Low"], index=1)
    with f_col3:
        search_id = st.text_input("Search by Student ID (e.g. TR10005)")
        
    # Apply Filters
    filtered_df = df.copy()
    if school_filter != "All":
        filtered_df = filtered_df[filtered_df['School_Name'] == school_filter]
    if risk_filter != "All":
        filtered_df = filtered_df[filtered_df['Risk_Level'] == risk_filter]
    if search_id:
        filtered_df = filtered_df[filtered_df['Student_ID'].str.contains(search_id, case=False)]
        
    display_cols = ['Student_ID', 'School_Name', 'Risk_Level', 'Dropout_Probability', 
                    'Top_Risk_Factors', 'Recommended_Interventions', 'Attendance_Percentage', 'Academic_Score']
                    
    # Format Probability for display
    styled_df = filtered_df[display_cols].copy()
    styled_df['Dropout_Probability'] = styled_df['Dropout_Probability'].apply(lambda x: f"{x:.1%}")
    
    st.dataframe(styled_df, height=500)
    
    # Export capability
    csv = styled_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Action Plan as CSV",
        data=csv,
        file_name='dropout_interventions_trichy.csv',
        mime='text/csv',
    )
    
st.markdown("---")
st.markdown("*(Demo Application - Machine Learning predictions are based on synthetic simulation parameters designed for Trichy District)*")
