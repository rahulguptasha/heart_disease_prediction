import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# Set page configuration
st.set_page_config(
    page_title="Heart Disease Prediction App",
    page_icon="❤️",
    layout="centered"
)

# Load data and train model
@st.cache_resource
def train_knn_model():
    # Load the dataset
    df = pd.read_csv("heart.csv")
    
    # Split features and target (Assuming 'target' or 'output' is the last column)
    X = df.drop(columns=[df.columns[-1]])
    y = df[df.columns[-1]]
    
    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Initialize and train KNN (n_neighbors=5 or 7 usually works best for >85% accuracy)
    knn = KNeighborsClassifier(n_neighbors=7)
    knn.fit(X_train_scaled, y_train)
    
    accuracy = knn.score(X_test_scaled, y_test)
    
    return knn, scaler, accuracy

# Initialize model and scaler
try:
    model, scaler, model_accuracy = train_knn_model()
except Exception as e:
    st.error(f"Make sure 'heart.csv' is in the same directory. Error: {e}")
    st.stop()

# Title and header
st.title("❤️ Heart Disease Predictor")
st.write(f"This application uses a KNN Classifier model to predict the likelihood of heart disease.")
st.info(f"📈 Current Model Testing Accuracy: **{model_accuracy * 100:.2f}%**")

st.subheader("Patient Health Metrics Input")

# Create two columns for the input form to keep it compact
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age (years)", min_value=1, max_value=120, value=45)
    sex = st.selectbox("Sex", options=[1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
    cp = st.selectbox("Chest Pain Type (cp)", options=[0, 1, 2, 3], 
                      format_func=lambda x: f"Type {x}")
    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=250, value=120)
    chol = st.number_input("Serum Cholestoral (mg/dl)", min_value=100, max_value=600, value=200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[1, 0], format_func=lambda x: "True" if x == 1 else "False")
    restecg = st.selectbox("Resting Electrocardiographic Results", options=[0, 1, 2])

with col2:
    thalach = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=250, value=150)
    exang = st.selectbox("Exercise Induced Angina", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
    oldpeak = st.number_input("ST Depression Induced by Exercise", min_value=0.0, max_value=10.0, value=0.0, step=0.1)
    slope = st.selectbox("Slope of the Peak Exercise ST Segment", options=[0, 1, 2])
    ca = st.selectbox("Number of Major Vessels Colored by Fluoroscopy (0-4)", options=[0, 1, 2, 3, 4])
    thal = st.selectbox("Thalassemia (thal)", options=[0, 1, 2, 3], 
                        format_func=lambda x: {0: "Normal", 1: "Fixed Defect", 2: "Reversable Defect", 3: "Unknown"}.get(x, x))

# Predict button
st.markdown("---")
if st.button("Predict Heart Health Status", type="primary"):
    # Structure the inputs into a dataframe matching the feature names exactly
    input_data = pd.DataFrame([{
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol,
        'fbs': fbs, 'restecg': restecg, 'thalach': thalach, 'exang': exang,
        'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal
    }])
    
    # Scale input data using the trained scaler
    scaled_input = scaler.transform(input_data)
    
    # Run prediction
    prediction = model.predict(scaled_input)[0]
    prediction_proba = model.predict_proba(scaled_input)[0]

    # Display results
    st.subheader("Prediction Result")
    if prediction == 1:
        st.error(f"⚠️ **High Risk:** The model indicates a presence of heart disease (Confidence: {prediction_proba[1]*100:.1f}%). Please consult a doctor.")
    else:
        st.success(f"✅ **Low Risk:** The model indicates an absence of heart disease (Confidence: {prediction_proba[0]*100:.1f}%).")