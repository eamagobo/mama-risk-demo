# Libraries
import pandas as pd
import streamlit as st
import joblib

# Set Page Configuration
st.set_page_config(page_title='Maternal Risk AI',
                  page_icon = '🤰',
                  layout='wide')

# Load Machine Learning Model
@st.cache_resource
def load_model():
    return joblib.load('model.pkl')

model = load_model()

# Application Header
st.title('Maternal Risk Prediction System')
st.write(
    'An educational demonstration of a'
    'Machine Learning prediction application'
)
st.divider()

# Patient Information
st.subheader('Patient Clinical Information')

col1, col2 = st.columns(2)
with col1:
    age = st.number_input('Maternal Age (Years)', 18, 60, 25)
    parity = st.number_input('Parity', 0, 12, 1)
    gestational_age = st.number_input(
    "Gestational Age (weeks)", min_value=1, max_value=45,value=20, step=1)
    systolic_bp = st.number_input('Systolic BP(mm/Hg)', 100, 190, 120)
with col2:
    diastolic_bp = st.number_input('Diastolic BP(mm/Hg)', 40, 120, 80)
    anc_visits = st.number_input('Number of ANC Visits', 0, 9, 4)
    heamoglobin = st.number_input('Haemoglobin Level (g/dL)', 4.1, 14.6, 7.0)
st.divider()

# Prediction
if st.button('Generate Prediction', type='primary'):
    patient_data = pd.DataFrame([{
        'age': age,
        'parity': parity,
        'gestational_age': gestational_age,
        'systolic_bp': systolic_bp,
        'diastolic_bp': diastolic_bp,
        'anc_visits': anc_visits,
        'heamoglobin': heamoglobin
    }])
    prediction = model.predict(patient_data)[0]
    probabilities = model.predict_proba(patient_data)[0]
    probability = probabilities[1]*100


# Display Results
    st.subheader('Prediction Results')
    col1, col2 = st.columns(2)
    with col1:
        st.metric('Predicted Class',str(prediction))
    with col2:
        st.metric( 'Class 1 Model Probability', f'{probability:.2f}%')

    if prediction ==1:
        st.error('Class 1 Predicted')
    else:
        st.success('Class 0 Predicted')
    st.progress(float(probability/100))

    st.caption('This is a simulated model demonstration,'
              'not clinically validated risk assessment.')