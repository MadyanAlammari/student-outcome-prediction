"""Streamlit interface for the complete preprocessing/model pipeline."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / 'artifacts'
st.set_page_config(page_title='Student Outcome Prediction', layout='centered')
st.title('Student Outcome Prediction')
st.caption('Course-level Pass / Fail research prototype. Predictions support review and are not final academic decisions.')
needed = ['student_model.pkl', 'model_features.pkl', 'main_df_model_input.csv', 'metrics.json']
if any(not (ARTIFACTS / f).is_file() for f in needed):
    st.info('Download OULAD into data/ and run: python student.py. This creates the required artifacts.')
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(ARTIFACTS / 'student_model.pkl'), joblib.load(ARTIFACTS / 'model_features.pkl')

@st.cache_data
def load_students():
    return pd.read_csv(ARTIFACTS / 'main_df_model_input.csv')

model, features = load_model()
students = load_students()
metrics = json.loads((ARTIFACTS / 'metrics.json').read_text())
st.write(f"Inputs use information available through course day {metrics['cutoff_day']}.")

def show_prediction(frame):
    pred = int(model.predict(frame[features])[0])
    index = list(model.classes_).index(pred)
    probability = float(model.predict_proba(frame[features])[0][index])
    st.success(f"Predicted outcome: {'Pass' if pred else 'Fail'}")
    st.caption(f'Model probability: {probability:.1%}. This is not a calibrated confidence guarantee.')

st.subheader('Look up an enrollment')
student_id = st.number_input('Student ID', min_value=0, step=1)
matches = students[students.id_student == student_id]
if not matches.empty:
    index = st.selectbox('Course / presentation', list(range(len(matches))), format_func=lambda i: f"{matches.iloc[i].code_module} / {matches.iloc[i].code_presentation}")
    row = matches.iloc[[index]]
    st.dataframe(row[features], width='stretch')
    if st.button('Predict selected enrollment'):
        show_prediction(row)
else:
    st.info('Enter a student ID present in the prepared dataset.')

st.subheader('Manual prediction')
with st.form('manual'):
    values = {
        'avg_score': st.number_input('Average assessment score by cutoff', 0., 100., 70.),
        'total_clicks': st.number_input('Total clicks by cutoff', min_value=0, value=2000),
        'days_active': st.number_input('Active days by cutoff', min_value=0, max_value=metrics['cutoff_day'] + 1, value=min(25, metrics['cutoff_day'] + 1)),
        'withdrew': st.selectbox('Withdrawal recorded by cutoff', [0, 1]),
        'studied_credits': st.number_input('Studied credits', min_value=0, value=60),
        'num_of_prev_attempts': st.number_input('Previous attempts', min_value=0, value=0),
    }
    for field in ['gender', 'disability', 'region', 'highest_education', 'imd_band', 'age_band']:
        options = sorted(students[field].dropna().astype(str).unique().tolist())
        values[field] = st.selectbox(field.replace('_', ' ').title(), options)
    if st.form_submit_button('Predict outcome'):
        show_prediction(pd.DataFrame([values]))
