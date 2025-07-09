import streamlit as st
import pandas as pd
import requests

# base_url = 'http://127.0.0.1:8080'
# base_url = 'https://soccer-fastapi-6bb8c5bd94-t5x29.us-central1.run.app'
base_url = 'http://soccer-fastapi-service.soccer-ml.svc.cluster.local'

st.title('Soccer Predictions')

df = None
dt = None

x_file = st.file_uploader('Upload your X file', type=['csv', 'xls', 'xlsx'])
if x_file:
    if x_file.name.endswith('csv'):
        df = pd.read_csv(x_file)
    else:
        df = pd.read_excel(x_file)

dtypes_file = st.file_uploader('Upload your dtypes.json file', type=['json'])
if dtypes_file:
    dt = pd.read_json(dtypes_file, typ='series')

st.dataframe(df)

if st.sidebar.button('Score Prediction'):
    if df is not None and dt is not None:
        url = f'{base_url}/predict_score_from_file'
        response = requests.post(url, files={
            "x_file": ("data.csv", df.to_csv(index=True), "text/csv"),
            "dtypes_file": ("dtypes.json", dt.to_json(), "application/json")
        })
        if response.status_code == 200:
            json_data = response.json()
            score_pred = pd.DataFrame(json_data)
            st.download_button('Download score predictions CSV', data=score_pred.to_csv(index=False), file_name='score_preds.csv', mime='text/csv')

if st.sidebar.button('Winner Prediction'):
    if df is not None and dt is not None:
        url = f'{base_url}/predict_result_from_file'
        response = requests.post(url, files={
            "x_file": ("data.csv", df.to_csv(index=True), "text/csv"),
            "dtypes_file": ("dtypes.json", dt.to_json(), "application/json")
        })
        if response.status_code == 200:
            json_data = response.json()
            winner_pred = pd.DataFrame(json_data)
            st.download_button('Download winner predictions CSV', data=winner_pred.to_csv(index=False), file_name='winner_preds.csv', mime='text/csv')
