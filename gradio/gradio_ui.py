import gradio as gr
import pandas as pd
import requests
import io

# base_url = 'http://127.0.0.1:8080'
# base_url = 'https://fastapi-service-es-883635638663.us-central1.run.app'
base_url = 'http://soccer-fastapi-service.soccer-ml.svc.cluster.local'

def predict_score(X, dtypes):
    if X.name.endswith('.csv'):
        df = pd.read_csv(X)
    else:
        df = pd.read_excel(X)

    dt_file = pd.read_json(dtypes, typ='series')

    url = f'{base_url}/predict_score_from_file'
    response = requests.post(url, files={
        'x_file': ('data.csv', df.to_csv(index=False), 'text/csv'),
        'dtypes_file': ('dtypes.json', dt_file.to_json(), 'application/json')
    })

    if response.status_code == 200:
        json_data = response.json()
        return pd.DataFrame(json_data)

def predict_result(X, dtypes):
    if X.name.endswith('.csv'):
        df = pd.read_csv(X)
    else:
        df = pd.read_excel(X)

    dt_file = pd.read_json(dtypes, typ='series')

    url = f'{base_url}/predict_result_from_file'
    response = requests.post(url, files={
        'x_file': ('data.csv', df.to_csv(index=False), 'text/csv'),
        'dtypes_file': ('dtypes.json', dt_file.to_json(), 'application/json')
    })

    if response.status_code == 200:
        json_data = response.json()
        return pd.DataFrame(json_data)

def export_csv(dataframe):
    filepath = "/tmp/export.csv"
    dataframe.to_csv(filepath, index=False)
    return filepath

with gr.Blocks() as demo:
    with gr.Row():
        upload = gr.File(label="Upload CSV/Excel", file_types=[".csv", ".xls", ".xlsx"])
        upload_dt = gr.File(label="Upload dtypes.json", file_types=[".json"])

    with gr.Row():
        btn_predict_score = gr.Button("Predict Score")
        btn_predict_result = gr.Button("Predict Result")

    with gr.Row():
        df_output_score = gr.Dataframe(label="Score Predictions")
        df_output_result = gr.Dataframe(label="Result Predictions")

    with gr.Row():
        export_score_btn = gr.Button("Export Score Predictions to CSV")
        export_result_btn = gr.Button("Export Result Predictions to CSV")

    with gr.Row():
        download_preds_score = gr.File(label="Download Score Predictions", interactive=True, visible=True)
        download_preds_result = gr.File(label="Download Result Predictions", interactive=True, visible=True)

    btn_predict_score.click(fn=predict_score, inputs=[upload, upload_dt], outputs=df_output_score)
    btn_predict_result.click(fn=predict_result, inputs=[upload, upload_dt], outputs=df_output_result)

    export_score_btn.click(fn=export_csv, inputs=df_output_score, outputs=download_preds_score)
    export_result_btn.click(fn=export_csv, inputs=df_output_result, outputs=download_preds_result)

demo.launch(server_name="0.0.0.0", server_port=7860)
