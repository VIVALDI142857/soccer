from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import pandas as pd
import mlflow.sklearn
from dotenv import load_dotenv
import uvicorn

load_dotenv(override=True)
app = FastAPI()

home_team_score_regressor = mlflow.sklearn.load_model(
    'gs://mlflow_gt/mlruns/17/4300496c21854a798c0b013cf3ec4785/artifacts/catboost_home'
)
away_team_score_regressor = mlflow.sklearn.load_model(
    'gs://mlflow_gt/mlruns/17/9e907798cf694ca4b17055b3f67fa052/artifacts/catboost_away'
)
winner_classifier = mlflow.sklearn.load_model(
    'gs://mlflow_gt/mlruns/19/5c7489eb43a1464bb25d3422f51dbbc6/artifacts/catboost_home'
)

@app.post('/predict_score_from_file')
async def predict_score_from_file(x_file: UploadFile = File(...), dtypes_file: UploadFile = File(...)):
    dtypes = pd.read_json(dtypes_file.file, typ='series')
    X = pd.read_csv(x_file.file, dtype=dtypes.to_dict(), index_col=0)
    home_score = pd.Series(home_team_score_regressor.predict(X), name='home_team_score').astype(int)
    away_score = pd.Series(away_team_score_regressor.predict(X), name='away_team_score').astype(int)
    res = pd.concat([home_score, away_score], axis=1)
    return JSONResponse(content=res.to_dict(orient='records'))

@app.post('/predict_result_from_file')
async def predict_result_from_file(x_file: UploadFile = File(...), dtypes_file: UploadFile = File(...)):
    dtypes = pd.read_json(dtypes_file.file, typ='series')
    X = pd.read_csv(x_file.file, dtype=dtypes.to_dict(), index_col=0)
    winner_pred = winner_classifier.predict(X)
    winner_pred_df = pd.DataFrame(winner_pred, columns=['result'])
    return JSONResponse(content=winner_pred_df.to_dict(orient='records'))

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8080)
