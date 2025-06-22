from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel, ConfigDict, Field
import pandas as pd
from typing import List
from time import sleep
import json
import pandas as pd
import mlflow
import mlflow.sklearn
from fastapi import FastAPI
import mlflow.pyfunc
from pydantic import BaseModel
import uvicorn
from dotenv import load_dotenv


load_dotenv(override=True)
app = FastAPI()

mlflow.set_tracking_uri("http://35.224.56.84:5000")

logged_model = 'runs:/200944de66594cffb4f68b38787121d4/model_pipeline'

model = mlflow.pyfunc.load_model(logged_model)

class Df_str(BaseModel):
    data: str
    
class Row(BaseModel):

    Followers: int
    Following: int
    Posts: int
    Bio: int
    profile_picture: int
    external_link: int
    mutual_friends: int
    Threads: int
    Following_Followers: float
    Posts_Followers: float
    # fea_1: int
    # fea_2: float
    # fea_3: int
    # fea_4: float
    # fea_5: int
    # fea_6: int
    # fea_7: int
    # fea_8: int
    # fea_9: int
    # fea_10: int
    # fea_11: float
    # OVD_t1_mean: float
    # OVD_t1_max: int
    # OVD_t2_mean: float
    # OVD_t2_max: int
    # OVD_t3_mean: float
    # OVD_t3_max: int
    # pay_normal_mean: float
    # pay_normal_max: int
    # prod_code_median: float
    # update_date_mean: int
    # report_date_mean: int
    # prod_limit_mean: float
    # new_balance_mean: float
    # highest_balance_mean: float
        
class Dataframe(BaseModel):
    data: List[Row] = Field(..., description='')
 
@app.post('/predict_file')
async def predict_file(file: UploadFile = File(...)):
    X = pd.read_csv(file.file)
    res = model.predict(X)
    res = pd.DataFrame(res)
    return res.to_json(orient='records')

@app.post('/predict_str')
async def predict_str(df_str: Df_str):
    X = pd.read_json(df_str.data)
    res = model.predict(X)
    res = pd.DataFrame(res)
    return res.to_json(orient='records')

@app.post('/predict_each_col')
async def predict_each(data: Dataframe):
    X = pd.DataFrame.from_dict(json.loads(data.model_dump_json())['data'])
    res = model.predict(X)
    res = pd.DataFrame(res)
    return res.to_json()

@app.get("/")
def read_root():
    return {"message": "Hello from Cloud Run!"}

# @app.get('/getenv')
# async def get_environment():
#     return json.dumps({"GOOGLE_APPLICATION_CREDENTIALS": os.getenv("GOOGLE_APPLICATION_CREDENTIALS")})

# @app.get('/.env_read')
# async def read_env():
#     with open('.env', 'r') as f:
#         content = f.read()
        
#     return {"env_file": content}
    
    

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8080)
