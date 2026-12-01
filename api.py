"""Local educational API, with strict schema and no persistence of input."""
import os,json, math
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
import pandas as pd
import joblib
from train import ROOT, NUM, CAT
app=FastAPI(title='Credit Risk Research Lab')
class Scenario(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    duration:float=Field(gt=0); amount:float=Field(gt=0); installment:float=Field(ge=1,le=4); credits:float=Field(ge=1)
    checking:str; history:str; purpose:str; savings:str; employment:str; other_plans:str
@app.get('/health')
def health(): return {'status':'ok','purpose':'educational only'}
@app.post('/predict')
def predict(s:Scenario):
    mode=os.getenv('CREDIT_MODE','smoke')
    if mode not in ('smoke','real'): raise HTTPException(503,'Invalid mode')
    folder=ROOT/'artifacts'/mode
    if not (folder/'browser_model.json').exists(): raise HTTPException(503,'Train model first')
    m=json.loads((folder/'browser_model.json').read_text()); r=s.model_dump()
    for c in NUM:
        if not m['bounds'][c][0]<=r[c]<=m['bounds'][c][1]: raise HTTPException(422,f'{c} outside training range')
    for c in CAT:
        if r[c] not in m['effects'][c]: raise HTTPException(422,f'Unknown {c}')
    score=joblib.load(folder/'scorecard.joblib'); p=float(score.predict_proba(pd.DataFrame([r]))[0,1]); return {'mode':m['mode'],'bad_risk_probability':p,'model':'uncalibrated logistic scorecard','educational_only':True}
