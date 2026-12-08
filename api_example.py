"""Service d'inférence local FD001 : uvicorn api_example:api --port 8000."""
from functools import lru_cache
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app import ROOT, predict_new, add_anomaly

api = FastAPI(title='AeroPredict API')

class History(BaseModel):
    measurements: list[dict[str, float]]

@lru_cache(maxsize=1)
def models():
    bundle = joblib.load(ROOT/'models/rul_model.pkl')
    path = ROOT/'models/anomaly_model.pkl'
    return bundle, joblib.load(path) if path.exists() else None

@api.get('/health')
def health():
    return {'status': 'up'}

@api.post('/predict')
def predict(history: History):
    try:
        bundle, anomaly = models()
        data = add_anomaly(predict_new(pd.DataFrame(history.measurements),bundle),anomaly)
        last = data.groupby('engine_id').tail(1)
        cols = ['engine_id','cycle','RUL_predicted']
        if anomaly is not None:
            cols += ['anomaly_score','anomaly_alert']
        return {'predictions': last[cols].astype(object).where(pd.notna(last[cols]),None).to_dict('records')}
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
