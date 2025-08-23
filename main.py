from fastapi import FastAPI, HTTPException, Query
import pickle
import numpy as np
import os
import warnings

# ignore sklearn warnings
warnings.filterwarnings("ignore")

# Load model once at startup
script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, "model", "salary_model.pkl")

with open(model_path, "rb") as f:
    lin_reg = pickle.load(f)

# FastAPI app
app = FastAPI(title="Salary Prediction API")

# GET endpoint with query param
@app.get("/predict")
async def predict_salary(exp: float = Query(..., ge=0, description="Years of experience")):
    try:
        salary_pred = lin_reg.predict(np.array([[exp]]))
        return {"experience": exp, "predictedSalary": float(salary_pred[0])}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
