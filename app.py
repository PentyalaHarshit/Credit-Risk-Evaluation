from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import Optional
import pandas as pd
import joblib
import os
import traceback

app = FastAPI(title="Credit Risk Prediction API")
templates = Jinja2Templates(directory="templates")

MODEL_PATH = "model/credit_risk_model.pkl"
COLUMNS_PATH = "model/model_columns.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Missing: {MODEL_PATH}")
if not os.path.exists(COLUMNS_PATH):
    raise FileNotFoundError(f"Missing: {COLUMNS_PATH}")

model = joblib.load(MODEL_PATH)
model_columns = joblib.load(COLUMNS_PATH)


class CreditRiskInput(BaseModel):
    person_age: Optional[float] = None
    person_income: Optional[float] = None
    person_home_ownership: Optional[str] = None
    person_emp_length: Optional[float] = None
    loan_intent: Optional[str] = None
    loan_grade: Optional[str] = None
    loan_amnt: Optional[float] = None
    loan_int_rate: Optional[float] = None
    loan_percent_income: Optional[float] = None
    cb_person_default_on_file: Optional[str] = None
    cb_person_cred_hist_length: Optional[float] = None


def prepare_input(input_dict: dict) -> pd.DataFrame:
    input_df = pd.DataFrame([input_dict])
    for col in model_columns:
        if col not in input_df.columns:
            input_df[col] = None
    return input_df[model_columns]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    try:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"result": None}
        )
    except Exception as e:
        traceback.print_exc()
        return PlainTextResponse(f"Home page error: {e}", status_code=500)


@app.post("/predict")
def predict_api(data: CreditRiskInput):
    try:
        input_df = prepare_input(data.model_dump())
        prediction = int(model.predict(input_df)[0])

        probability = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(input_df)[0]
            if len(probs) > 1:
                probability = float(probs[1])

        return JSONResponse({
            "prediction": prediction,
            "label": "High Risk" if prediction == 1 else "Low Risk",
            "probability_of_class_1": probability
        })
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/predict-form", response_class=HTMLResponse)
def predict_form(
    request: Request,
    person_age: float = Form(...),
    person_income: float = Form(...),
    person_home_ownership: str = Form(...),
    person_emp_length: float = Form(...),
    loan_intent: str = Form(...),
    loan_grade: str = Form(...),
    loan_amnt: float = Form(...),
    loan_int_rate: float = Form(...),
    loan_percent_income: float = Form(...),
    cb_person_default_on_file: str = Form(...),
    cb_person_cred_hist_length: float = Form(...)
):
    try:
        input_data = {
            "person_age": person_age,
            "person_income": person_income,
            "person_home_ownership": person_home_ownership,
            "person_emp_length": person_emp_length,
            "loan_intent": loan_intent,
            "loan_grade": loan_grade,
            "loan_amnt": loan_amnt,
            "loan_int_rate": loan_int_rate,
            "loan_percent_income": loan_percent_income,
            "cb_person_default_on_file": cb_person_default_on_file,
            "cb_person_cred_hist_length": cb_person_cred_hist_length
        }

        input_df = prepare_input(input_data)
        prediction = int(model.predict(input_df)[0])

        probability = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(input_df)[0]
            if len(probs) > 1:
                probability = float(probs[1])

        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "result": {
                    "prediction": prediction,
                    "label": "High Risk" if prediction == 1 else "Low Risk",
                    "probability_of_class_1": probability
                }
            }
        )
    except Exception as e:
        traceback.print_exc()
        return PlainTextResponse(f"Prediction form error: {e}", status_code=500)