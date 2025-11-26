from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import pickle
import os

app = FastAPI(title="ML Prediction API")

# ---------- Lazy Load Model (fix for Vercel) ----------
model = None
model_columns = None

def load_artifacts():
    global model, model_columns

    if model is None:
        model_path = os.path.join(os.path.dirname(__file__), "trained_model.pkl")
        cols_path = os.path.join(os.path.dirname(__file__), "model_columns.pkl")

        with open(model_path, "rb") as f:
            model = pickle.load(f)

        with open(cols_path, "rb") as f:
            model_columns = pickle.load(f)

# ---------- Define Input Schema ----------
class InputData(BaseModel):
    Annual_Revenue: float
    EBIT_Operating_Profit: float
    Num_Employees: float
    Top3_Customers: float
    FX_Rate_INR: float
    Country_Risk: float
    Size_Adjustment: float
    Customer_Concentration: float

# ---------- Prediction Endpoint ----------
@app.post("/predict")
def predict(data: InputData):
    load_artifacts()  # Load files only when endpoint is hit

    x = np.zeros(len(model_columns))

    def set_val(col_name, value):
        if col_name in model_columns:
            x[model_columns.index(col_name)] = value

    set_val("Annual Revenue", data.Annual_Revenue)
    set_val("EBIT (Operating Profit)", data.EBIT_Operating_Profit)
    set_val("Number of Employees (Optional)", data.Num_Employees)
    set_val("Top 3 Customers % (Optional)", data.Top3_Customers)
    set_val("FX Rate to INR", data.FX_Rate_INR)
    set_val("Country Risk Factor", data.Country_Risk)
    set_val("Size Adjustment Factor", data.Size_Adjustment)
    set_val("Customer Concentration Adjustment", data.Customer_Concentration)

    prediction = model.predict([x])[0]

    pred_dict = {
        col: pred
        for col, pred in zip(
            [
                "EBIT (INR)",
                "Calculated Adjusted Multiple",
                "Enterprise Value (Mid-point)",
                "Low (Calculated)",
                "High (Calculated)",
                "Risk Comment",
                "Acquisition Score (0-100)",
            ],
            prediction,
        )
    }

    return {"prediction": pred_dict}

# Required by Vercel Python
handler = app
