from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np
import pandas as pd

# ---------- Load model and columns ----------
with open('trained_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('model_columns.pkl', 'rb') as f:
    model_columns = pickle.load(f)

app = FastAPI(title="ML Prediction API")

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
    # Create zero array for all columns
    x = np.zeros(len(model_columns))
    
    # Fill values
    def set_val(col_name, value):
        if col_name in model_columns:
            x[model_columns.index(col_name)] = value

    set_val('Annual Revenue', data.Annual_Revenue)
    set_val('EBIT (Operating Profit)', data.EBIT_Operating_Profit)
    set_val('Number of Employees (Optional)', data.Num_Employees)
    set_val('Top 3 Customers % (Optional)', data.Top3_Customers)
    set_val('FX Rate to INR', data.FX_Rate_INR)
    set_val('Country Risk Factor', data.Country_Risk)
    set_val('Size Adjustment Factor', data.Size_Adjustment)
    set_val('Customer Concentration Adjustment', data.Customer_Concentration)

    # Predict
    prediction = model.predict([x])[0]

    # Convert prediction to dictionary
    pred_dict = {col: pred for col, pred in zip(['EBIT (INR)',
                                                 'Calculated Adjusted Multiple',
                                                 'Enterprise Value (Mid-point)',
                                                 'Low (Calculated)',
                                                 'High (Calculated)',
                                                 'Risk Comment',
                                                 'Acquisition Score (0-100)'], prediction)}

    return {"prediction": pred_dict}
