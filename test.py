import pandas as pd
import numpy as np
import pickle

from tensorflow.keras.models import load_model
model = load_model("crop_yield_model.keras")

with open("encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("y_scaler.pkl", "rb") as f:
    y_scaler = pickle.load(f)

with open("columns.pkl", "rb") as f:
    columns = pickle.load(f)

cat_cols = columns["cat_cols"]
num_cols = columns["num_cols"]

def predict_yield(state, district, year, season, crop, area):

    new_crop = pd.DataFrame({
        "State_Name": [state],
        "District_Name": [district],
        "Crop_Year": [year],
        "Season": [season],
        "Crop": [crop],
        "Area": [area]
    })

    new_crop_cat = encoder.transform(new_crop[cat_cols])

    new_crop_num = scaler.transform(new_crop[num_cols])

    new_crop_final = np.hstack([
        new_crop_cat,
        new_crop_num
    ]).astype("float32")

    new_prediction = model.predict(new_crop_final)

    prediction = y_scaler.inverse_transform(new_prediction)

    return float(prediction[0][0])