import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

df = pd.read_csv(r"C:\Users\ranad\OneDrive\Desktop\DATA AI ML\deep\indian_crop\Indian_crop_production_yield_dataset.csv")
df = df.dropna(subset=['yield'])

X = df.drop(columns=["Production","yield"])
y = df["yield"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

cat_cols = X_train.select_dtypes(include=["object", "string", "category"]).columns
num_cols = X_train.select_dtypes(include='number').columns

encoder = OneHotEncoder(handle_unknown='ignore',
    sparse_output=False
)
X_train_cat = encoder.fit_transform(X_train[cat_cols])
X_test_cat = encoder.transform(X_test[cat_cols])

scaler = StandardScaler()
X_train_num = scaler.fit_transform(X_train[num_cols])
X_test_num = scaler.transform(X_test[num_cols])

X_train_final = np.hstack([X_train_cat, X_train_num]).astype('float32')
X_test_final = np.hstack([X_test_cat, X_test_num]).astype('float32')

y_scaler = StandardScaler()
y_train_scaled = y_scaler.fit_transform(y_train.values.reshape(-1, 1)).astype('float32')

model = Sequential([
    Input(shape=(X_train_final.shape[1],)),
    Dense(32, activation="relu"),
    Dense(16, activation="relu"),
    Dense(1)
])

model.compile(optimizer="adam", loss="mse", metrics=["mae"])

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)
reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5,
    min_lr=0.00001
)

history = model.fit(
    X_train_final,
    y_train_scaled,
    epochs=100,
    batch_size=128,
    validation_split=0.2,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

y_pred_scaled = model.predict(X_test_final)
y_pred = y_scaler.inverse_transform(y_pred_scaled)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
print(f"MAE:{mae}\nMSE:{mse}\nRMSE:{rmse}\nR2:{r2}")

model.save("crop_yield_model.keras")

with open("encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open("y_scaler.pkl", "wb") as f:
    pickle.dump(y_scaler, f)
with open("columns.pkl", "wb") as f:
    pickle.dump({"cat_cols":list(cat_cols),"num_cols":list(num_cols)},f)
    
print("Model and preprocessing objects saved successfully!")
    