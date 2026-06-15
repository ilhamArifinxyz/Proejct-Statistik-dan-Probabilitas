import pandas as pd
import joblib

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

df = pd.read_csv(
    "data/dataset_eth_halving.csv",
    sep=";"
)

df["eth_btc_ratio"] = (
    df["eth_price"] / df["btc_price"]
)

df["eth_return_pct"] = (
    df.groupby("cycle")["eth_price"]
      .transform(
          lambda s:
          ((s - s.iloc[0]) / s.iloc[0]) * 100
      )
)


X = df[
    [
        "days_after_halving",
        "btc_price",
        "eth_btc_ratio"
    ]
]

y = df["eth_return_pct"]

model = joblib.load("model.pkl")

# Prediksi
y_pred = model.predict(X)

print("R² Score :", r2_score(y, y_pred))
print("MAE      :", mean_absolute_error(y, y_pred))
print("MSE      :", mean_squared_error(y, y_pred))