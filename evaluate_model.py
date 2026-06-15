import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression

df = pd.read_csv(
    "data/dataset_eth_halving.csv",
    sep=";"
)

df["btc_price"] = (
    df["btc_price"]
    .str.replace(",", ".")
    .astype(float)
)

df["eth_price"] = (
    df["eth_price"]
    .str.replace(",", ".")
    .astype(float)
)

# Rasio ETH terhadap BTC
df["eth_btc_ratio"] = (
    df["eth_price"] / df["btc_price"]
)

# Return ETH relatif terhadap hari pertama tiap siklus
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

model = LinearRegression()

model.fit(X, y)

joblib.dump(model, "model.pkl")

print("Model berhasil disimpan.")

print("\nPersamaan Regresi:")

print(
    f"ETH Return = "
    f"{model.intercept_:.4f}"
    f" + ({model.coef_[0]:.4f})*days_after_halving"
    f" + ({model.coef_[1]:.8f})*btc_price"
    f" + ({model.coef_[2]:.4f})*eth_btc_ratio"
)