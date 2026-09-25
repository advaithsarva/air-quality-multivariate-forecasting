# data loading + features for beijing pm2.5 dataset
# hourly data -> daily, target is next day pm2.5
import os
import numpy as np
import pandas as pd

RAW_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pollution.csv"
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RAW_PATH = os.path.join(DATA_DIR, "pollution_raw.csv")

LAGS = [1, 2, 3, 7]
ROLL_WINDOWS = [3, 7]
TARGET = "pm25"


def load_raw():
    if not os.path.exists(RAW_PATH):
        os.makedirs(DATA_DIR, exist_ok=True)
        df = pd.read_csv(RAW_URL)
        df.to_csv(RAW_PATH, index=False)
    else:
        df = pd.read_csv(RAW_PATH)
    df.columns = [c.strip().lower().replace(".", "") for c in df.columns]
    df["date"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df.sort_values("date").set_index("date")
    df = df.dropna(subset=["pm25"])
    return df


def to_daily(df):
    wind = df["cbwd"].resample("D").agg(lambda s: s.mode().iat[0] if len(s) else np.nan)
    daily = df.resample("D").agg(
        {"pm25": "mean", "dewp": "mean", "temp": "mean", "pres": "mean",
         "iws": "mean", "is": "sum", "ir": "sum"}
    )
    daily["cbwd_dom"] = wind
    daily = pd.get_dummies(daily, columns=["cbwd_dom"], prefix="wind")
    return daily


def add_features(daily):
    d = daily.copy()
    for lag in LAGS:
        d["pm25_lag" + str(lag)] = d[TARGET].shift(lag)
    for w in ROLL_WINDOWS:
        # shift first so todays value isnt in the window
        d["pm25_roll_mean" + str(w)] = d[TARGET].shift(1).rolling(w).mean()
        d["pm25_roll_std" + str(w)] = d[TARGET].shift(1).rolling(w).std()

    # fourier terms for weekly and yearly seasonality
    t = np.arange(len(d))
    d["sin_week"] = np.sin(2 * np.pi * t / 7)
    d["cos_week"] = np.cos(2 * np.pi * t / 7)
    d["sin_year"] = np.sin(2 * np.pi * t / 365.25)
    d["cos_year"] = np.cos(2 * np.pi * t / 365.25)

    d["target_next"] = d[TARGET].shift(-1)
    d = d.dropna()
    return d


def build_dataset():
    raw = load_raw()
    daily = to_daily(raw)
    feats = add_features(daily)
    cols = [c for c in feats.columns if c != "target_next"]
    return feats, cols


if __name__ == "__main__":
    feats, cols = build_dataset()
    print(feats.shape)
    print(cols)
    print(feats.head())
