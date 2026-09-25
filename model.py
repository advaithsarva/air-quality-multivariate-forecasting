# naive vs linear regression vs lstm for next day pm2.5
# walk forward cv (expanding window)
import json
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from pipeline import build_dataset

N_FOLDS = 5
TEST_DAYS = 60
LOOKBACKS = [7, 14]
HIDDENS = [16, 32]
LRS = [1e-3, 5e-3]
EPOCHS = 40
SEED = 42


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    nz = y_true != 0  # avoid divide by zero
    if nz.any():
        mape = float(np.mean(np.abs(err[nz] / y_true[nz])) * 100)
    else:
        mape = float("nan")
    return {"mae": mae, "rmse": rmse, "mape": mape}


def make_folds(n):
    folds = []
    for i in range(N_FOLDS):
        end = n - i * TEST_DAYS
        start = end - TEST_DAYS
        if start <= 100:
            break
        folds.append((start, end))
    folds.reverse()
    return folds


def seasonal_naive(y, folds):
    # just use todays value as tomorrows prediction
    res = []
    for start, end in folds:
        res.append(metrics(y[start:end], y[start - 1:end - 1]))
    return res


def linear_baseline(X, y, folds):
    res = []
    for start, end in folds:
        scaler = StandardScaler().fit(X[:start])
        lr = LinearRegression().fit(scaler.transform(X[:start]), y[:start])
        pred = lr.predict(scaler.transform(X[start:end]))
        res.append(metrics(y[start:end], pred))
    return res


class LSTMForecaster(nn.Module):
    def __init__(self, n_features, hidden):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def make_windows(X, y, lookback):
    xs = []
    ys = []
    for i in range(lookback, len(X) + 1):
        xs.append(X[i - lookback:i])
        ys.append(y[i - 1])
    return np.array(xs), np.array(ys)


def train_lstm(X_train, y_train, X_val, y_val, lookback, hidden, lr):
    torch.manual_seed(SEED)
    xs = StandardScaler().fit(X_train)
    Xtr = xs.transform(X_train)
    Xva = xs.transform(X_val)
    # need to scale y as well, it didnt train properly without this
    ys = StandardScaler().fit(y_train.reshape(-1, 1))
    ytr = ys.transform(y_train.reshape(-1, 1)).ravel()
    yva = ys.transform(y_val.reshape(-1, 1)).ravel()

    Xtr_w, ytr_w = make_windows(Xtr, ytr, lookback)
    # add last part of train in front so first val window isnt empty
    Xva_w, yva_w = make_windows(np.concatenate([Xtr[-lookback:], Xva]),
                                np.concatenate([ytr[-lookback:], yva]), lookback)
    Xva_w = Xva_w[-len(y_val):]
    yva_w = yva_w[-len(y_val):]

    model = LSTMForecaster(X_train.shape[1], hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    Xt = torch.tensor(Xtr_w, dtype=torch.float32)
    yt = torch.tensor(ytr_w, dtype=torch.float32)
    for epoch in range(EPOCHS):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(Xt), yt)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(Xva_w, dtype=torch.float32)).numpy()
    pred = ys.inverse_transform(pred.reshape(-1, 1)).ravel()
    true = ys.inverse_transform(yva_w.reshape(-1, 1)).ravel()
    return metrics(true, pred)


def tune_lstm(X_train, y_train, X_test, y_test):
    # use end of the train data as validation for picking params
    cut = max(len(X_train) - TEST_DAYS, int(len(X_train) * 0.8))
    best_rmse = None
    best_params = None
    for lookback in LOOKBACKS:
        for hidden in HIDDENS:
            for lr in LRS:
                m = train_lstm(X_train[:cut], y_train[:cut], X_train[cut:], y_train[cut:],
                               lookback, hidden, lr)
                if best_rmse is None or m["rmse"] < best_rmse:
                    best_rmse = m["rmse"]
                    best_params = {"lookback": lookback, "hidden": hidden, "lr": lr}
    test_m = train_lstm(X_train, y_train, X_test, y_test, **best_params)
    return test_m, best_params


def avg(res):
    return {k: float(np.mean([r[k] for r in res])) for k in ["mae", "rmse", "mape"]}


def run():
    feats, cols = build_dataset()
    X = feats[cols].values.astype(np.float32)
    y = feats["target_next"].values.astype(np.float32)
    folds = make_folds(len(feats))

    naive = seasonal_naive(y, folds)
    linear = linear_baseline(X, y, folds)

    lstm = []
    lstm_params = []
    t0 = time.time()
    for start, end in folds:
        m, p = tune_lstm(X[:start], y[:start], X[start:end], y[start:end])
        print("fold", len(lstm) + 1, m, p)
        lstm.append(m)
        lstm_params.append(p)
    train_time = time.time() - t0

    results = {
        "n_rows": len(feats),
        "n_features": len(cols),
        "n_folds": len(folds),
        "test_days_per_fold": TEST_DAYS,
        "seasonal_naive": {"per_fold": naive, "avg": avg(naive)},
        "linear_regression": {"per_fold": linear, "avg": avg(linear)},
        "lstm": {"per_fold": lstm, "avg": avg(lstm), "params_per_fold": lstm_params},
        "lstm_total_train_seconds": round(train_time, 1),
    }
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run()
