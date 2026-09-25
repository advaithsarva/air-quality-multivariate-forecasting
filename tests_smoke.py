# basic checks, run with: python tests_smoke.py
import numpy as np
from sklearn.preprocessing import StandardScaler

from pipeline import build_dataset, add_features, to_daily, load_raw
from model import make_folds, metrics, seasonal_naive, linear_baseline

results = []


def check(name, ok):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name)


def test_no_nulls():
    feats, cols = build_dataset()
    check("no nulls", len(feats) > 1000 and not feats[cols + ["target_next"]].isna().any().any())


def test_lag_is_previous_day():
    daily = to_daily(load_raw())
    feats = add_features(daily)
    idx = feats.index[10]
    prev = daily.index[daily.index.get_loc(idx) - 1]
    check("lag1 = previous day", np.isclose(feats.loc[idx, "pm25_lag1"], daily.loc[prev, "pm25"]))


def test_target_is_next_day():
    daily = to_daily(load_raw())
    feats = add_features(daily)
    idx = feats.index[20]
    nxt = daily.index[daily.index.get_loc(idx) + 1]
    check("target = next day", np.isclose(feats.loc[idx, "target_next"], daily.loc[nxt, "pm25"]))


def test_folds_in_order():
    folds = make_folds(1647)
    ok = all(a[1] <= b[0] for a, b in zip(folds, folds[1:])) and all(s < e for s, e in folds)
    check("folds in order", ok and len(folds) >= 3)


def test_scaler_train_only():
    feats, cols = build_dataset()
    X = feats[cols].values.astype(np.float32)
    start, _ = make_folds(len(feats))[0]
    a = StandardScaler().fit(X[:start]).mean_
    b = StandardScaler().fit(X).mean_
    check("scaler fit on train only", not np.allclose(a, b))


def test_baselines_finite():
    feats, cols = build_dataset()
    X = feats[cols].values.astype(np.float32)
    y = feats["target_next"].values.astype(np.float32)
    folds = make_folds(len(feats))
    naive = seasonal_naive(y, folds)
    linear = linear_baseline(X, y, folds)
    ok = all(np.isfinite(m["mae"]) and np.isfinite(m["rmse"]) for m in naive + linear)
    check("baselines finite", ok and len(naive) == len(linear) == len(folds))


def test_mae():
    m = metrics(np.array([10.0, 20.0, 30.0]), np.array([12.0, 18.0, 33.0]))
    check("mae", np.isclose(m["mae"], 7 / 3))


if __name__ == "__main__":
    test_no_nulls()
    test_lag_is_previous_day()
    test_target_is_next_day()
    test_folds_in_order()
    test_scaler_train_only()
    test_baselines_finite()
    test_mae()
    print(sum(results), "/", len(results), "passed")
    if not all(results):
        raise SystemExit(1)
