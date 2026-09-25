# Results

Numbers are from `results.json` (`python model.py`).

Setup:
- 1647 daily rows, 23 features
- 5 walk-forward folds, 60 test days each, training set grows each fold
- scalers are fit on the training part of each fold only

## Seasonal naive

Prediction = today's value.

MAE 46.97, RMSE 63.61, MAPE 95.86%

## Linear regression

Plain OLS on standardized features.

MAE 41.47, RMSE 54.51, MAPE 93.08%

## LSTM

1 layer LSTM, Adam, MSE loss, 40 epochs. Grid search per fold over
lookback {7, 14}, hidden {16, 32}, lr {1e-3, 5e-3}, using the last part of
the training data as validation. Whole thing took about 22 seconds on CPU.

MAE 44.97, RMSE 59.02, MAPE 100.49%

Most folds picked lookback 14 and hidden 32, and all 5 picked lr 5e-3. So it
probably wanted more capacity / more epochs.

## Comparison

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Seasonal naive | 46.97 | 63.61 | 95.86% |
| Linear regression | **41.47** | **54.51** | **93.08%** |
| LSTM | 44.97 | 59.02 | 100.49% |

Linear regression is the best. I think the dataset is just too small for the
LSTM to beat it, especially since the lag and rolling features already give
linear regression most of the useful info. Didn't try a bigger search.

MAPE is high for all of them because there are days with really low PM2.5,
which blows up the percentage error.

## Bug I hit

At first I only scaled X and not y. The LSTM got MAE 86.7, which was worse
than even the naive baseline. PM2.5 goes from ~0 to 500+ so the loss was huge
and it didn't converge in 40 epochs. After scaling y (and inverse transforming
before computing metrics) it went down to 44.97.

## Tests

`python tests_smoke.py` - 7/7 pass. Checks for nulls, that lag1 is actually
the previous day, that the target is the next day, fold ordering, scaler only
fit on train, baseline metrics are finite, and MAE on a small example.
