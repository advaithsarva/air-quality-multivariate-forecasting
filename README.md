# air-quality-multivariate-forecasting

Next-day PM2.5 forecasting on the Beijing air quality dataset. Made for my
Applied Time Series course project (Track A - ML/DL forecasting).

Compares 3 models:
- seasonal naive (tomorrow = today)
- linear regression on engineered features
- LSTM (small grid search per fold)

All evaluated with walk-forward CV (5 folds, 60 test days each).

## Data

[Beijing PM2.5 dataset](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data)
(Liang et al. 2015), hourly data from 2010-2014 with pm2.5, dew point, temp,
pressure, wind direction/speed, snow and rain hours. I used the csv from
[jbrownlee's mirror](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pollution.csv).
It gets downloaded to `data/` the first time you run it.

I aggregated it to daily since the hourly version was too slow to train on my
laptop (CPU only). Ends up at 1647 days after dropping NaNs from the lags.

Features:
- lags: 1, 2, 3, 7 days
- rolling mean/std: 3 and 7 days
- fourier terms for weekly and yearly seasonality
- weather columns + one-hot wind direction

## How to run

```
pip install -r requirements.txt
python model.py
python tests_smoke.py
```

`model.py` writes results to `results.json`.

## Results

Average over 5 folds:

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Seasonal naive | 46.97 | 63.61 | 95.86% |
| Linear regression | **41.47** | **54.51** | **93.08%** |
| LSTM | 44.97 | 59.02 | 100.49% |

Linear regression ended up winning. The LSTM is better than naive but not
better than linear. Probably because there's only ~1600 rows and I only trained
for 40 epochs. More details in [RESULTS.md](RESULTS.md).

## TODO
- try hourly data
- bigger hyperparameter search for the LSTM
