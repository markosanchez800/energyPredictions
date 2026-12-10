# Energy Predictions

CS 171 final project: **Next-Day Household Energy Prediction**
Marko Sanchez, Mahika Kachhwaha, Arnav Chawla (San Jose State University)

GitHub repository: https://github.com/markosanchez800/energyPredictions

## Impacts and Vision

We predict how much power a household will use **tomorrow** (the next day's average `Global_active_power`, in kW) from the last 7 days of readings. Knowing tomorrow's usage ahead of time can help with budgeting, planning when to run heavy appliances, and spotting unusual days. We compare simple baselines, linear models, a random forest, an MLP and an LSTM on the same data split.

## Dataset

[Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) from the UCI Machine Learning Repository (CC BY 4.0). It has about 2 million one-minute readings from one house in Sceaux, France (Dec 2006 to Nov 2010).

You do **not** need to download anything by hand. Every script downloads the data automatically with `ucimlrepo` the first time it runs (needs an internet connection, about 1 minute).

What the scripts do to the data:
- drop rows with missing values (about 1.25% of minutes)
- average the minutes into one row per day, and drop days missing more than 10% of their minutes
- features: today's averages, the last 6 days of usage (lags), and day-of-week / month as sin and cos
- target: tomorrow's average power
- split by time: first 80% of days for training (1,089 days), last 20% for testing (273 days, late Jan to Nov 2010)

## Getting Started

### Install Dependencies

Use Python 3.10 or 3.11 (TensorFlow does not support the newest Python versions yet).

```sh
python -m venv venv
source venv/bin/activate          # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` lists pandas, numpy, scikit-learn, matplotlib, ucimlrepo and tensorflow with the versions we tested on.

`tensorflow` is only needed for `lstm_model.py` and `crossValidation.py --lstm`.

### Running the Program

Run the scripts from the main folder of the repo. They can be run in any order and each one is independent.

| Step | Command | What it does | Output |
|---|---|---|---|
| 1 | `python edaGraphs.py` | Exploratory graphs of the data | `graphs/dailyAverage.png`, `distribution.png`, `hourlyAverage.png`, `dayOfWeek.png`, `monthlyAverage.png`, `subMetering.png` |
| 2 | `python energyPredictions.py` | Trains and tests the naive baselines, Linear Regression, Ridge, Random Forest and MLP (grid search for the MLP), prints MAE / RMSE / R² on the test set, and draws the MLP training vs. validation loss | `Linear Regression_loss.png`, `Ridge_loss.png`, `RF_loss.png`, `MLP_loss.png`, `mlp_tran_val_loss.png` |
| 3 | `python randomForest.py` | Random forest on its own, with feature importance | `graphs/rfPredictions.png`, `graphs/rfFeatureImportance.png` |
| 4 | `python rfErrorAnalysis.py` | When the random forest is wrong (usage level, sudden changes, day of week, worst days) | `graphs/rfErrorAnalysis.png` |
| 5 | `python lstm_model.py` | LSTM on 7-day sequences: small tuning run, then final training with early stopping, test scores | `graphs/lstm_training_curve_final.png`, `graphs/lstm_actual_vs_predicted_final.png` |
| 6 | `python crossValidation.py` | 5-fold time series cross validation of every model on the training days only (add `--lstm` to include the LSTM) | `crossValidation_folds.csv`, `crossValidation_summary.csv`, `graphs/crossValidationRMSE.png` |

Each script takes under a minute on a laptop CPU (the MLP grid search in step 2 is the slowest part). No GPU is needed.

We also ran the neural networks on Google Colab (CPU runtime, no GPU, Python 3.13): `lstm_model.py` took about 1 min 19 s in total (LSTM tuning about 31 s, final training 12.5 s for 35 epochs) and `energyPredictions.py` with the MLP grid search took about 1 min 37 s. Random seeds are fixed at 42 so the numbers come out the same every run.

### Reading the training curves

`mlp_tran_val_loss.png` and `graphs/lstm_training_curve_final.png` show the loss (mean squared error) on the training days and on a validation set (the last 15% of the training days) after every epoch.
- Both lines going down = the model is still learning.
- Training loss still going down while validation loss flattens or goes up = the model starts to memorize the training days (overfitting). The best epoch is where the validation loss is lowest.
- For the LSTM, early stopping keeps the weights from that best epoch, so training stops by itself once validation loss stops improving for 8 epochs.

## Results

Test set (last 273 days):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Naive (tomorrow = today) | 0.211 | 0.291 | 0.245 |
| Naive (same day last week) | 0.244 | 0.331 | 0.017 |
| Linear Regression | 0.186 | 0.246 | 0.457 |
| Ridge | 0.183 | 0.242 | 0.475 |
| **Random Forest** | **0.176** | **0.235** | **0.504** |
| MLP | 0.180 | 0.240 | 0.484 |
| LSTM | 0.187 | 0.253 | 0.426 |

5-fold time series cross validation (training days only, mean ± std of RMSE):

| Model | RMSE |
|---|---|
| MLP | 0.271 ± 0.029 |
| Ridge | 0.271 ± 0.025 |
| Linear Regression | 0.280 ± 0.031 |
| Random Forest | 0.293 ± 0.044 |
| Naive (tomorrow = today) | 0.337 ± 0.016 |
| Naive (same day last week) | 0.358 ± 0.041 |
| LSTM | 0.408 ± 0.175 |

The random forest is best on the test period, but across the 5 folds the MLP and Ridge are best and the forest is less steady. The LSTM is weak on the early folds (only 184 to 365 training days) and gets much better as it gets more data (RMSE 0.66 on fold 1, 0.24 on fold 5).
