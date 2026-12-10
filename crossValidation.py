# Cross validation for all of our models
# We use TimeSeriesSplit (5 folds) on the training part of the data (first 80% of days)
# so every fold trains on the past and validates on the days right after it.
# The test set (last 20%) is never touched here, it stays the same as in energyPredictions.py.
#
# Run:  python crossValidation.py          (baselines, linear, ridge, random forest, MLP)
#       python crossValidation.py --lstm   (also runs the LSTM on the same folds, needs tensorflow)

import sys
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 42
N_FOLDS = 5


def buildDailyData():
    # same cleaning + features as energyPredictions.py so the numbers line up
    raw = fetch_ucirepo(id=235).data.features.copy()
    raw['dateTime'] = pd.to_datetime(raw['Date'] + ' ' + raw['Time'], format='%d/%m/%Y %H:%M:%S')
    raw = raw.drop(columns=['Date', 'Time'])
    for col in raw.columns.drop('dateTime'):
        raw[col] = pd.to_numeric(raw[col], errors='coerce')
    raw = raw.dropna().sort_values('dateTime').set_index('dateTime')

    cols = ['Global_active_power', 'Global_reactive_power', 'Voltage',
            'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']
    daily = raw[cols].resample('D').mean()
    daily['n_mins'] = raw['Global_active_power'].resample('D').count()
    daily.loc[daily['n_mins'] < 1296, :] = np.nan   # drop days missing more than 10% of minutes
    daily['energy_kwh'] = daily['Global_active_power']

    data = daily[['energy_kwh', 'Global_reactive_power', 'Voltage',
                  'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']].copy()
    for k in range(1, 7):
        data[f'energy_lag{k}'] = daily['energy_kwh'].shift(k)
    data['target'] = daily['energy_kwh'].shift(-1)
    target = data.index + pd.Timedelta(days=1)
    data['dow_sin'] = np.sin(2 * np.pi * target.dayofweek / 7)
    data['dow_cos'] = np.cos(2 * np.pi * target.dayofweek / 7)
    data['mon_sin'] = np.sin(2 * np.pi * target.month / 12)
    data['mon_cos'] = np.cos(2 * np.pi * target.month / 12)
    return data.dropna()


def scores(yTrue, yPred):
    return {'MAE': mean_absolute_error(yTrue, yPred),
            'RMSE': np.sqrt(mean_squared_error(yTrue, yPred)),
            'R2': r2_score(yTrue, yPred)}


def makeModels():
    # settings are the ones picked in energyPredictions.py
    # (MLP grid search picked hidden (32,), alpha 10; ridge alpha is picked again inside each fold)
    return {
        'Linear Regression': LinearRegression(),
        'Ridge': None,  # handled below, alpha is chosen on the fold's own training data
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1),
        'MLP': TransformedTargetRegressor(
            regressor=MLPRegressor(hidden_layer_sizes=(32,), alpha=10, max_iter=2000, random_state=SEED),
            transformer=StandardScaler()),
    }


def pickRidgeAlpha(Z, y):
    # small inner time series split just for the ridge alpha (no peeking at the fold's validation days)
    best, bestErr = 1.0, np.inf
    for a in np.logspace(-2, 3, 20):
        errs = []
        for tr, va in TimeSeriesSplit(3).split(Z):
            m = Ridge(alpha=a).fit(Z[tr], y[tr])
            errs.append(mean_squared_error(y[va], m.predict(Z[va])))
        if np.mean(errs) < bestErr:
            best, bestErr = a, np.mean(errs)
    return best


def lstmFold(Zall, yAll, trainIdx, valIdx, seqLen=7):
    # LSTM with the best settings from lstm_model.py (64 units, dropout 0.3, lr 0.001)
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping

    def seqs(idx):
        idx = [i for i in idx if i >= seqLen - 1]
        X = np.array([Zall[i - seqLen + 1:i + 1] for i in idx])
        return X, yAll[idx]

    Xtr, ytr = seqs(trainIdx)
    Xva, yva = seqs(valIdx)
    cut = int(len(Xtr) * 0.85)   # last 15% of the fold's training days for early stopping
    # same seeding as lstm_model.py so the LSTM gives the same numbers every run
    os.environ['PYTHONHASHSEED'] = str(SEED)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)   # sets python, numpy and tensorflow seeds
    model = Sequential([Input(shape=(seqLen, Xtr.shape[2])), LSTM(64), Dropout(0.3),
                        Dense(32, activation='relu'), Dense(1)])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    model.fit(Xtr[:cut], ytr[:cut], validation_data=(Xtr[cut:], ytr[cut:]), epochs=100,
              batch_size=32, shuffle=False, verbose=0,
              callbacks=[EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)])
    return yva, model.predict(Xva, verbose=0).flatten()


if __name__ == '__main__':
    runLstm = '--lstm' in sys.argv
    data = buildDailyData()
    X = data.drop(columns='target')
    y = data['target'].values
    split = int(len(data) * 0.8)
    Xtrain, ytrain = X.iloc[:split], y[:split]
    print(f'Usable days: {len(data)}  ({data.index[0].date()} to {data.index[-1].date()})')
    print(f'Training days used for CV: {split}, test days kept aside: {len(data) - split}')

    rows = []
    tscv = TimeSeriesSplit(n_splits=N_FOLDS)
    for fold, (tr, va) in enumerate(tscv.split(Xtrain), start=1):
        # scaler is fit on the fold's training days only
        scaler = StandardScaler().fit(Xtrain.iloc[tr])
        Ztr, Zva = scaler.transform(Xtrain.iloc[tr]), scaler.transform(Xtrain.iloc[va])
        ytr, yva = ytrain[tr], ytrain[va]
        days = f'{Xtrain.index[va][0].date()} to {Xtrain.index[va][-1].date()}'
        print(f'\nFold {fold}: train {len(tr)} days, validate {len(va)} days ({days})')

        preds = {
            'Naive (tomorrow = today)': Xtrain['energy_kwh'].values[va],
            'Naive (same day last week)': Xtrain['energy_lag6'].values[va],
        }
        for name, model in makeModels().items():
            if name == 'Ridge':
                model = Ridge(alpha=pickRidgeAlpha(Ztr, ytr))
            model.fit(Ztr, ytr)
            preds[name] = model.predict(Zva)
        if runLstm:
            Zall = scaler.transform(Xtrain)
            yv, p = lstmFold(Zall, ytrain, tr, va)
            preds['LSTM'] = p
            rows.append({'Fold': fold, 'Model': 'LSTM', **scores(yv, p)})

        for name, p in preds.items():
            if name == 'LSTM':
                continue
            rows.append({'Fold': fold, 'Model': name, **scores(yva, p)})
        for r in rows[-len(preds):]:
            print(f"   {r['Model']:<28} RMSE {r['RMSE']:.3f}  MAE {r['MAE']:.3f}  R2 {r['R2']:.3f}")

    results = pd.DataFrame(rows)
    results.to_csv('crossValidation_folds.csv', index=False)
    summary = results.groupby('Model')[['RMSE', 'MAE', 'R2']].agg(['mean', 'std']).sort_values(('RMSE', 'mean'))
    summary.round(4).to_csv('crossValidation_summary.csv')
    print('\nAverage over the 5 folds (mean +- std):')
    for model, r in summary.iterrows():
        print(f"   {model:<28} RMSE {r[('RMSE','mean')]:.3f} +- {r[('RMSE','std')]:.3f}   "
              f"MAE {r[('MAE','mean')]:.3f}   R2 {r[('R2','mean')]:.3f} +- {r[('R2','std')]:.3f}")

    # bar chart of the average RMSE with the spread across folds
    os.makedirs('graphs', exist_ok=True)
    order = summary.index.tolist()
    plt.figure(figsize=(9, 5))
    plt.bar(order, summary[('RMSE', 'mean')], yerr=summary[('RMSE', 'std')], capsize=5, color='steelblue')
    plt.ylabel('RMSE (kW, lower is better)')
    plt.title(f'{N_FOLDS}-Fold Time Series Cross Validation (training data only)')
    plt.xticks(rotation=25, ha='right')
    plt.tight_layout()
    plt.savefig('graphs/crossValidationRMSE.png', dpi=150)
    print('\nSaved crossValidation_folds.csv, crossValidation_summary.csv and graphs/crossValidationRMSE.png')
