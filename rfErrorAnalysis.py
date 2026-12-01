# Error analysis for the Random Forest model (our best model)
# uses the exact same data setup and RF as energyPredictions.py so the numbers match the results table
# goal: find out WHEN the random forest is wrong, not just how wrong it is on average

from ucimlrepo import fetch_ucirepo
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # just save the pngs, don't open windows
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error


# same preprocessing as energyPredictions.py (daily averages, lags, sin/cos of day and month)
def makeData():
    dataset = fetch_ucirepo(id=235)
    df = dataset.data.features.copy()

    df['dateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H:%M:%S')
    df = df.drop(columns=['Date', 'Time'])
    for col in df.columns.drop('dateTime'):
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna()
    df = df.sort_values('dateTime').set_index('dateTime')

    cols = ['Global_active_power', 'Global_reactive_power', 'Voltage', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']
    daily = df[cols].resample('D').mean()
    daily['n_mins'] = df['Global_active_power'].resample('D').count()
    daily.loc[daily['n_mins'] < 1296, :] = np.nan   # drop days with less than 90% of the readings
    daily['energy_kwh'] = daily['Global_active_power']

    data = daily[['energy_kwh', 'Global_reactive_power', 'Voltage', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']].copy()
    for k in range(1, 7):
        data[f'energy_lag{k}'] = daily['energy_kwh'].shift(k)
    data['target'] = daily['energy_kwh'].shift(-1)
    target = data.index + pd.Timedelta(days=1)
    data['dow_sin'] = np.sin(2 * np.pi * target.dayofweek / 7)
    data['dow_cos'] = np.cos(2 * np.pi * target.dayofweek / 7)
    data['mon_sin'] = np.sin(2 * np.pi * target.month / 12)
    data['mon_cos'] = np.cos(2 * np.pi * target.month / 12)
    data = data.dropna()
    return data


if __name__ == '__main__':
    if not os.path.exists('graphs'):
        os.makedirs('graphs')

    data = makeData()
    y = data['target']
    X = data.drop(columns='target')

    split = int(len(data) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    scaler = StandardScaler().fit(X_train)
    Z_train = scaler.transform(X_train)
    Z_test = scaler.transform(X_test)

    # same Random Forest as energyPredictions.py
    energyRF = RandomForestRegressor(n_estimators=100, max_depth=None, random_state=42, n_jobs=-1)
    energyRF.fit(Z_train, y_train)
    predictionsRF = energyRF.predict(Z_test)

    print('test days:', len(y_test))
    print('MAE:', mean_absolute_error(y_test, predictionsRF))
    print('RMSE:', np.sqrt(mean_squared_error(y_test, predictionsRF)))
    print('R2:', r2_score(y_test, predictionsRF))

    # one row per test day with everything we need to look at the errors
    results = pd.DataFrame(index=y_test.index + pd.Timedelta(days=1))   # date of the day being predicted
    results['actual'] = y_test.values
    results['predicted'] = predictionsRF
    results['dayBefore'] = X_test['energy_kwh'].values
    results['error'] = results['predicted'] - results['actual']        # positive = predicted too high
    results['absError'] = results['error'].abs()
    results['change'] = results['actual'] - results['dayBefore']       # how much usage changed from the day before
    results['dayOfWeek'] = results.index.dayofweek
    results['month'] = results.index.month

    # 1) is the model biased? (does it predict too high or too low on average)
    print('\naverage error (predicted - actual):', results['error'].mean())
    print('days predicted too high:', (results['error'] > 0).sum(), ' days predicted too low:', (results['error'] < 0).sum())

    # 2) error by how much power was actually used that day (low / medium / high third of the test days)
    results['usageLevel'] = pd.qcut(results['actual'], 3, labels=['low', 'medium', 'high'])
    print('\nby usage level:')
    print(results.groupby('usageLevel', observed=True)[['actual', 'predicted', 'error', 'absError']].mean())

    # 3) error by how much the usage changed from the day before
    results['bigChange'] = results['change'].abs() > 0.3
    print('\nby size of the change from the day before (big = more than 0.3 kW):')
    print(results.groupby('bigChange')[['absError']].agg(['mean', 'count']))
    print('correlation between |change| and |error|:', results['change'].abs().corr(results['absError']))

    # 4) error by day of week and by month
    dayNames = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    byDay = results.groupby('dayOfWeek')['absError'].mean()
    print('\nMAE by day of week:')
    for i in range(7):
        print(dayNames[i], round(byDay[i], 4))
    print('\nMAE by month:')
    print(results.groupby('month')['absError'].agg(['mean', 'count']))

    # 5) the 10 worst days
    print('\n10 worst days:')
    print(results.sort_values('absError', ascending=False).head(10)[['actual', 'predicted', 'dayBefore', 'error']])

    # how much of the total error comes from the worst 10% of days
    worst = results.sort_values('absError', ascending=False).head(int(len(results) * 0.1))
    print('\nshare of total absolute error from the worst 10% of days:', worst['absError'].sum() / results['absError'].sum())

    # graph: 2 panels for the slide
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # left: error vs actual usage (shows the model pulls its predictions toward the average)
    axes[0].scatter(results['actual'], results['error'], s=14, alpha=0.6)
    axes[0].axhline(0, color='red', linestyle='--')
    axes[0].set_xlabel('Actual next day average (kW)')
    axes[0].set_ylabel('Error = predicted - actual (kW)')
    axes[0].set_title('RF error vs actual usage')
    axes[0].grid(True, alpha=0.3)

    # right: MAE by day of week
    axes[1].bar(dayNames, [byDay[i] for i in range(7)])
    axes[1].axhline(results['absError'].mean(), color='red', linestyle='--', label='overall MAE')
    axes[1].set_xlabel('Day being predicted')
    axes[1].set_ylabel('Mean Absolute Error (kW)')
    axes[1].set_title('RF error by day of week')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig('graphs/rfErrorAnalysis.png', dpi=150)
    plt.close()
    print('\nsaved graphs/rfErrorAnalysis.png')
