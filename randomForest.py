# Random Forest model, restructured to match our proposal
# OLD version: used the other measurements from the same minute to predict Global_active_power at that same minute
# NEW version: uses the previous days of electricity data to predict the NEXT day's average Global_active_power

from ucimlrepo import fetch_ucirepo
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # just save the pngs, don't open windows
import matplotlib.pyplot as plt
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error


# same cleaning steps as energyPredictions.py
def loadData():
    dataset = fetch_ucirepo(id=235)
    df = dataset.data.features.copy()

    df['dateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H:%M:%S')
    df = df.drop(columns=['Date', 'Time'])

    for col in df.columns.drop('dateTime'):
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna()

    df = df.sort_values('dateTime')
    return df


# turn the minute by minute data into one row per day
# each row has that day's info (and the days before it) and the target is the NEXT day's average
def makeDailyData(df):
    df = df.set_index('dateTime')

    daily = df.resample('D').mean()
    readingsPerDay = df['Global_active_power'].resample('D').count()

    # a full day has 1440 readings, if a day is missing a lot of them its average isn't reliable so skip it
    daily[readingsPerDay < 1000] = np.nan

    data = pd.DataFrame(index=daily.index)

    # today's averages
    data['gap_today'] = daily['Global_active_power']
    data['reactive_today'] = daily['Global_reactive_power']
    data['voltage_today'] = daily['Voltage']
    data['sub1_today'] = daily['Sub_metering_1']
    data['sub2_today'] = daily['Sub_metering_2']
    data['sub3_today'] = daily['Sub_metering_3']

    # Global_active_power from the 6 days before today (so the model sees a full week)
    for i in range(1, 7):
        data['gap_' + str(i) + 'daysAgo'] = daily['Global_active_power'].shift(i)

    # average of the last 7 days
    data['gap_weekAvg'] = daily['Global_active_power'].rolling(7).mean()

    # info about the day we are predicting (we always know tomorrow's date ahead of time)
    tomorrow = data.index + pd.Timedelta(days=1)
    data['dayOfWeek_tomorrow'] = tomorrow.dayofweek
    data['month_tomorrow'] = tomorrow.month

    # TARGET: tomorrow's average Global_active_power
    data['target'] = daily['Global_active_power'].shift(-1)

    # drop rows where a lag or the target is missing (start of the data, end of the data, and gaps)
    data = data.dropna()
    return data


def printScores(name, y_true, y_pred):
    print("-" * 20)
    print(name)
    print("-" * 20)
    print("Mean Absolute Error:", mean_absolute_error(y_true, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_true, y_pred)))
    print("R2 Score:", r2_score(y_true, y_pred))


if __name__ == '__main__':
    if not os.path.exists('graphs'):
        os.makedirs('graphs')

    df = loadData()
    data = makeDailyData(df)
    print('number of days we can use:', len(data))

    X = data.drop(columns=['target'])
    y = data['target']

    # split chronologically (first 80% of days = train, last 20% = test) because it is a time series
    split = int(len(data) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    print('train days:', len(X_train), ' test days:', len(X_test))

    # no scaling here, random forest splits on thresholds so scaling doesn't change anything

    # Naive baselines on the same test days so we can compare
    naivePersist = X_test['gap_today']        # tomorrow = same as today
    naiveWeekly = X_test['gap_6daysAgo']      # tomorrow = same weekday last week

    # pick max_depth and min_samples_leaf using the last 20% of the TRAIN days as validation
    # (never look at the test days for this)
    valSplit = int(len(X_train) * 0.8)
    X_tr, X_val = X_train.iloc[:valSplit], X_train.iloc[valSplit:]
    y_tr, y_val = y_train.iloc[:valSplit], y_train.iloc[valSplit:]

    bestMAE = None
    bestDepth = None
    bestLeaf = None
    for depth in [4, 6, 10, None]:
        for leaf in [1, 5, 10, 20]:
            rf = RandomForestRegressor(n_estimators=300, max_depth=depth, min_samples_leaf=leaf, random_state=42, n_jobs=-1)
            rf.fit(X_tr, y_tr)
            mae = mean_absolute_error(y_val, rf.predict(X_val))
            print('max_depth =', depth, ' min_samples_leaf =', leaf, ' validation MAE =', round(mae, 4))
            if bestMAE is None or mae < bestMAE:
                bestMAE = mae
                bestDepth = depth
                bestLeaf = leaf
    print('best: max_depth =', bestDepth, ' min_samples_leaf =', bestLeaf)

    # Random Forest (Regression) Model, trained on all of the train days with the best settings
    energyRF = RandomForestRegressor(n_estimators=300, max_depth=bestDepth, min_samples_leaf=bestLeaf, random_state=42, n_jobs=-1)
    energyRF.fit(X_train, y_train)
    predictionsRF = energyRF.predict(X_test)

    print("\nPrediction vs. True (RF)")
    for i in range(10):
        print(f"{predictionsRF[i]} --- {y_test.iloc[i]}")

    print('\nModel Comparisons (predicting the next day\'s average Global_active_power)')
    printScores("Naive Persistence (tomorrow = today)", y_test, naivePersist)
    printScores("Naive Weekly (tomorrow = same day last week)", y_test, naiveWeekly)
    printScores("Random Forest (Regression)", y_test, predictionsRF)

    # which features the forest used the most
    importances = pd.Series(energyRF.feature_importances_, index=X.columns).sort_values()
    print('\nFeature importances:')
    print(importances.sort_values(ascending=False))

    plt.figure(figsize=(8, 6))
    plt.barh(importances.index, importances.values)
    plt.title('Random Forest Feature Importances')
    plt.xlabel('Importance')
    plt.tight_layout()
    plt.savefig('graphs/rfFeatureImportance.png')
    plt.close()

    # actual vs predicted on the test days
    # each row's date is "today", the day being predicted is the day after
    predictedDays = y_test.index + pd.Timedelta(days=1)
    plt.figure(figsize=(12, 5))
    plt.plot(predictedDays, y_test.values, label='Actual', linewidth=1)
    plt.plot(predictedDays, predictionsRF, label='Random Forest', linewidth=1)
    plt.title('Next Day Average Global Active Power: Actual vs Random Forest (test days)')
    plt.xlabel('Date')
    plt.ylabel('Global Active Power (kW)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('graphs/rfPredictions.png')
    plt.close()

    print('saved graphs/rfFeatureImportance.png and graphs/rfPredictions.png')
