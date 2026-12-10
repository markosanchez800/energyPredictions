from ucimlrepo import fetch_ucirepo 
import pandas as pd
import sklearn as sk
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

def plot_actual_vs_pred(name, pred):
    pred = np.asarray(pred)
    dates = y_test.index + pd.Timedelta(days=1)    # date of the day being predicted

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(dates, y_test.values, label='Actual', linewidth=1.2)
    axes[0].plot(dates, pred, label='Predicted', linewidth=1.2, alpha=0.8)
    axes[0].set_xlabel('Date')
    axes[0].set_ylabel('Daily energy (kWh)')
    axes[0].set_title(f'{name}: Actual vs. Predicted (test period)')
    axes[0].legend()
    axes[0].tick_params(axis='x', rotation=30)

    lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
    axes[1].scatter(y_test.values, pred, s=12, alpha=0.6)
    axes[1].plot(lims, lims, 'r--', label='Perfect prediction')
    axes[1].set_xlabel('Actual (kWh)')
    axes[1].set_ylabel('Predicted (kWh)')
    axes[1].set_title(f'{name}: Predicted vs. Actual')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f'{name}_loss.png',dpi=150)

# fetch dataset, clean date/time into workable data, and drop NA values
individual_household_electric_power_consumption = fetch_ucirepo(id=235)
individual_household_electric_power_consumptionDF = individual_household_electric_power_consumption.data.features.copy()

# EDA
print('Description of Data Set:')
print(individual_household_electric_power_consumptionDF.describe())
print('Information about Data Set:')
individual_household_electric_power_consumptionDF.info()

individual_household_electric_power_consumptionDF['dateTime'] = pd.to_datetime(individual_household_electric_power_consumptionDF['Date'] + ' ' + individual_household_electric_power_consumptionDF['Time'], format='%d/%m/%Y %H:%M:%S')
individual_household_electric_power_consumptionDF = individual_household_electric_power_consumptionDF.drop(columns=['Date','Time'])

for col in individual_household_electric_power_consumptionDF.columns.drop('dateTime'):
    individual_household_electric_power_consumptionDF[col] = pd.to_numeric(individual_household_electric_power_consumptionDF[col],errors='coerce')
individual_household_electric_power_consumptionDF = individual_household_electric_power_consumptionDF.dropna()

individual_household_electric_power_consumptionDF['hour'] = individual_household_electric_power_consumptionDF['dateTime'].dt.hour
individual_household_electric_power_consumptionDF['day'] = individual_household_electric_power_consumptionDF['dateTime'].dt.dayofweek
individual_household_electric_power_consumptionDF['month'] = individual_household_electric_power_consumptionDF['dateTime'].dt.month

individual_household_electric_power_consumptionDF = individual_household_electric_power_consumptionDF.sort_values('dateTime').set_index('dateTime')
cols = ['Global_active_power','Global_reactive_power','Voltage','Sub_metering_1','Sub_metering_2','Sub_metering_3']
daily = individual_household_electric_power_consumptionDF[cols].resample('D').mean()
daily['n_mins']  = individual_household_electric_power_consumptionDF['Global_active_power'].resample('D').count()
daily.loc[daily['n_mins'] < 1296, :] = np.nan
daily['energy_kwh'] = daily['Global_active_power']
data =  daily[['energy_kwh','Global_reactive_power','Voltage','Sub_metering_1','Sub_metering_2','Sub_metering_3']].copy()
for k in range(1,7):
    data[f'energy_lag{k}'] = daily['energy_kwh'].shift(k)
data['target'] = daily['energy_kwh'].shift(-1)
target = data.index + pd.Timedelta(days=1)
data['dow_sin'] = np.sin(2 * np.pi * target.dayofweek / 7)
data['dow_cos'] = np.cos(2 * np.pi * target.dayofweek / 7)
data['mon_sin'] = np.sin(2 * np.pi * target.month / 12)
data['mon_cos'] = np.cos(2 * np.pi * target.month / 12)
data = data.dropna()
y_reg = data['target']
x_reg = data.drop(columns='target')
feature_names = list(x_reg.columns)
#Splitting data chronologically for stronger results because it is a time series
split = int(len(data)*0.8)
X_train, X_test = x_reg.iloc[:split], x_reg.iloc[split:]
y_train, y_test = y_reg.iloc[:split], y_reg.iloc[split:]

scaler = StandardScaler().fit(X_train)
Z_train = scaler.transform(X_train)
Z_test = scaler.transform(X_test)

#Naive Regression Model (Persistence, Seasonal)
# Naive persist checks tomorrow = today, and weekly checks same weekday last week
naivePersist = X_test['energy_lag0'] if 'energy_lag0' in X_test else X_test['energy_kwh']
naiveWeekly = X_test['energy_lag6']

#Linear Regression Model
energyLR = LinearRegression()
energyLR.fit(Z_train,y_train)

#Random Forest (Regression) Model
energyRF = RandomForestRegressor(n_estimators=100,max_depth=None,random_state=42,n_jobs=-1)
energyRF.fit(Z_train,y_train)

#MLP Regressor
mlpBase = TransformedTargetRegressor(
    regressor=MLPRegressor(max_iter=2000, random_state=42),
    transformer=StandardScaler())

mlpGrid = GridSearchCV(
    mlpBase,
    param_grid={
        'regressor__hidden_layer_sizes': [(16,), (32,), (64,), (32, 16)],
        'regressor__alpha': [0.1, 1, 10, 30],
    },
    cv=TimeSeriesSplit(5),
    scoring='neg_root_mean_squared_error',
    n_jobs=-1)
mlpGrid.fit(Z_train, y_train)

print("Best MLP params:", mlpGrid.best_params_)
mlpModel = mlpGrid.best_estimator_

predictionsLR = energyLR.predict(Z_test)
predictionsRF = energyRF.predict(Z_test)
#alphaRidge = 500
ridge = RidgeCV(alphas=np.logspace(-2,3,20),cv=TimeSeriesSplit(5)).fit(Z_train,y_train)
predictionsRidge = ridge.predict(Z_test)
predictionsMLP = mlpModel.predict(Z_test)

print("\nPrediction vs. True (LR)")
for i in range(10):
    print(f"{predictionsLR[i]} --- {y_test.iloc[i]}")
print("\nPrediction vs. True (RF)")
for i in range(10):
    print(f"{predictionsRF[i]} --- {y_test.iloc[i]}")

print('Model Comparisons')
print("-" * 20)
print("Naive Persistence (Minute by Minute)")
print("-" * 20)
print("\nMean Absolute Error (Naive Persistence):", mean_absolute_error(y_test,naivePersist))
print("\nRMSE (Naive Persistence):", np.sqrt(mean_squared_error(y_test,naivePersist)))
print("\nR2 Score (Naive Persistence):", r2_score(y_test,naivePersist))
print("-" * 20)
print("Naive Daily (Day by Day)")
print("-" * 20)
print("\nMean Absolute Error (Naive Weekly):", mean_absolute_error(y_test,naiveWeekly))
print("\nRMSE (Naive Weekly):", np.sqrt(mean_squared_error(y_test,naiveWeekly)))
print("\nR2 Score (Naive Weekly):", r2_score(y_test,naiveWeekly))
print("-" * 20)
print("Linear Regression")
print("-" * 20)
print("\nMean Absolute Error (LR):", mean_absolute_error(y_test,predictionsLR))
print("\nRMSE (LR):", np.sqrt(mean_squared_error(y_test,predictionsLR)))
print("\nR2 Score (LR):", r2_score(y_test,predictionsLR))
print("-" * 20)
print("Random Forest (Regression)")
print("-" * 20)
print("\nMean Absolute Error (RF):", mean_absolute_error(y_test,predictionsRF))
print("\nRMSE (RF):", np.sqrt(mean_squared_error(y_test,predictionsRF)))
print("\nR2 Score (RF):", r2_score(y_test,predictionsRF))
print("-" * 20)
print("Ridge")
print("-" * 20)
print("\nMean Absolute Error (Ridge):", mean_absolute_error(y_test,predictionsRidge))
print("\nRMSE (Ridge):", np.sqrt(mean_squared_error(y_test,predictionsRidge)))
print("\nR2 Score (Ridge):", r2_score(y_test,predictionsRidge))
print("-" * 20)
print("\nMean Absolute Error (MLP):", mean_absolute_error(y_test,predictionsMLP))
print("\nRMSE (MLP):", np.sqrt(mean_squared_error(y_test,predictionsMLP)))
print("\nR2 Score (MLP):", r2_score(y_test,predictionsMLP))

#Train vs validation loss (diagnostic run; test set untouched)
best = {k.replace('regressor__', ''): v for k, v in mlpGrid.best_params_.items()}

cut = int(len(Z_train) * 0.85)
Z_fit, Z_val = Z_train[:cut], Z_train[cut:]
y_fit, y_val = y_train.iloc[:cut].values, y_train.iloc[cut:].values

yScaler = StandardScaler().fit(y_fit.reshape(-1, 1))
y_fit_s = yScaler.transform(y_fit.reshape(-1, 1)).ravel()
y_val_s = yScaler.transform(y_val.reshape(-1, 1)).ravel()

mlpDiag = MLPRegressor(**best, random_state=42)
train_loss, val_loss = [], []
for epoch in range(300):
    mlpDiag.partial_fit(Z_fit, y_fit_s)
    train_loss.append(mean_squared_error(y_fit_s, mlpDiag.predict(Z_fit)))
    val_loss.append(mean_squared_error(y_val_s, mlpDiag.predict(Z_val)))

best_epoch = int(np.argmin(val_loss))
final_iters = mlpModel.regressor_.n_iter_
print('Best val epoch:', best_epoch + 1, '| final model trained for:', final_iters)
print('Final train / val MSE:', train_loss[-1], val_loss[-1])

epochs = range(1, len(train_loss) + 1)
plt.figure(figsize=(8, 5))
plt.plot(epochs, train_loss, label='Training loss')
plt.plot(epochs, val_loss, label='Validation loss')
plt.axvline(best_epoch + 1, color='gray', linestyle='--', label=f'Best val epoch ({best_epoch + 1})')
plt.xlabel('Epoch')
plt.ylabel('MSE (standardized target)')
plt.title(f"MLP {best['hidden_layer_sizes']}, alpha={best['alpha']}: Training vs. Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig('mlp_tran_val_loss.png', dpi=150)

plot_actual_vs_pred('Linear Regression',predictionsLR)
plot_actual_vs_pred('Ridge',predictionsRidge)
plot_actual_vs_pred('RF',predictionsRF)
plot_actual_vs_pred('MLP',predictionsMLP)