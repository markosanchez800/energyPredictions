import pandas as pd
import numpy as np
import random
import os
import time
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping


seed = 42

os.environ["PYTHONHASHSEED"] = str(seed)
random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)

try:
    tf.config.experimental.enable_op_determinism()
except:
    pass


dataset = fetch_ucirepo(id=235)
df = dataset.data.features.copy()

df["datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    dayfirst=True
)

numeric_columns = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.dropna()
df = df.sort_values("datetime")

df["date"] = df["datetime"].dt.date

daily = df.groupby("date")[numeric_columns].mean().reset_index()

daily["date"] = pd.to_datetime(daily["date"])
daily["day_of_week"] = daily["date"].dt.dayofweek
daily["month"] = daily["date"].dt.month

print("Cleaned minute-level data:", df.shape)
print("Daily data:", daily.shape)


feature_columns = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    "day_of_week",
    "month"
]

sequence_length = 7

X = []
y = []

for i in range(sequence_length, len(daily)):
    X.append(
        daily[feature_columns]
        .iloc[i - sequence_length:i]
        .values
    )
    y.append(daily["Global_active_power"].iloc[i])

X = np.array(X)
y = np.array(y)

print("X shape:", X.shape)
print("y shape:", y.shape)


train_end = int(len(X) * 0.70)
val_end = int(len(X) * 0.85)

X_train = X[:train_end]
y_train = y[:train_end]

X_val = X[train_end:val_end]
y_val = y[train_end:val_end]

X_test = X[val_end:]
y_test = y[val_end:]

X_test_unscaled = X_test.copy()

print("Train:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)


scaler = StandardScaler()

X_train_2d = X_train.reshape(-1, X_train.shape[2])
X_val_2d = X_val.reshape(-1, X_val.shape[2])
X_test_2d = X_test.reshape(-1, X_test.shape[2])

scaler.fit(X_train_2d)

X_train = scaler.transform(X_train_2d).reshape(X_train.shape)
X_val = scaler.transform(X_val_2d).reshape(X_val.shape)
X_test = scaler.transform(X_test_2d).reshape(X_test.shape)


def reset_seeds():
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_model(lstm_units, dropout_rate, learning_rate):
    model = Sequential([
        Input(shape=(sequence_length, len(feature_columns))),
        LSTM(lstm_units),
        Dropout(dropout_rate),
        Dense(32, activation="relu"),
        Dense(1)
    ])

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"]
    )

    return model


configs = [
    (64, 0.2, 0.001),
    (32, 0.2, 0.001),
    (64, 0.3, 0.001)
]

tuning_results = []

tuning_start = time.time()

for units, dropout, learning_rate in configs:
    tf.keras.backend.clear_session()
    reset_seeds()

    tuning_model = build_model(
        units,
        dropout,
        learning_rate
    )

    tuning_history = tuning_model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=32,
        shuffle=False,
        callbacks=[
            EarlyStopping(
                monitor="val_loss",
                patience=8,
                restore_best_weights=True
            )
        ],
        verbose=0
    )

    best_val_loss = min(
        tuning_history.history["val_loss"]
    )

    tuning_results.append(
        (
            units,
            dropout,
            learning_rate,
            best_val_loss
        )
    )

tuning_time = time.time() - tuning_start

for result in tuning_results:
    print("Tuning:", result)

best_config = min(
    tuning_results,
    key=lambda x: x[3]
)

best_units = best_config[0]
best_dropout = best_config[1]
best_learning_rate = best_config[2]

print("Best configuration:", best_config)
print(
    "Tuning runtime:",
    round(tuning_time, 2),
    "seconds"
)


tf.keras.backend.clear_session()
reset_seeds()

model = build_model(
    best_units,
    best_dropout,
    best_learning_rate
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True
)

training_start = time.time()

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    shuffle=False,
    callbacks=[early_stopping],
    verbose=1
)

training_time = time.time() - training_start

print(
    "Final training runtime:",
    round(training_time, 2),
    "seconds"
)
print(
    "Epochs trained:",
    len(history.history["loss"])
)


y_pred = model.predict(X_test).flatten()

mae = mean_absolute_error(
    y_test,
    y_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred
    )
)

r2 = r2_score(
    y_test,
    y_pred
)

print("LSTM MAE:", mae)
print("LSTM RMSE:", rmse)
print("LSTM R2:", r2)


baseline_pred = X_test_unscaled[:, -1, 0]

baseline_mae = mean_absolute_error(
    y_test,
    baseline_pred
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        baseline_pred
    )
)

baseline_r2 = r2_score(
    y_test,
    baseline_pred
)

print("Baseline MAE:", baseline_mae)
print("Baseline RMSE:", baseline_rmse)
print("Baseline R2:", baseline_r2)


os.makedirs("graphs", exist_ok=True)

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.title("LSTM Training and Validation Loss")
plt.legend()
plt.tight_layout()

plt.savefig(
    "graphs/lstm_training_curve.png",
    dpi=300
)

plt.close()


test_dates = daily["date"].iloc[
    val_end + sequence_length:
].reset_index(drop=True)

plt.figure(figsize=(10, 5))

plt.plot(
    test_dates,
    y_test,
    label="Actual"
)

plt.plot(
    test_dates,
    y_pred,
    label="Predicted"
)

plt.xlabel("Date")
plt.ylabel(
    "Average Global Active Power (kW)"
)
plt.title(
    "LSTM: Actual vs Predicted Daily Power"
)
plt.legend()
plt.tight_layout()

plt.savefig(
    "graphs/lstm_actual_vs_predicted.png",
    dpi=300
)

plt.close()


errors = np.abs(
    y_test - y_pred
)

error_df = pd.DataFrame({
    "date": test_dates,
    "actual": y_test,
    "predicted": y_pred,
    "absolute_error": errors
})

largest_errors = error_df.nlargest(
    10,
    "absolute_error"
)

print("Largest prediction errors:")
print(largest_errors)