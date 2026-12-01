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

df["dateTime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%Y %H:%M:%S"
)

df = df.drop(columns=["Date", "Time"])

for column in df.columns.drop("dateTime"):
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

df = df.dropna()
df = df.sort_values("dateTime").set_index("dateTime")


cols = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3"
]

daily = df[cols].resample("D").mean()

daily["n_mins"] = (
    df["Global_active_power"]
    .resample("D")
    .count()
)

daily.loc[
    daily["n_mins"] < 1296,
    :
] = np.nan

daily["energy_kwh"] = daily["Global_active_power"]


data = daily[
    [
        "energy_kwh",
        "Global_reactive_power",
        "Voltage",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3"
    ]
].copy()

for k in range(1, 7):
    data[f"energy_lag{k}"] = (
        daily["energy_kwh"].shift(k)
    )

data["target"] = (
    daily["energy_kwh"].shift(-1)
)

target_dates = (
    data.index + pd.Timedelta(days=1)
)

data["dow_sin"] = np.sin(
    2 * np.pi * target_dates.dayofweek / 7
)

data["dow_cos"] = np.cos(
    2 * np.pi * target_dates.dayofweek / 7
)

data["mon_sin"] = np.sin(
    2 * np.pi * target_dates.month / 12
)

data["mon_cos"] = np.cos(
    2 * np.pi * target_dates.month / 12
)

data = data.dropna()


y_reg = data["target"]
x_reg = data.drop(columns="target")


split = int(len(data) * 0.8)

X_train_common = x_reg.iloc[:split]
X_test_common = x_reg.iloc[split:]

y_train_common = y_reg.iloc[:split]
y_test_common = y_reg.iloc[split:]


scaler = StandardScaler()
scaler.fit(X_train_common)

Z_all = scaler.transform(x_reg)


sequence_length = 7

X_lstm = []
y_lstm = []
target_indices = []

for i in range(
    sequence_length - 1,
    len(data)
):
    X_lstm.append(
        Z_all[
            i - sequence_length + 1:
            i + 1
        ]
    )

    y_lstm.append(
        y_reg.iloc[i]
    )

    target_indices.append(i)


X_lstm = np.array(X_lstm)
y_lstm = np.array(y_lstm)
target_indices = np.array(target_indices)


train_mask = target_indices < split
test_mask = target_indices >= split


X_train_full = X_lstm[train_mask]
y_train_full = y_lstm[train_mask]

X_test = X_lstm[test_mask]
y_test = y_lstm[test_mask]


print("Usable days:", len(data))
print(
    "Common training days:",
    len(X_train_common)
)
print(
    "Common test days:",
    len(X_test_common)
)

print(
    "LSTM test sequences:",
    len(X_test)
)

print(
    "Same test targets:",
    np.allclose(
        y_test,
        y_test_common.values
    )
)


val_start = int(
    len(X_train_full) * 0.85
)

X_train = X_train_full[:val_start]
y_train = y_train_full[:val_start]

X_val = X_train_full[val_start:]
y_val = y_train_full[val_start:]


print(
    "LSTM train:",
    X_train.shape,
    y_train.shape
)

print(
    "LSTM validation:",
    X_val.shape,
    y_val.shape
)

print(
    "LSTM test:",
    X_test.shape,
    y_test.shape
)


def reset_seeds():
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_model(
    lstm_units,
    dropout_rate,
    learning_rate
):
    model = Sequential([
        Input(
            shape=(
                sequence_length,
                X_train.shape[2]
            )
        ),
        LSTM(lstm_units),
        Dropout(dropout_rate),
        Dense(
            32,
            activation="relu"
        ),
        Dense(1)
    ])

    model.compile(
        optimizer=Adam(
            learning_rate=learning_rate
        ),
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
        validation_data=(
            X_val,
            y_val
        ),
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


tuning_time = (
    time.time() - tuning_start
)


for result in tuning_results:
    print(
        "Tuning:",
        result
    )


best_config = min(
    tuning_results,
    key=lambda x: x[3]
)

best_units = best_config[0]
best_dropout = best_config[1]
best_learning_rate = best_config[2]


print(
    "Best configuration:",
    best_config
)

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
    validation_data=(
        X_val,
        y_val
    ),
    epochs=100,
    batch_size=32,
    shuffle=False,
    callbacks=[early_stopping],
    verbose=1
)


training_time = (
    time.time() - training_start
)


print(
    "Final training runtime:",
    round(training_time, 2),
    "seconds"
)

print(
    "Epochs trained:",
    len(history.history["loss"])
)


y_pred = (
    model.predict(X_test)
    .flatten()
)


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


baseline_pred = (
    X_test_common["energy_kwh"]
    .values
)


baseline_mae = mean_absolute_error(
    y_test_common,
    baseline_pred
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test_common,
        baseline_pred
    )
)

baseline_r2 = r2_score(
    y_test_common,
    baseline_pred
)


print(
    "Baseline MAE:",
    baseline_mae
)

print(
    "Baseline RMSE:",
    baseline_rmse
)

print(
    "Baseline R2:",
    baseline_r2
)


os.makedirs(
    "graphs",
    exist_ok=True
)


plt.figure(
    figsize=(8, 5)
)

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")

plt.ylabel(
    "Mean Squared Error"
)

plt.title(
    "LSTM Training and Validation Loss"
)

plt.legend()
plt.tight_layout()

plt.savefig(
    "graphs/lstm_training_curve_final.png",
    dpi=300
)

plt.close()


test_dates = (
    y_test_common.index
    + pd.Timedelta(days=1)
)


plt.figure(
    figsize=(10, 5)
)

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
    "graphs/lstm_actual_vs_predicted_final.png",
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


print(
    "Largest prediction errors:"
)

print(
    largest_errors
)