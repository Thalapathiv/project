# ================================
# STEP 1: IMPORT LIBRARIES
# ================================

import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

import shap

# ================================
# STEP 2: GENERATE SYNTHETIC MULTI-VARIATE TIME SERIES DATA
# ================================

np.random.seed(42)

n_samples = 2000
time = np.arange(n_samples)

trend = 0.005 * time
seasonal_1 = 10 * np.sin(2 * np.pi * time / 50)
seasonal_2 = 5 * np.cos(2 * np.pi * time / 100)

noise = np.random.normal(0, 1, n_samples)

f1 = trend + seasonal_1 + noise
f2 = trend * 0.5 + seasonal_2 + np.random.normal(0, 1.2, n_samples)
f3 = seasonal_1 * 0.3 + np.random.normal(0, 0.8, n_samples)
f4 = np.log(time + 1) + np.random.normal(0, 0.5, n_samples)
f5 = 0.2 * f1 + 0.3 * f2 + np.random.normal(0, 0.5, n_samples)

data = pd.DataFrame({
    "f1": f1,
    "f2": f2,
    "f3": f3,
    "f4": f4,
    "f5": f5
})

# ================================
# STEP 3: SCALE DATA & CREATE SEQUENCES
# ================================

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

def create_sequences(dataset, window_size, horizon):
    X, y = [], []
    for i in range(len(dataset) - window_size - horizon):
        X.append(dataset[i:i+window_size])
        y.append(dataset[i+window_size:i+window_size+horizon, 0])
    return np.array(X), np.array(y)

WINDOW_SIZE = 30
FORECAST_HORIZON = 5

X, y = create_sequences(scaled_data, WINDOW_SIZE, FORECAST_HORIZON)

split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# ================================
# STEP 4: BUILD DEEP LSTM MODEL
# ================================

model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(WINDOW_SIZE, 5)),
    Dropout(0.2),
    LSTM(32),
    Dense(FORECAST_HORIZON)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="mse"
)

# ================================
# STEP 5: TRAIN MODEL
# ================================

model.fit(
    X_train,
    y_train,
    epochs=25,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)

# ================================
# STEP 6: EVALUATE MODEL PERFORMANCE
# ================================

predictions = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test.flatten(), predictions.flatten()))
mae = mean_absolute_error(y_test.flatten(), predictions.flatten())

print("Final RMSE:", rmse)
print("Final MAE :", mae)

# ================================
# STEP 7: APPLY SHAP (EXPLAINABLE AI)
# ================================

X_shap = X_test[:100].reshape(100, -1)

def model_wrapper(x):
    x = x.reshape((x.shape[0], WINDOW_SIZE, 5))
    return model.predict(x)

explainer = shap.KernelExplainer(model_wrapper, X_shap[:50])
shap_values = explainer.shap_values(X_shap[:10])

# ================================
# STEP 8: FEATURE IMPORTANCE (TEXT-BASED)
# ================================

mean_shap = np.mean(np.abs(shap_values[0]), axis=0)
feature_importance = mean_shap.reshape(WINDOW_SIZE, 5).sum(axis=0)

print("\nFeature Importance (SHAP):")
for i, val in enumerate(feature_importance):
    print(f"Feature f{i+1} importance:", val)
