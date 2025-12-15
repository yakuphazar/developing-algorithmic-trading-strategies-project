import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Load and prepare data
data = pd.read_csv('../AAPL_with_features.csv')
data = data[['Close']]  # LSTM input: univariate for now

# Scale data
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

# Create sequences (e.g., 3 time steps → predict 4th)
def create_sequences(data, window_size=3):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i+window_size])
        y.append(data[i+window_size])
    return np.array(X), np.array(y)

window_size = 3
X, y = create_sequences(scaled_data, window_size)

# Train-test split (80/20)
split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

# Build LSTM model
model = Sequential([
    LSTM(50, activation='relu', input_shape=(window_size, 1)),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X_train, y_train, epochs=100, verbose=1)

# Predict and inverse scale
y_pred_scaled = model.predict(X_test)
y_pred = scaler.inverse_transform(y_pred_scaled)
y_test_rescaled = scaler.inverse_transform(y_test)

# Evaluate (optional)
from sklearn.metrics import mean_squared_error, r2_score
rmse = np.sqrt(mean_squared_error(y_test_rescaled, y_pred))
r2 = r2_score(y_test_rescaled, y_pred)

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Reshape y_test for inverse_transform
y_test_rescaled = scaler.inverse_transform(y_test.reshape(-1, 1))

# Calculate metrics
mae = mean_absolute_error(y_test_rescaled, y_pred)
mse = mean_squared_error(y_test_rescaled, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test_rescaled, y_pred)

# Print evaluation results
print(f"LSTM MAE: {mae:.4f}")
print(f"LSTM MSE: {mse:.4f}")
print(f"LSTM RMSE: {rmse:.4f}")
print(f"LSTM R² Score: {r2:.4f}")

