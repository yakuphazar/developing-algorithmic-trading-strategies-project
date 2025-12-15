import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Load dataset with indicators
data = pd.read_csv('../AAPL_with_indicators.csv')

# Select multivariate feature set (can be adjusted)
features = ['Close', 'Volume', 'Close_t-1', 'Volume_t-1', 'SMA_3', 'EMA_3', 'Momentum', 'RSI']
target = 'Target'

# Scale features
scaler = MinMaxScaler()
scaled_features = scaler.fit_transform(data[features])
scaled_target = scaler.fit_transform(data[[target]])

# Create multivariate sequences
def create_multivariate_sequences(X_data, y_data, window_size=3):
    X_seq, y_seq = [], []
    for i in range(len(X_data) - window_size):
        X_seq.append(X_data[i:i+window_size])
        y_seq.append(y_data[i+window_size])
    return np.array(X_seq), np.array(y_seq)

window_size = 3
X, y = create_multivariate_sequences(scaled_features, scaled_target, window_size)

# Train-test split
split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

# Build LSTM model
model = Sequential([
    LSTM(64, activation='relu', input_shape=(window_size, len(features))),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X_train, y_train, epochs=100, verbose=1)

# Predict and inverse scale
y_pred_scaled = model.predict(X_test)
y_pred = scaler.inverse_transform(np.hstack((y_pred_scaled,)*len(features)))[:, 0]
y_test_rescaled = scaler.inverse_transform(np.hstack((y_test,)*len(features)))[:, 0]

# Evaluate
from sklearn.metrics import mean_squared_error, r2_score
rmse = np.sqrt(mean_squared_error(y_test_rescaled, y_pred))
r2 = r2_score(y_test_rescaled, y_pred)

print(f'Multivariate LSTM RMSE: {rmse:.4f}')
print(f'Multivariate LSTM R²: {r2:.4f}')
