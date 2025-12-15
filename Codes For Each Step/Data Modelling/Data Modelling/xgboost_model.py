import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# Load train/test sets
data = pd.read_csv('../AAPL_with_features.csv')

# Split again to ensure consistency
train_size = int(len(data) * 0.8)
train = data.iloc[:train_size]
test = data.iloc[train_size:]

# Define features and target
features = ['Close', 'Volume', 'Close_t-1', 'Volume_t-1']
X_train = train[features]
y_train = train['Target']
X_test = test[features]
y_test = test['Target']

# Train the XGBoost model
model = XGBRegressor(objective='reg:squarederror', n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f'Root Mean Squared Error (RMSE): {rmse:.4f}')
print(f'R-squared (R²): {r2:.4f}')

import matplotlib.pyplot as plt

# Plot actual vs predicted
plt.figure(figsize=(10, 5))
plt.plot(y_test.values, label='Actual', marker='o')
plt.plot(y_pred, label='Predicted', marker='x')
plt.title('Actual vs Predicted Stock Prices')
plt.xlabel('Test Sample Index')
plt.ylabel('Stock Close Price')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
