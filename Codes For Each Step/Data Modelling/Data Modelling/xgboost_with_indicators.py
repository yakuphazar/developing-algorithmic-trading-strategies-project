import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# Load the dataset with indicators
data = pd.read_csv('../AAPL_with_indicators.csv')

# Define updated feature list
features = [
    'Close', 'Volume', 'Close_t-1', 'Volume_t-1',
    'SMA_3', 'EMA_3', 'Momentum', 'RSI'
]

# Split into train/test
train_size = int(len(data) * 0.8)
train = data.iloc[:train_size]
test = data.iloc[train_size:]

X_train = train[features]
y_train = train['Target']
X_test = test[features]
y_test = test['Target']

# Train XGBoost model
model = XGBRegressor(
    objective='reg:squarederror',
    learning_rate=0.3,
    max_depth=2,
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f'XGBoost with Indicators RMSE: {rmse:.4f}')
print(f'XGBoost with Indicators R²: {r2:.4f}')
