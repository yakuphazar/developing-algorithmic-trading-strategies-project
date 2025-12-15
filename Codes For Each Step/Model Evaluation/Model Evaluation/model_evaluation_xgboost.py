import pandas as pd

# Load the same dataset and features used during training
data = pd.read_csv('../AAPL_with_features.csv')
features = ['Close', 'Volume', 'Close_t-1', 'Volume_t-1']

# Create test set (last 20%)
test = data.iloc[int(len(data) * 0.8):]

X_test = test[features]
y_test = test['Target']

import joblib
model = joblib.load("../xgboost_stock_model.pkl")

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R² Score:", r2)
