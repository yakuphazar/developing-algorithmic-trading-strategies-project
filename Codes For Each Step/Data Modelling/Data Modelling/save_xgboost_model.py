import pandas as pd
from xgboost import XGBRegressor
import joblib

# Load data and recreate training set
data = pd.read_csv('../AAPL_with_features.csv')
features = ['Close', 'Volume', 'Close_t-1', 'Volume_t-1']
train_size = int(len(data) * 0.8)
train = data.iloc[:train_size]

X_train = train[features]
y_train = train['Target']

# Define best model
best_model = XGBRegressor(
    objective='reg:squarederror',
    learning_rate=0.3,
    max_depth=2,
    n_estimators=100,
    random_state=42
)
best_model.fit(X_train, y_train)

# Save the model
joblib.dump(best_model, '../xgboost_stock_model.pkl')
print("Model saved as xgboost_stock_model.pkl")

# To Load It Later:
# import joblib
# loaded_model = joblib.load('../xgboost_stock_model.pkl')
