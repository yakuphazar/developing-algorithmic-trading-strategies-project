import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# Load preprocessed dataset
data = pd.read_csv('../AAPL_with_features.csv')

# Chronological split
train_size = int(len(data) * 0.8)
train = data.iloc[:train_size]
test = data.iloc[train_size:]

features = ['Close', 'Volume', 'Close_t-1', 'Volume_t-1']
X_train = train[features]
y_train = train['Target']
X_test = test[features]
y_test = test['Target']

# Parameter grid for tuning
param_grid = {
    'n_estimators': [50, 100, 150],
    'max_depth': [2, 3, 4],
    'learning_rate': [0.01, 0.1, 0.3]
}

# GridSearch with 3-fold cross-validation
grid_search = GridSearchCV(
    estimator=XGBRegressor(objective='reg:squarederror', random_state=42),
    param_grid=param_grid,
    cv=3,
    scoring='neg_root_mean_squared_error',
    verbose=1
)

# Fit the model
grid_search.fit(X_train, y_train)

# Best model
best_model = grid_search.best_estimator_
print("Best Parameters:", grid_search.best_params_)

# Evaluate on test set
y_pred = best_model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f'Tuned RMSE: {rmse:.4f}')
print(f'Tuned R-squared (R²): {r2:.4f}')

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))
plt.plot(y_test.values, label='Actual', marker='o')
plt.plot(y_pred, label='Tuned Predicted', marker='x')
plt.title('Actual vs Tuned Predicted Stock Prices (XGBoost)')
plt.xlabel('Test Sample Index')
plt.ylabel('Stock Close Price')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("actual_vs_tuned_predicted.png")  # Optional: save for report
plt.show()
