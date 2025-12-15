import pandas as pd
from xgboost import XGBRegressor, plot_importance
import matplotlib.pyplot as plt

# Load preprocessed dataset
data = pd.read_csv('../AAPL_with_features.csv')

# Chronological split
train_size = int(len(data) * 0.8)
train = data.iloc[:train_size]

features = ['Close', 'Volume', 'Close_t-1', 'Volume_t-1']
X_train = train[features]
y_train = train['Target']

# Best parameters from tuning
model = XGBRegressor(
    objective='reg:squarederror',
    learning_rate=0.3,
    max_depth=2,
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)

# Plot feature importance
plt.figure(figsize=(8, 5))
plot_importance(model, importance_type='weight', xlabel='F Score', title='Feature Importance (XGBoost)')
plt.tight_layout()
plt.show()
