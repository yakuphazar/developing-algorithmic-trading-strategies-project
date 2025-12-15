import pandas as pd

# Load dataset that already includes features and target
data = pd.read_csv('../AAPL_with_features.csv')

# Train-test split (chronological)
train_size = int(len(data) * 0.8)
train = data.iloc[:train_size]
test = data.iloc[train_size:]

# Feature columns and target
features = ['Close', 'Volume', 'Close_t-1', 'Volume_t-1']
X_train = train[features]
y_train = train['Target']
X_test = test[features]
y_test = test['Target']

# Optional: check shapes
print("X_train:", X_train.shape, "X_test:", X_test.shape)
