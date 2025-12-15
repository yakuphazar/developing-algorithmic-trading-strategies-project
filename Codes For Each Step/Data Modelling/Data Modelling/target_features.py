import pandas as pd

# Load cleaned dataset
data = pd.read_csv('../AAPL_monthly_cleaned.csv', parse_dates=['Date'])

# Create target variable: next month's close price
data['Target'] = data['Close'].shift(-1)

# Create lag features
data['Close_t-1'] = data['Close'].shift(1)
data['Volume_t-1'] = data['Volume'].shift(1)

# Drop rows with NaN caused by shifting
data = data.dropna()

# Save the transformed dataset for modeling steps
data.to_csv('../AAPL_with_features.csv', index=False)

# Optional: view sample
print(data.head())
