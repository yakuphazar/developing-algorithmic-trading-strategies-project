import pandas as pd

# Load data
data = pd.read_csv('../AAPL_with_features.csv', parse_dates=['Date'])

# Add Simple Moving Average (SMA)
data['SMA_3'] = data['Close'].rolling(window=3).mean()

# Add Exponential Moving Average (EMA)
data['EMA_3'] = data['Close'].ewm(span=3, adjust=False).mean()

# Add Momentum (Close price difference)
data['Momentum'] = data['Close'].diff()

# Add RSI (Relative Strength Index)
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

data['RSI'] = compute_rsi(data['Close'])

# Drop NaNs introduced by rolling calculations
data = data.dropna()

# Save updated dataset
data.to_csv('../AAPL_with_indicators.csv', index=False)
print("Dataset with technical indicators saved.")
