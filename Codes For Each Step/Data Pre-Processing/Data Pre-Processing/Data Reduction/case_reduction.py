import pandas as pd

# Load the dataset
df = pd.read_csv('../../AAPL_data.csv')

# Drop the metadata rows
df = df.drop([0, 1]).reset_index(drop=True)

# Rename columns
df.columns = ['Date', 'Close', 'High', 'Low', 'Open', 'Volume']

# Convert Date to datetime and numeric columns properly
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
for col in ['Close', 'High', 'Low', 'Open', 'Volume']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Drop any remaining rows with NaN
df = df.dropna(subset=['Date', 'Close', 'Volume']).reset_index(drop=True)

# Now perform the reduction
df_reduced = df[['Date', 'Close', 'Volume']].copy()
print(df_reduced.head())


# Set Date as index for resampling
df_reduced['Date'] = pd.to_datetime(df_reduced['Date'])
df_resampled = df_reduced.set_index('Date').resample('ME').mean().reset_index()

print(df_resampled.head())

# Save the resampled (monthly-averaged) dataset to CSV
df_resampled.to_csv('AAPL_monthly_cleaned.csv', index=False)

