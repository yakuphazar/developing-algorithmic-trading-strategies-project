import pandas as pd

# Correct relative path from the script's location
df = pd.read_csv('../../AAPL_data.csv')

# Show first few rows
print(df.head())


# Check total missing values per column
print(df.isnull().sum())

# View missing value percentages
missing_percentage = df.isnull().mean() * 100
print(missing_percentage)


# Drop the first two rows and reset index
df = df.drop([0, 1], axis=0).reset_index(drop=True)

# Set correct column names (from first row of original CSV)
df.columns = ['Date', 'Close', 'High', 'Low', 'Open', 'Volume']

# Convert 'Date' column to datetime
df['Date'] = pd.to_datetime(df['Date'])

# Convert numeric columns from string to float (if needed)
for col in ['Close', 'High', 'Low', 'Open', 'Volume']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Confirm it's clean
print(df.head())
print(df.isnull().sum())
