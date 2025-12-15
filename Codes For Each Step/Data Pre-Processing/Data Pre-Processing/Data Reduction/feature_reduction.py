import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('../../AAPL_data.csv')
# Ensure numeric conversion and clean data
columns_to_check = ['Close', 'High', 'Low', 'Open', 'Volume']

# Convert to numeric, invalid entries become NaN
for col in columns_to_check:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Drop rows with NaN in any of the relevant columns
df_cleaned = df.dropna(subset=columns_to_check)

# Compute correlation matrix
correlation_matrix = df_cleaned[columns_to_check].corr()

# Plot the heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='Blues', fmt=".2f", linewidths=0.5)
plt.title('Correlation Heatmap for Feature Reduction')
plt.tight_layout()
plt.show()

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
