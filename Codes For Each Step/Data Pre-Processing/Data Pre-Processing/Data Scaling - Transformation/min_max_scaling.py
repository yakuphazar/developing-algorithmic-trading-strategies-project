from sklearn.preprocessing import MinMaxScaler
import pandas as pd

# Load the saved cleaned dataset
df = pd.read_csv('../../AAPL_monthly_cleaned.csv')

# Apply Min-Max scaling to Close and Volume
scaler = MinMaxScaler()
scaled_values = scaler.fit_transform(df[['Close', 'Volume']])

# Create a new DataFrame with scaled values
df_scaled = df.copy()
df_scaled[['Close', 'Volume']] = scaled_values

# Preview the result
print(df_scaled.head())

# Ensure Date is in datetime format
df_scaled['Date'] = pd.to_datetime(df_scaled['Date'])

# Extract new features from Date
df_scaled['Year'] = df_scaled['Date'].dt.year
df_scaled['Month'] = df_scaled['Date'].dt.month
df_scaled['Quarter'] = df_scaled['Date'].dt.quarter

# Show result
print(df_scaled.head())

# Save the final, fully preprocessed dataset
df_scaled.to_csv('../../AAPL_processed_for_modeling.csv', index=False)


