import pandas as pd
import matplotlib.pyplot as plt

# Load and clean the dataset
df = pd.read_csv('../../AAPL_data.csv')
df = df.drop([0, 1]).reset_index(drop=True)
df.columns = ['Date', 'Close', 'High', 'Low', 'Open', 'Volume']
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Convert numeric columns and drop NaNs
numeric_cols = ['Close', 'High', 'Low', 'Open', 'Volume']
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.dropna(subset=numeric_cols).reset_index(drop=True)

# Outlier detection loop
for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Find outliers
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]

    # Print result
    print(f"\nOutliers detected in '{col}': {len(outliers)}")
    if not outliers.empty:
        print(outliers[['Date', col]])

    # Plot boxplot
    plt.figure(figsize=(6, 1))
    plt.boxplot(df[col], vert=False)
    plt.title(f'Boxplot for {col}')
    plt.xlabel(col)
    plt.grid(True)
    plt.tight_layout()
    plt.show()



