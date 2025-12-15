import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load your dataset
data = pd.read_csv("../AAPL_processed_for_modeling.csv")

# Calculate statistics
mean = data['Close'].mean()
median = data['Close'].median()
mode = data['Close'].mode().iloc[0]
range_ = data['Close'].max() - data['Close'].min()
variance = data['Close'].var()
std_dev = data['Close'].std()
q1 = data['Close'].quantile(0.25)
q3 = data['Close'].quantile(0.75)
iqr = q3 - q1

# Print results
print(f"Mean: {mean}")
print(f"Median: {median}")
print(f"Mode: {mode}")
print(f"Range: {range_}")
print(f"Variance: {variance}")
print(f"Standard Deviation: {std_dev}")
print(f"Q1 (25th percentile): {q1}")
print(f"Q3 (75th percentile): {q3}")
print(f"IQR: {iqr}")


plt.figure(figsize=(8, 5))
plt.hist(data['Close'], bins=20, edgecolor='black', color='skyblue')
plt.title('Histogram of Close Prices')
plt.xlabel('Close Price')
plt.ylabel('Frequency')
plt.grid(axis='y')
plt.tight_layout()
plt.show()

# Descriptive statistics for Volume
mean_vol = data['Volume'].mean()
median_vol = data['Volume'].median()
mode_vol = data['Volume'].mode().iloc[0]
range_vol = data['Volume'].max() - data['Volume'].min()
variance_vol = data['Volume'].var()
std_dev_vol = data['Volume'].std()
q1_vol = data['Volume'].quantile(0.25)
q3_vol = data['Volume'].quantile(0.75)
iqr_vol = q3_vol - q1_vol

# Print results
print(f"Mean: {mean_vol}")
print(f"Median: {median_vol}")
print(f"Mode: {mode_vol}")
print(f"Range: {range_vol}")
print(f"Variance: {variance_vol}")
print(f"Standard Deviation: {std_dev_vol}")
print(f"Q1 (25th percentile): {q1_vol}")
print(f"Q3 (75th percentile): {q3_vol}")
print(f"IQR: {iqr_vol}")


plt.figure(figsize=(8, 5))
plt.hist(data['Volume'], bins=20, edgecolor='black', color='lightcoral')
plt.title('Histogram of Volume')
plt.xlabel('Volume')
plt.ylabel('Frequency')
plt.grid(axis='y')
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
plt.scatter(data['Volume'], data['Close'], alpha=0.7, color='mediumseagreen', edgecolor='black')
plt.title('Scatter Plot of Close vs Volume')
plt.xlabel('Volume')
plt.ylabel('Close Price')
plt.grid(True)
plt.tight_layout()
plt.show()

# Ensure Date column is in datetime format
data['Date'] = pd.to_datetime(data['Date'])

# Sort by Date just in case
data = data.sort_values('Date')

# Plot
plt.figure(figsize=(10, 5))
plt.plot(data['Date'], data['Close'], color='darkblue', linewidth=2)
plt.title('Close Price Over Time')
plt.xlabel('Date')
plt.ylabel('Close Price')
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(x='Quarter', y='Close', data=data, palette='pastel')
plt.title('Close Price Distribution by Quarter')
plt.xlabel('Quarter')
plt.ylabel('Close Price')
plt.grid(axis='y')
plt.tight_layout()
plt.show()




import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
data = pd.read_csv("../AAPL_processed_for_modeling.csv")

# Convert Date column to datetime
data['Date'] = pd.to_datetime(data['Date'])
data = data.sort_values('Date')

# 1) Univariate Analysis – Close
plt.figure(figsize=(6, 4))
sns.histplot(data['Close'], bins=20, kde=True, color='dodgerblue', edgecolor='black')
plt.title('Univariate Distribution: Close Price')
plt.xlabel('Close Price')
plt.ylabel('Frequency')
plt.grid(axis='y')
plt.tight_layout()
plt.show()

# 2) Histogram – Volume
plt.figure(figsize=(6, 4))
sns.histplot(data['Volume'], bins=20, kde=True, color='salmon', edgecolor='black')
plt.title('Univariate Distribution: Volume')
plt.xlabel('Volume')
plt.ylabel('Frequency')
plt.grid(axis='y')
plt.tight_layout()
plt.show()

# 3) Bivariate Analysis – Close vs Volume
plt.figure(figsize=(6, 4))
plt.scatter(data['Volume'], data['Close'], alpha=0.7, color='mediumseagreen', edgecolor='black')
plt.title('Bivariate Analysis: Close vs Volume')
plt.xlabel('Volume')
plt.ylabel('Close Price')
plt.grid(True)
plt.tight_layout()
plt.show()

# 4) Time Series Analysis – Close over Time
plt.figure(figsize=(10, 4))
plt.plot(data['Date'], data['Close'], color='darkblue', linewidth=2)
plt.title('Time Series: Close Price Over Time')
plt.xlabel('Date')
plt.ylabel('Close Price')
plt.grid(True)
plt.tight_layout()
plt.show()

# 5) Seasonal Analysis – Close by Quarter
plt.figure(figsize=(6, 4))
sns.boxplot(x='Quarter', y='Close', data=data, palette='Set3')
plt.title('Seasonal Analysis: Close Price by Quarter')
plt.xlabel('Quarter')
plt.ylabel('Close Price')
plt.grid(axis='y')
plt.tight_layout()
plt.show()
