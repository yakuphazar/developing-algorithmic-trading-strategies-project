# This script covers the data collection and preparation steps
# of the algorithmic trading workflow using Apple stock data.

import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.table import Table

# Download Apple stock data
data = yf.download('AAPL', start='2015-01-01', end='2023-12-31')

# Save the data to a CSV file
data.to_csv('AAPL_data.csv')
print("✅ Data downloaded and saved as AAPL_data.csv")

# Select relevant columns and display first 5 rows
df = data[['Open', 'High', 'Low', 'Close', 'Volume']].reset_index()
print(df.head())

df_table = df.head()

# Table Visualization
fig, ax = plt.subplots(figsize=(13, 3))
ax.set_axis_off()

# Create Table object
table = Table(ax, bbox=[0, 0, 1, 1])

# Define colors
col_colors = ['#004c6d'] * len(df.columns)
cell_color_1 = '#e8f4f8'
cell_color_2 = '#d0eaf1'

n_rows, n_cols = df_table.shape
width, height = 1.0 / n_cols, 1.0 / (n_rows + 1)

# Header cells
for i, col in enumerate(df_table.columns):
    cell = table.add_cell(0, i, width, height, text=col, loc='center', facecolor=col_colors[i])
    cell.get_text().set_color('white')
    cell.get_text().set_weight('bold')

# Data cells
for row in range(n_rows):
    for col in range(n_cols):
        value = df_table.iloc[row, col]
        bgcolor = cell_color_1 if row % 2 == 0 else cell_color_2
        table.add_cell(row + 1, col, width, height,
                       text=str(round(value, 2)) if isinstance(value, float) else value,
                       loc='center', facecolor=bgcolor)

# Add table to axis
ax.add_table(table)

# Set title and show plot 
plt.title("Apple Inc. Stock Data - First 5 Days", fontsize=14, weight='bold')
plt.show()

