import pandas as pd

# Load CSV with correct encoding
df = pd.read_csv("superstore.csv", encoding="latin1")

# Convert Order Date to datetime
df['Order Date'] = pd.to_datetime(df['Order Date'])

# Aggregate sales by day (Prophet format)
sales = df.groupby('Order Date')['Sales'].sum().reset_index()

# Rename for Prophet
sales.columns = ['ds', 'y']

# Save clean data
sales.to_csv("clean_sales.csv", index=False)

print("Clean sales data created successfully!")
