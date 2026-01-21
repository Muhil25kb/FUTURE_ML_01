import pandas as pd
from prophet import Prophet

# Load cleaned sales data
sales = pd.read_csv("clean_sales.csv")

# Prophet requires 'ds' as date
sales['ds'] = pd.to_datetime(sales['ds'])

# Train model
model = Prophet()
model.fit(sales)

# Create future dates (6 months forecast)
future = model.make_future_dataframe(periods=180)

forecast = model.predict(future)

# Save forecast for Power BI
forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].to_csv(
    "sales_forecast.csv", index=False
)

print("Model trained and forecast saved successfully!")
