import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("superstore.csv", encoding="latin1")

df['Order Date'] = pd.to_datetime(df['Order Date'])

# Prepare data for Prophet
sales = df.groupby('Order Date')['Sales'].sum().reset_index()
sales.columns = ['ds', 'y']

# Train model
model = Prophet()
model.fit(sales)

# Create future dates
future = model.make_future_dataframe(periods=180)

# Predict
forecast = model.predict(future)

# Plot forecast
model.plot(forecast)
plt.show()

# Plot trend & seasonality
model.plot_components(forecast)
plt.show()

# Save forecast for Power BI
forecast[['ds','yhat','yhat_lower','yhat_upper']].to_csv(
    "sales_forecast.csv", index=False
)

print("Forecast completed & CSV saved successfully!")
