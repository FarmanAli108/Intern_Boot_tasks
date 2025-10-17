import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(r"D:\vs code\taskinternboot\train.csv")
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date')

daily = df.groupby('date')['sales'].sum().reset_index()
daily['week_avg'] = daily['sales'].rolling(window=7).mean()
daily['month_avg'] = daily['sales'].rolling(window=30).mean()

plt.figure(figsize=(12,6))
plt.plot(daily['date'], daily['sales'], color='gray', alpha=0.5, label='Actual')
plt.plot(daily['date'], daily['week_avg'], color='blue', label='Weekly Avg')
plt.plot(daily['date'], daily['month_avg'], color='red', label='Monthly Avg')
plt.legend()
plt.title('Sales Forecast Using Moving Average')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print("\n--- Weekly vs Monthly Forecasts (Last 5 Rows) ---")
print(daily[['date','sales','week_avg','month_avg']].tail())
