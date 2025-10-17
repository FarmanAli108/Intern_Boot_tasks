import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(r"D:\vs code\taskinternboot\train.csv")

print("----- First 5 Rows of the Dataset -----")
print(df.head())

print("\n----- Dataset Info -----")
print(df.info())

print("\n----- Missing Values in Each Column -----")
print(df.isnull().sum())

df = df.fillna(method='ffill')
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(by='date')

print("\n----- Descriptive Statistics -----")
print(df['sales'].describe())

mean_sales = df['sales'].mean()
median_sales = df['sales'].median()
mode_sales = df['sales'].mode()[0]

print("\nMean Sales:", mean_sales)
print("Median Sales:", median_sales)
print("Mode Sales:", mode_sales)

daily_sales = df.groupby('date')['sales'].sum().reset_index()
plt.figure(figsize=(12,6))
plt.plot(daily_sales['date'], daily_sales['sales'], color='royalblue')
plt.title('Total Daily Sales Over Time')
plt.xlabel('Date')
plt.ylabel('Total Sales')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
plt.close()

df['month'] = df['date'].dt.month
monthly_sales = df.groupby('month')['sales'].mean().reset_index()

plt.figure(figsize=(10,5))
sns.barplot(data=monthly_sales, x='month', y='sales', color='skyblue', edgecolor='black')
plt.title('Average Monthly Sales')
plt.xlabel('Month')
plt.ylabel('Average Sales')
plt.tight_layout()
plt.show()
plt.close()

print("\n----- Quick Summary -----")
print("Dataset cleaned and analyzed successfully!")
print("Sales trend visualized with line and bar chart.")
