import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score

df = pd.read_csv(r"D:\vs code\taskinternboot\train.csv")
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date')

daily = df.groupby('date')['sales'].sum().reset_index()
daily['day_num'] = np.arange(len(daily))
daily['month'] = daily['date'].dt.month
daily['dayofweek'] = daily['date'].dt.dayofweek

cut = int(len(daily)*0.9)
train = daily[:cut]
test = daily[cut:]

lin = LinearRegression()
lin.fit(train[['day_num','month','dayofweek']], train['sales'])
test['lin_pred'] = lin.predict(test[['day_num','month','dayofweek']])

poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(train[['day_num']])
X_test_poly = poly.transform(test[['day_num']])
poly_model = LinearRegression()
poly_model.fit(X_train_poly, train['sales'])
test['poly_pred'] = poly_model.predict(X_test_poly)

month_dummies = pd.get_dummies(daily['month'], prefix='m', drop_first=True)
fullX = pd.concat([daily[['day_num']], month_dummies], axis=1)
X_train2 = fullX.iloc[:cut, :]
X_test2 = fullX.iloc[cut:, :]
reg_season = LinearRegression()
reg_season.fit(X_train2, train['sales'])
test['season_pred'] = reg_season.predict(X_test2)

r2_lin = r2_score(test['sales'], test['lin_pred'])
r2_poly = r2_score(test['sales'], test['poly_pred'])
r2_season = r2_score(test['sales'], test['season_pred'])

print("\nR2 Scores:")
print("Linear :", round(r2_lin,4))
print("Polynomial :", round(r2_poly,4))
print("Seasonality :", round(r2_season,4))

plt.figure(figsize=(11,6))
plt.plot(test['date'], test['sales'], label='Actual', color='black')
plt.plot(test['date'], test['lin_pred'], '--', label='Linear', alpha=0.6)
plt.plot(test['date'], test['poly_pred'], '--', label='Polynomial', alpha=0.6)
plt.plot(test['date'], test['season_pred'], '--', label='Seasonality', alpha=0.8)
plt.legend()
plt.title('Regression Comparison')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
