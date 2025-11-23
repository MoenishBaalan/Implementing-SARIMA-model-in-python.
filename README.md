# Implementing-SARIMA-model-in-python.


### Name : Moenish Baalan G
### Reg No : 212223220057

### AIM:
To implement SARIMA model using python.
### ALGORITHM:
1. Explore the dataset
2. Check for stationarity of time series
3. Determine SARIMA models parameters p, q
4. Fit the SARIMA model
5. Make time series predictions and Auto-fit the SARIMA model
6. Evaluate model predictions
### PROGRAM:
```
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error

# ====== LOAD DATA ======
data = pd.read_csv("asiacup.csv")

# Make sure data is sorted by Year
data = data.sort_values(by='Year')

# Set 'Year' as index
data.set_index('Year', inplace=True)

# Change this to match your column name exactly
target_col = 'Avg Bat Strike Rate'  # <-- change if your CSV name differs

# ====== VISUALIZE DATA ======
plt.figure(figsize=(10, 6))
plt.plot(data.index, data[target_col], color='blue', marker='o')
plt.xlabel('Year')
plt.ylabel('Average Batting Strike Rate')
plt.title('Average Batting Strike Rate over Years (Asia Cup)')
plt.grid(True)
plt.show()

# ====== STATIONARITY TEST ======
def check_stationarity(timeseries):
    result = adfuller(timeseries.dropna())
    print('ADF Statistic:', result[0])
    print('p-value:', result[1])
    print('Critical Values:')
    for key, value in result[4].items():
        print(f'\t{key}: {value}')

check_stationarity(data[target_col])

# ====== ACF & PACF ======
plot_acf(data[target_col].dropna())
plt.show()

plot_pacf(data[target_col].dropna())
plt.show()

# ====== TRAIN-TEST SPLIT ======
train_size = int(len(data) * 0.8)
train, test = data[target_col][:train_size], data[target_col][train_size:]

# ====== FIT SARIMA MODEL ======
sarima_model = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 2))  # season=2 since yearly data is short
sarima_result = sarima_model.fit(disp=False)

# ====== FORECAST ======
predictions = sarima_result.predict(start=len(train), end=len(train) + len(test) - 1, typ='levels')

# ====== EVALUATE ======
rmse = np.sqrt(mean_squared_error(test, predictions))
print('Root Mean Squared Error (RMSE):', rmse)

# ====== PLOT RESULTS ======
plt.figure(figsize=(10, 6))
plt.plot(train.index, train, label='Training Data', color='blue')
plt.plot(test.index, test, label='Actual Test Data', color='green')
plt.plot(test.index, predictions, label='Predicted Data', color='red', linestyle='--')
plt.xlabel('Year')
plt.ylabel('Average Batting Strike Rate')
plt.title('SARIMA Forecasting - Avg Batting Strike Rate')
plt.legend()
plt.grid(True)
plt.show()
```
### OUTPUT:
<img width="1072" height="680" alt="Screenshot 2025-11-23 172828" src="https://github.com/user-attachments/assets/be160ce4-ace3-4325-b880-54942f0ef0dc" />

<img width="751" height="536" alt="Screenshot 2025-11-23 172837" src="https://github.com/user-attachments/assets/b00bb947-cbbf-459a-8a35-5932cf3f5354" />

<img width="717" height="530" alt="Screenshot 2025-11-23 172844" src="https://github.com/user-attachments/assets/821042a9-3c32-45ab-a69f-52313b50efaa" />

<img width="1054" height="685" alt="Screenshot 2025-11-23 172901" src="https://github.com/user-attachments/assets/ec3bb623-32c9-4ebf-9be8-edd3cfdb0de3" />


### RESULT:
Thus the program run successfully based on the SARIMA model.
