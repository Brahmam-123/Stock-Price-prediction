# === INSTALL DEPENDENCIES ===
!pip install alpha_vantage pandas numpy scikit-learn matplotlib keras PyWavelets seaborn
#V6HUF9X190I5YFDN(API KEY)
import pandas as pd
import numpy as np
from alpha_vantage.timeseries import TimeSeries
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from keras.models import Sequential
from keras.layers import LSTM, Dense
import pywt
import matplotlib.pyplot as plt
import seaborn as sns

# === USER INPUT ===
api_key = input("Enter your Alpha Vantage API key: ")
symbol = input("Enter stock symbol (e.g., AAPL, MSFT): ").upper()
forecast_days = int(input("Enter number of days to forecast: "))

# === STEP 1: FETCH STOCK DATA ===
print(f"\nFetching data for {symbol}...")
ts = TimeSeries(key=api_key, output_format='pandas')
data, _ = ts.get_daily(symbol=symbol, outputsize='full')
data = data.sort_index()
data = data[['4. close']].rename(columns={'4. close': 'Close'})
data = data.reset_index()
data.columns = ['Date', 'Close']
data['Date'] = pd.to_datetime(data['Date'])

# === STEP 2: WAVELET TRANSFORM ===
print("Applying Wavelet Transform...")
def wavelet_transform(series, wavelet='db4', level=1):
    coeffs = pywt.wavedec(series, wavelet, level=level)
    coeffs[1:] = [np.zeros_like(c) for c in coeffs[1:]]
    reconstructed = pywt.waverec(coeffs, wavelet)
    return reconstructed[:len(series)]

data['Smoothed'] = wavelet_transform(data['Close'].values)

# === STEP 3: DATA PREPROCESSING ===
scaler = MinMaxScaler()
scaled = scaler.fit_transform(data[['Smoothed']])
data['Scaled'] = scaled

# === STEP 4: TRAIN/TEST SPLIT ===
look_back = 60
train_size = int(len(data) * 0.8)
train, test = scaled[:train_size], scaled[train_size - look_back:]

def create_dataset(dataset, look_back=60):
    X, y = [], []
    for i in range(look_back, len(dataset)):
        X.append(dataset[i - look_back:i, 0])
        y.append(dataset[i, 0])
    return np.array(X), np.array(y)

X_train, y_train = create_dataset(train, look_back)
X_test, y_test = create_dataset(test, look_back)

X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# === STEP 5: BUILD & TRAIN LSTM MODEL ===
print("Training LSTM model...")
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(look_back, 1)))
model.add(LSTM(50, return_sequences=False))
model.add(Dense(25))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mean_squared_error')
model.fit(X_train, y_train, batch_size=64, epochs=30, verbose=1)

# === STEP 6: PREDICTION ===
predictions = model.predict(X_test)
predictions = scaler.inverse_transform(predictions)

# === STEP 7: FUTURE FORECASTING ===
print(f"Forecasting next {forecast_days} days...")
last_sequence = test[-look_back:].reshape(1, look_back, 1)
future_preds = []
for _ in range(forecast_days):
    next_pred = model.predict(last_sequence)[0, 0]
    future_preds.append(next_pred)
    next_input = np.append(last_sequence[0, 1:], [[next_pred]], axis=0)
    last_sequence = next_input.reshape(1, look_back, 1)

future_preds = scaler.inverse_transform(np.array(future_preds).reshape(-1, 1))

# === STEP 8: EVALUATE MODEL ===
actual = scaler.inverse_transform(y_test.reshape(-1, 1))
rmse = np.sqrt(mean_squared_error(actual, predictions))
mae = mean_absolute_error(actual, predictions)
r2 = r2_score(actual, predictions)
print(f"\nModel Performance:\nRMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")

# === STEP 9: PLOT RESULTS ===
plt.figure(figsize=(14, 6))
plt.plot(data['Date'][-len(actual):], actual, label='Actual')
plt.plot(data['Date'][-len(actual):], predictions, label='Predicted')
plt.title(f'{symbol} Stock Price Prediction')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.grid(True)
plt.show()

# === STEP 10: PLOT FUTURE FORECAST ===
last_date = data['Date'].iloc[-1]
future_dates = pd.date_range(last_date, periods=forecast_days + 1, freq='B')[1:]

plt.figure(figsize=(14, 5))
plt.plot(future_dates, future_preds, marker='o', label='Forecasted Price')
plt.title(f'{symbol} - {forecast_days} Day Forecast')
plt.xlabel('Date')
plt.ylabel('Forecasted Price')
plt.grid(True)
plt.legend()
plt.show()

# === EXTRA PLOTS ===

# 1. Residual Plot
residuals = actual.flatten() - predictions.flatten()
plt.figure(figsize=(12, 4))
plt.plot(residuals, color='red', alpha=0.6)
plt.title("Residual Plot (Actual - Predicted)")
plt.ylabel("Residuals")
plt.grid(True)
plt.show()

# 2. Error Histogram
plt.figure(figsize=(8, 4))
sns.histplot(residuals, bins=30, kde=True, color='orange')
plt.title("Histogram of Prediction Errors")
plt.xlabel("Prediction Error")
plt.grid(True)
plt.show()

# 3. Correlation Plot
plt.figure(figsize=(6, 6))
sns.scatterplot(x=actual.flatten(), y=predictions.flatten())
plt.title("Actual vs Predicted")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.grid(True)
plt.show()

# 4. Compare Close, Smoothed and Predicted
plt.figure(figsize=(14, 5))
plt.plot(data['Date'], data['Close'], label='Original Close', alpha=0.5)
plt.plot(data['Date'], data['Smoothed'], label='Smoothed (Wavelet)', alpha=0.7)
plt.plot(data['Date'][-len(predictions):], predictions, label='Predicted', color='black')
plt.title(f'{symbol} - Close vs Smoothed vs Predicted')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.grid(True)
plt.show()
