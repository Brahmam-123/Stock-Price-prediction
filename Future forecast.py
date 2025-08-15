# === SAVE ACTUAL vs PREDICTED ===
results_df = pd.DataFrame({
    'Date': data['Date'][-len(actual):].values,
    'Actual': actual.flatten(),
    'Predicted': predictions.flatten(),
})
results_df.to_csv(f'{symbol}_actual_vs_predicted.csv', index=False)
print(f"Saved: {symbol}_actual_vs_predicted.csv")

# === SAVE FUTURE FORECAST ===
forecast_df = pd.DataFrame({
    'Date': future_dates,
    'Forecasted Price': future_preds.flatten()
})
forecast_df.to_csv(f'{symbol}_{forecast_days}d_forecast.csv', index=False)
print(f"Saved: {symbol}_{forecast_days}d_forecast.csv")
