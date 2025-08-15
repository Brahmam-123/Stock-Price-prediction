#python app.py


!pip install dash dash-bootstrap-components plotly

from dash import Dash, dcc, html
import pandas as pd
import plotly.express as px
import dash_bootstrap_components as dbc
from dash.dependencies import Input, Output

# Load Data
# Ensuring that the symbol is set to the one used for prediction.
symbol = 'MSFT'  # Change to the stock symbol you used
# Specify file paths if they are not in the same directory
pred_df = pd.read_csv("/content/MSFT_actual_vs_predicted.csv") #or ./path/to/file/AAPL_actual_vs_predicted.csv
forecast_df = pd.read_csv(f'/content/MSFT_23d_forecast.csv') #or ./path/to/file/AAPL_7d_forecast.csv

# App setup
app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = f"{symbol} Stock Forecast Dashboard"

# Layout
app.layout = dbc.Container([
    html.H1(f"{symbol} Stock Price Forecast Dashboard", className="text-center my-4"),

    dcc.Tabs([
        dcc.Tab(label="Actual vs Predicted", children=[
            dcc.Graph(figure=px.line(pred_df, x="Date", y=["Actual", "Predicted"],
                                     title="Actual vs Predicted Stock Price"))
        ]),
        dcc.Tab(label="Future Forecast", children=[
            dcc.Graph(figure=px.line(forecast_df, x="Date", y="Forecasted Price",
                                     title="Forecasted Future Prices"))
        ]),
        dcc.Tab(label="Residual Plot", children=[
            dcc.Graph(figure=px.line(
                x=pred_df["Date"], y=(pred_df["Actual"] - pred_df["Predicted"]),
                labels={"x": "Date", "y": "Residuals"},
                title="Residuals Over Time"))
        ]),
        dcc.Tab(label="Error Histogram", children=[
            dcc.Graph(figure=px.histogram(
                x=(pred_df["Actual"] - pred_df["Predicted"]),
                nbins=30, title="Prediction Error Histogram"))
        ]),
    ]),

    html.Div(className="text-center mt-4", children=[
        html.A("Download Actual vs Predicted CSV",
               href=f"/download/{symbol}_actual_vs_predicted.csv",
               className="btn btn-primary m-2", target="_blank"),
        html.A("Download Forecast CSV",
               href=f"/download/{symbol}_7d_forecast.csv",
               className="btn btn-success m-2", target="_blank"),
    ])
])

# Server entry point
server = app.server

if __name__ == "__main__":
    app.run(debug=True) # This line has been changed from app.run_server to app.run
