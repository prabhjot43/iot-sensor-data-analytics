import sqlite3
import pandas as pd
import plotly.express as px
from dash import Dash, dcc, html
from app_config import AppConfig

def load_df(limit=5000):
    conn = sqlite3.connect(AppConfig.DB_PATH)
    df = pd.read_sql(f"SELECT * FROM sensor_readings ORDER BY timestamp DESC LIMIT {limit}", conn, parse_dates=["timestamp"])
    conn.close()
    return df.sort_values("timestamp")

app = Dash(__name__)
app.title = "IoT Sensor Analytics (Dash)"
df = load_df()

sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
fig = px.line(df, x="timestamp", y=sensor_cols, title="Sensor Signals Over Time")

app.layout = html.Div(children=[
    html.H1(children="IoT Sensor Data Analytics — Dash App"),
    dcc.Graph(id="signals", figure=fig),
])

if __name__ == "__main__":
    app.run_server(debug=True)
