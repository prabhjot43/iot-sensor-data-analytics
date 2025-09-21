import streamlit as st
import pandas as pd
import sqlite3
import plotly.express as px
from app_config import AppConfig

st.set_page_config(page_title="IoT Sensor Dashboard", layout="wide")
DB_PATH = AppConfig.DB_PATH

@st.cache_data
def load_latest(limit=2000):
    conn = sqlite3.connect(DB_PATH)
    query = (
        "SELECT * FROM sensor_readings "
        "ORDER BY timestamp DESC "
        f"LIMIT {limit}"
    )
    df = pd.read_sql(query, conn, parse_dates=["timestamp"])
    conn.close()
    return df.sort_values("timestamp")

st.title("IoT Sensor Data Analytics — Streamlit Dashboard")
st.markdown("Real-time visualization of **IoT-based sensor data**, with **event** flags and **control states**.")

limit = st.sidebar.slider("Rows to load", min_value=500, max_value=20000, value=2000, step=500)
df = load_latest(limit=limit)

sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
sensor_sel = st.multiselect("Select sensors", options=sensor_cols, default=sensor_cols)

if sensor_sel:
    fig = px.line(df, x="timestamp", y=sensor_sel, title="Sensor Signals Over Time")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Event & Control State Overview")
col1, col2 = st.columns(2)
with col1:
    fig_evt = px.area(df, x="timestamp", y="event", title="Event Flag (1=event)")
    st.plotly_chart(fig_evt, use_container_width=True)
with col2:
    fig_ctrl = px.scatter(df, x="timestamp", y="control_state", title="Control State", opacity=0.6)
    st.plotly_chart(fig_ctrl, use_container_width=True)

st.caption(f"DB: {DB_PATH} | Rows shown: {len(df)}")
