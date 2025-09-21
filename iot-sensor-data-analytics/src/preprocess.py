import argparse
import sqlite3
import pandas as pd
from app_config import AppConfig

def load_from_sqlite(db_path: str) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM sensor_readings ORDER BY timestamp ASC", conn, parse_dates=["timestamp"])
    conn.close()
    return df

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    df[sensor_cols] = df[sensor_cols].ffill().bfill()
    for c in sensor_cols:
        q1, q99 = df[c].quantile(0.01), df[c].quantile(0.99)
        df[c] = df[c].clip(lower=q1, upper=q99)
    df["control_state"] = df["control_state"].astype(int)
    df["event"] = df["event"].astype(int)
    return df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=str, default=AppConfig.DB_PATH)
    parser.add_argument("--out", type=str, default=AppConfig.CLEAN_PARQUET)
    args = parser.parse_args()
    df = load_from_sqlite(args.db)
    df_clean = preprocess(df)
    df_clean.to_parquet(args.out, index=False)
    print(f"Saved cleaned data to {args.out}. Rows: {len(df_clean)}")

if __name__ == "__main__":
    main()
