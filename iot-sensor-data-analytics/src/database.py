import argparse
import sqlite3
import pandas as pd
from app_config import AppConfig

def ingest_csv_to_sqlite(csv_path: str, db_path: str):
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    conn = sqlite3.connect(db_path)
    df.to_sql("sensor_readings", conn, if_exists="replace", index=False)
    conn.close()
    print(f"Ingested {len(df)} rows into {db_path} (table: sensor_readings)")

def query_latest(db_path: str, limit: int = 1000):
    conn = sqlite3.connect(db_path)
    query = (
        "SELECT * FROM sensor_readings "
        "ORDER BY timestamp DESC "
        f"LIMIT {limit}"
    )
    df = pd.read_sql(query, conn, parse_dates=["timestamp"])
    conn.close()
    return df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=AppConfig.CSV_PATH)
    parser.add_argument("--db", type=str, default=AppConfig.DB_PATH)
    parser.add_argument("--ingest", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if args.ingest:
        ingest_csv_to_sqlite(args.csv, args.db)
    if args.preview:
        df = query_latest(args.db, limit=10)
        print(df.head())

if __name__ == "__main__":
    main()
