import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from app_config import AppConfig

def generate_synthetic_iot(rows=50000, sensors=3, seed=42):
    rng = np.random.default_rng(seed)
    start = datetime.now() - timedelta(hours=rows//6)  # ~10s interval
    timestamps = [start + timedelta(seconds=10*i) for i in range(rows)]
    control_state = rng.choice([0,1,2,3], size=rows, p=[0.05,0.65,0.25,0.05])
    data = { "timestamp": timestamps, "control_state": control_state }
    for k in range(sensors):
        base = 50 + 10*np.sin(np.linspace(0, 100*np.pi, rows) + k)
        noise = rng.normal(0, 2 + 0.5*k, rows)
        state_effect = (control_state==2)*rng.normal(8, 1.5, rows) + (control_state==3)*rng.normal(20,3.0, rows)
        spikes = np.zeros(rows); idx = rng.choice(np.arange(rows), size=rows//200, replace=False)
        spikes[idx] = rng.normal(25, 5, size=idx.size)
        data[f"sensor_{k+1}"] = base + noise + state_effect + spikes
    event = ((control_state==3) | (np.max([data["sensor_1"], data["sensor_2"], data["sensor_3"]], axis=0) > 85)).astype(int)
    data["event"] = event
    return pd.DataFrame(data)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=50000)
    parser.add_argument("--out", type=str, default=AppConfig.CSV_PATH)
    parser.add_argument("--seed", type=int, default=AppConfig.RANDOM_SEED)
    args = parser.parse_args()
    df = generate_synthetic_iot(rows=args.rows, seed=args.seed)
    df.to_csv(args.out, index=False)
    print(f"Saved synthetic data to {args.out}. Rows: {len(df)}")

if __name__ == "__main__":
    main()
