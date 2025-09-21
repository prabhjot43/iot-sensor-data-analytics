import argparse
import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from app_config import AppConfig

def rolling_features(df, sensor_cols, window=60):
    out = pd.DataFrame(index=df.index)
    for c in sensor_cols:
        out[f"{c}_mean_{window}"] = df[c].rolling(window).mean()
        out[f"{c}_std_{window}"] = df[c].rolling(window).std()
        out[f"{c}_min_{window}"] = df[c].rolling(window).min()
        out[f"{c}_max_{window}"] = df[c].rolling(window).max()
        out[f"{c}_rms_{window}"] = (df[c]**2).rolling(window).mean().pow(0.5)
    return out.fillna(method="bfill")

def fft_band_features(df, sensor_cols, sample_rate_hz=0.1, window=256):
    out = pd.DataFrame(index=df.index)
    half = window // 2
    for c in sensor_cols:
        arr = df[c].values
        mag_low = np.zeros(len(arr)); mag_mid = np.zeros(len(arr)); mag_high = np.zeros(len(arr))
        for i in range(0, len(arr)-window, half):
            windowed = arr[i:i+window] * np.hanning(window)
            fft_vals = np.abs(rfft(windowed))
            freqs = rfftfreq(window, d=1.0/sample_rate_hz)
            def band_mag(lo, hi):
                mask = (freqs>=lo) & (freqs<hi)
                return float(fft_vals[mask].sum()) if mask.any() else 0.0
            mag_low[i:i+half] = band_mag(0.0, 0.02)
            mag_mid[i:i+half] = band_mag(0.02, 0.05)
            mag_high[i:i+half] = band_mag(0.05, 0.1)
        out[f"{c}_fft_low"] = mag_low
        out[f"{c}_fft_mid"] = mag_mid
        out[f"{c}_fft_high"] = mag_high
    return out.fillna(method="bfill")

def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    feats_roll = rolling_features(df, sensor_cols, window=60)
    feats_fft = fft_band_features(df, sensor_cols, sample_rate_hz=0.1, window=256)
    control_dummies = pd.get_dummies(df["control_state"], prefix="control")
    X = pd.concat([feats_roll, feats_fft, control_dummies], axis=1).fillna(0.0)
    y_event = df["event"].astype(int).values
    X["timestamp"] = df["timestamp"].values
    return X, y_event

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", type=str, default=AppConfig.CLEAN_PARQUET)
    parser.add_argument("--out", type=str, default=AppConfig.FEATURES_PARQUET)
    args = parser.parse_args()
    df = pd.read_parquet(args.inp)
    X, y = build_feature_table(df)
    feats = X.copy()
    feats["event"] = y
    feats.to_parquet(args.out, index=False)
    print(f"Saved features to {args.out}. Rows: {len(feats)} | Cols: {len(feats.columns)}")

if __name__ == "__main__":
    main()
