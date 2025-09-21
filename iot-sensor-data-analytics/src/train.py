import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from app_config import AppConfig
from models import train_classifier, train_anomaly_detector, save_models

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=str, default=AppConfig.FEATURES_PARQUET)
    parser.add_argument("--model_dir", type=str, default=AppConfig.MODEL_DIR)
    args = parser.parse_args()

    feats = pd.read_parquet(args.features)
    y = feats["event"].values.astype(int)
    X = feats.drop(columns=[c for c in ["timestamp", "event"] if c in feats.columns]).values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    clf = train_classifier(X_train, y_train, random_state=42)
    X_train_norm = X_train[y_train==0]
    iso = train_anomaly_detector(X_train_norm, random_state=42)

    _ = save_models(clf, iso, args.model_dir)

    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred))
    print(f"Models saved to {args.model_dir}")

if __name__ == "__main__":
    main()
