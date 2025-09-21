import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from app_config import AppConfig
from models import load_models

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=str, default=AppConfig.FEATURES_PARQUET)
    parser.add_argument("--model_dir", type=str, default=AppConfig.MODEL_DIR)
    args = parser.parse_args()

    feats = pd.read_parquet(args.features)
    y = feats["event"].values.astype(int)
    X = feats.drop(columns=[c for c in ["timestamp", "event"] if c in feats.columns]).values

    clf, iso = load_models(args.model_dir)
    y_pred = clf.predict(X)
    print("Classifier Report")
    print(classification_report(y, y_pred))
    print("Confusion Matrix")
    print(confusion_matrix(y, y_pred))

    iso_scores = iso.decision_function(X)
    print("Anomaly score summary (IsolationForest):")
    print(pd.Series(iso_scores).describe())

if __name__ == "__main__":
    main()
