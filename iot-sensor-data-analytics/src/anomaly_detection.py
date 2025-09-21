import numpy as np
from sklearn.ensemble import IsolationForest

def detect_anomalies_isoforest(X, contamination=0.02, random_state=42):
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=random_state, n_jobs=-1)
    iso.fit(X)
    scores = iso.decision_function(X)
    labels = (iso.predict(X) == -1).astype(int)
    return labels, scores, iso
