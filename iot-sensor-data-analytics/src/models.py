import os
import joblib
from dataclasses import dataclass
from sklearn.ensemble import RandomForestClassifier, IsolationForest

@dataclass
class ModelArtifacts:
    clf_path: str
    iso_path: str

def train_classifier(X_train, y_train, random_state=42):
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        n_jobs=-1,
        random_state=random_state
    )
    clf.fit(X_train, y_train)
    return clf

def train_anomaly_detector(X_train, random_state=42):
    iso = IsolationForest(
        n_estimators=200,
        contamination=0.02,
        random_state=random_state,
        n_jobs=-1
    )
    iso.fit(X_train)
    return iso

def save_models(clf, iso, model_dir: str) -> ModelArtifacts:
    os.makedirs(model_dir, exist_ok=True)
    clf_path = os.path.join(model_dir, "classifier.joblib")
    iso_path = os.path.join(model_dir, "isolation_forest.joblib")
    joblib.dump(clf, clf_path)
    joblib.dump(iso, iso_path)
    return ModelArtifacts(clf_path=clf_path, iso_path=iso_path)

def load_models(model_dir: str):
    clf_path = os.path.join(model_dir, "classifier.joblib")
    iso_path = os.path.join(model_dir, "isolation_forest.joblib")
    clf = joblib.load(clf_path)
    iso = joblib.load(iso_path)
    return clf, iso
