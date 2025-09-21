import os
from dataclasses import dataclass

@dataclass
class AppConfig:
    RANDOM_SEED: int = int(os.environ.get("RANDOM_SEED", 42))
    DB_PATH: str = os.environ.get("DB_PATH", "data/sensors.db")
    CSV_PATH: str = os.environ.get("CSV_PATH", "data/simulated_sensors.csv")
    CLEAN_PARQUET: str = os.environ.get("CLEAN_PARQUET", "data/clean.parquet")
    FEATURES_PARQUET: str = os.environ.get("FEATURES_PARQUET", "data/features.parquet")
    MODEL_DIR: str = os.environ.get("MODEL_DIR", "data/models")
