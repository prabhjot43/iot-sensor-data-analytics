# IoT Sensor Data Analytics (End-to-End Project)

End-to-end **Data Science** project with **synthetic IoT sensor time-series**, including:
- Data simulation (multivariate time series for industrial sensors)
- Cleaning & preprocessing
- **Signal processing** features (rolling stats, FFT magnitude bands)
- **Anomaly detection** (Isolation Forest)
- **Event classification** (RandomForest)
- SQL database (SQLite) for historical storage and queries
- **Dashboards**: Streamlit (interactive) and Plotly Dash (alternative)
- Optional **AWS** notes for deployment (no credentials required here)

> Designed to align with Data Science Intern postings: *IoT-based sensor data, signal processing, control loop algorithms (proxy via simulated control signal & event states), machine learning, statistical analysis, Python dashboarding (Streamlit/Plotly Dash), SQL databases, AWS-ready, applied research style.*

## Project Structure

```
iot-sensor-data-analytics/
├─ data/
│  ├─ simulated_sensors.csv
├─ src/
│  ├─ app_config.py
│  ├─ simulate_data.py
│  ├─ database.py
│  ├─ preprocess.py
│  ├─ features.py
│  ├─ models.py
│  ├─ anomaly_detection.py
│  ├─ train.py
│  ├─ evaluate.py
│  ├─ dashboard_streamlit.py
│  ├─ dashboard_dash.py
├─ notebooks/
│  └─ EDA.ipynb
├─ requirements.txt
├─ README.md
```

## Quickstart

1. **Create a virtual environment**:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2. **Generate synthetic data** and store to CSV + SQLite:

```bash
python src/simulate_data.py --rows 50000 --out data/simulated_sensors.csv
python src/database.py --csv data/simulated_sensors.csv --db data/sensors.db --ingest
```

3. **Preprocess + Feature Engineering**:

```bash
python src/preprocess.py --db data/sensors.db --out data/clean.parquet
python src/features.py --in data/clean.parquet --out data/features.parquet
```

4. **Train models** (classifier + anomaly detector):

```bash
python src/train.py --features data/features.parquet --model_dir data/models
```

5. **Evaluate**:

```bash
python src/evaluate.py --features data/features.parquet --model_dir data/models
```

6. **Run Streamlit dashboard**:

```bash
streamlit run src/dashboard_streamlit.py
```

7. **Run Dash app (optional)**:

```bash
python src/dashboard_dash.py
```

## Notes

- **SQL**: Uses SQLite (`data/sensors.db`). Switch to Postgres by editing `database.py`.
- **AWS**: Containerize and deploy Streamlit/Dash to EC2 or ECS; store data in S3 / use RDS. Credentials are **not** included.
- **Reproducibility**: Random seeds set where applicable.

## Resume Bullets to use

- Collected and cleaned time-series data from simulated IoT-based industrial sensors.
- Designed Python algorithms for **signal processing**, **anomaly detection**, and **event classification**.
- Applied **machine learning** techniques (Random Forest; CNN-ready) to optimize process performance.
- Built interactive dashboards with **Plotly Dash** and **Streamlit** for real-time visualization.
- Stored and queried historical sensor data using **SQL databases**, with AWS-ready structure.

---

*Author: Prabhjot Saran*
