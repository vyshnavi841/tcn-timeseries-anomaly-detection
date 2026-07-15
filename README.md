# Spacecraft Telemetry Anomaly Detector (TCN Autoencoder)

An unsupervised time-series anomaly detection system built with a Temporal Convolutional Network (TCN) Autoencoder, Extreme Value Theory (Peak-Over-Threshold thresholding), and Streamlit.

---

## Architecture Overview

The system consists of:
1.  **TCN Autoencoder**: A PyTorch network using causal, dilated 1D convolutions for temporal pattern modeling and transposed convolutions for causal reconstruction.
2.  **Peak-Over-Threshold (POT)**: A statistical thresholding mechanism based on fitting a Generalized Pareto Distribution (GPD) to extreme reconstruction errors.
3.  **Streamlit Dashboard**: A dashboard for signal visualization, reconstruction overlay, interactive anomaly thresholding, and channel contribution analysis.

---

## Project Structure

```
├── docker-compose.yml       # Container services
├── Dockerfile               # Streamlit application image
├── .env.example             # Setup environment variables template
├── submission.json          # Model configurations
├── requirements.txt         # Package dependencies
├── scripts/
│   ├── preprocess_data.py   # Downloader, MinMax scaler, and sliding windowing
│   ├── train.py             # PyTorch TCN Autoencoder training loop
│   ├── evaluate.py          # Reconstruction, EMA, Percentile, and POT
│   ├── generate_report.py   # Compiles streamlit_report.json
│   └── verify_outputs.py    # Suite of compliance and schema checks
├── app/
│   └── main.py              # Streamlit dashboard
├── docs/
│   └── TCN_vs_LSTM.md       # Architectural justification
└── README.md                # Project documentation
```

---

## Getting Started

### Prerequisites
*   Docker & Docker Compose

### Quick Start (All-in-One Container execution)

1.  **Initialize Environment File**:
    ```bash
    cp .env.example .env
    ```

2.  **Build the Container Environment**:
    ```bash
    docker compose build
    ```

3.  **Run the Complete ML Pipeline**:
    *   **Step A: Preprocess Data** (Downloads NASA SMAP `P-1` or falls back to synthetic SMAP telemetry):
        ```bash
        docker compose run --rm app python scripts/preprocess_data.py
        ```
    *   **Step B: Train TCN Autoencoder**:
        ```bash
        docker compose run --rm app python scripts/train.py
        ```
    *   **Step C: Evaluate & Find Thresholds**:
        ```bash
        docker compose run --rm app python scripts/evaluate.py
        ```

4.  **Launch the Dashboard**:
    ```bash
    docker compose up -d
    ```
    Access the application at **`http://localhost:8501`**.

5.  **Generate Verification Report**:
    To programmatically check schemas and outputs:
    ```bash
    docker compose run --rm app python scripts/generate_report.py
    docker compose run --rm app python scripts/verify_outputs.py
    ```

---

## Verification & Compliance Checks

To verify that all required outputs (such as CSVs, JSON reports, and serialized weights) conform to the project specifications, the validation suite verifies that:
*   `submission.json` matches the required parameters.
*   `results/anomaly_scores.csv` contains headers `timestamp`, `raw_error`, `smoothed_error`.
*   `results/anomalies_percentile.csv` and `results/anomalies_pot.csv` contain `timestamp` and `anomaly_score`.
*   `results/streamlit_report.json` contains the visualization data.
