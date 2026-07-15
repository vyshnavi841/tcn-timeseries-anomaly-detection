import os
import json
import numpy as np
import pandas as pd

PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'processed'))
RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results'))

def main():
    print("Programmatically generating Streamlit dashboard report...")
    
    # Load required data
    raw_test = np.load(os.path.join(PROCESSED_DIR, "raw_test.npy"))
    reconstructed_test = np.load(os.path.join(PROCESSED_DIR, "reconstructed_test.npy"))
    anomaly_scores = pd.read_csv(os.path.join(RESULTS_DIR, "anomaly_scores.csv"))
    
    n_timesteps, n_features = raw_test.shape
    preselected_event_timestamp = 2200
    
    # Compile report matching requirements
    report_data = {
        "signalData": {
            f"Channel_{c}": raw_test[:, c].tolist() for c in range(min(3, n_features))
        },
        "reconstructionData": {
            f"Channel_{c}": reconstructed_test[:, c].tolist() for c in range(min(3, n_features))
        },
        "anomalyScores": [
            {"timestamp": int(row['timestamp']), "score": float(row['smoothed_error'])} 
            for _, row in anomaly_scores.iterrows()
        ],
        "channelContributions": {
            f"Channel_{c}": float((raw_test[preselected_event_timestamp, c] - reconstructed_test[preselected_event_timestamp, c]) ** 2)
            for c in range(n_features)
        }
    }
    
    report_path = os.path.join(RESULTS_DIR, "streamlit_report.json")
    with open(report_path, 'w') as f:
        json.dump(report_data, f)
        
    print(f"Report successfully generated and saved to {report_path}!")

if __name__ == "__main__":
    main()
