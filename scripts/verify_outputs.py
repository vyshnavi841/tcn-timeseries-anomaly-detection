import os
import json
import pandas as pd
import numpy as np

def verify():
    print("Starting verification checks...")
    
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    
    # 1. Config and setup files
    assert os.path.exists(os.path.join(root_dir, "docker-compose.yml")), "Missing docker-compose.yml"
    assert os.path.exists(os.path.join(root_dir, "Dockerfile")), "Missing Dockerfile"
    assert os.path.exists(os.path.join(root_dir, ".env.example")), "Missing .env.example"
    print("✓ Setup files exist.")
    
    # 2. submission.json schema validation
    sub_path = os.path.join(root_dir, "submission.json")
    assert os.path.exists(sub_path), "Missing submission.json"
    with open(sub_path, 'r') as f:
        config = json.load(f)
    
    assert "dataset_used" in config, "Missing 'dataset_used' in submission.json"
    assert "model_hyperparameters" in config, "Missing 'model_hyperparameters' in submission.json"
    assert "thresholding_params" in config, "Missing 'thresholding_params' in submission.json"
    
    mh = config["model_hyperparameters"]
    for key in ["window_size", "latent_dim", "tcn_layers", "tcn_kernel_size"]:
        assert key in mh, f"Missing model hyperparameter: {key}"
        assert isinstance(mh[key], int), f"Model hyperparameter {key} must be an integer"
        
    tp = config["thresholding_params"]
    assert "percentile" in tp and "quantile" in tp["percentile"], "Missing percentile quantile"
    assert "pot" in tp and "initial_quantile" in tp["pot"], "Missing POT initial_quantile"
    print("✓ submission.json schema is valid.")
    
    # 3. Data files
    processed_dir = os.path.join(root_dir, "data", "processed")
    assert os.path.exists(os.path.join(processed_dir, "train.npy")), "Missing train.npy"
    assert os.path.exists(os.path.join(processed_dir, "test.npy")), "Missing test.npy"
    print("✓ Preprocessed numpy datasets exist.")
    
    # 4. Model weight file
    model_path = os.path.join(root_dir, "models", "tcn_autoencoder.pth")
    assert os.path.exists(model_path), "Missing tcn_autoencoder.pth"
    print("✓ Model weight artifact exists.")
    
    # 5. CSV results files and headers
    results_dir = os.path.join(root_dir, "results")
    
    # anomaly_scores.csv
    scores_path = os.path.join(results_dir, "anomaly_scores.csv")
    assert os.path.exists(scores_path), "Missing anomaly_scores.csv"
    df_scores = pd.read_csv(scores_path)
    for col in ["timestamp", "raw_error", "smoothed_error"]:
        assert col in df_scores.columns, f"Missing column {col} in anomaly_scores.csv"
        
    # anomalies_percentile.csv
    perc_path = os.path.join(results_dir, "anomalies_percentile.csv")
    assert os.path.exists(perc_path), "Missing anomalies_percentile.csv"
    df_perc = pd.read_csv(perc_path)
    for col in ["timestamp", "anomaly_score"]:
        assert col in df_perc.columns, f"Missing column {col} in anomalies_percentile.csv"
        
    # anomalies_pot.csv
    pot_path = os.path.join(results_dir, "anomalies_pot.csv")
    assert os.path.exists(pot_path), "Missing anomalies_pot.csv"
    df_pot = pd.read_csv(pot_path)
    for col in ["timestamp", "anomaly_score"]:
        assert col in df_pot.columns, f"Missing column {col} in anomalies_pot.csv"
        
    print("✓ CSV evaluation results exist with correct headers.")
    
    # 6. streamlit_report.json schema validation
    report_path = os.path.join(results_dir, "streamlit_report.json")
    assert os.path.exists(report_path), "Missing streamlit_report.json"
    with open(report_path, 'r') as f:
        report = json.load(f)
        
    for key in ["signalData", "reconstructionData", "anomalyScores", "channelContributions"]:
        assert key in report, f"Missing key in report: {key}"
        
    assert isinstance(report["signalData"], dict), "signalData must be an object"
    assert isinstance(report["reconstructionData"], dict), "reconstructionData must be an object"
    assert isinstance(report["anomalyScores"], list), "anomalyScores must be an array"
    assert isinstance(report["channelContributions"], dict), "channelContributions must be an object"
    
    print("✓ streamlit_report.json schema is valid.")
    print("\nALL VERIFICATION CHECKS PASSED SUCCESSFULLY! 🎉")

if __name__ == "__main__":
    verify()
