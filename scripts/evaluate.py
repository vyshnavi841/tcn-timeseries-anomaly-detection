import os
import json
import torch
import numpy as np
import pandas as pd
import pickle
from scipy.stats import genpareto

# Import model definition
from train import TCNAutoencoder

# Load config
CONFIG_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'submission', '..', 'submission.json'))
with open(CONFIG_PATH, 'r') as f:
    config = json.load(f)

hyperparams = config['model_hyperparameters']
window_size = hyperparams['window_size']
latent_dim = hyperparams['latent_dim']
tcn_layers = hyperparams['tcn_layers']
tcn_kernel_size = hyperparams['tcn_kernel_size']

percentile_q = config['thresholding_params']['percentile']['quantile']
pot_init_q = config['thresholding_params']['pot']['initial_quantile']

PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'processed'))
MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models'))
RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results'))

os.makedirs(RESULTS_DIR, exist_ok=True)

def reconstruct_data(model, data_windows, device):
    """Reconstructs the windowed sequences using the TCN model."""
    model.eval()
    reconstructed_list = []
    
    # Process in batches to save memory
    batch_size = 128
    num_windows = len(data_windows)
    
    with torch.no_grad():
        for i in range(0, num_windows, batch_size):
            batch = data_windows[i:i+batch_size]
            batch_tensor = torch.tensor(batch, dtype=torch.float32).permute(0, 2, 1).to(device) # (B, n_features, W)
            recon_tensor = model(batch_tensor) # (B, n_features, W)
            recon = recon_tensor.permute(0, 2, 1).cpu().numpy() # (B, W, n_features)
            reconstructed_list.append(recon)
            
    return np.vstack(reconstructed_list)

def get_per_timestep_reconstruction(data_windows, recon_windows, window_size, original_shape):
    """
    Reconstructs the full N x D time-series from sliding windows.
    We map each window reconstruction's last element to its corresponding timestep.
    The first window_size - 1 steps are padded with the first window's reconstruction.
    """
    N, D = original_shape
    reconstructed_full = np.zeros((N, D), dtype=np.float32)
    
    # Fill the steps from window_size - 1 to N - 1 with the last element of each window
    for i in range(len(recon_windows)):
        reconstructed_full[i + window_size - 1] = recon_windows[i, -1]
        
    # Pad the first window_size - 1 steps using the first window's reconstruction
    for i in range(window_size - 1):
        reconstructed_full[i] = recon_windows[0, i]
        
    return reconstructed_full

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load processed data
    train_windows = np.load(os.path.join(PROCESSED_DIR, "train.npy"))
    test_windows = np.load(os.path.join(PROCESSED_DIR, "test.npy"))
    
    raw_train = np.load(os.path.join(PROCESSED_DIR, "raw_train.npy"))
    raw_test = np.load(os.path.join(PROCESSED_DIR, "raw_test.npy"))
    
    n_features = train_windows.shape[2]
    
    # Load model
    model = TCNAutoencoder(
        n_features=n_features,
        latent_dim=latent_dim,
        tcn_layers=tcn_layers,
        kernel_size=tcn_kernel_size
    ).to(device)
    
    model_path = os.path.join(MODELS_DIR, "tcn_autoencoder.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}. Run scripts/train.py first.")
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    print("Model loaded successfully.")
    
    # Load scaler
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
        
    # Reconstruct train and test
    print("Reconstructing training and test sequences...")
    recon_train_windows = reconstruct_data(model, train_windows, device)
    recon_test_windows = reconstruct_data(model, test_windows, device)
    
    # Convert windows back to full time-series scale (normalized)
    train_scaled = scaler.transform(raw_train)
    test_scaled = scaler.transform(raw_test)
    
    train_recon_scaled = get_per_timestep_reconstruction(train_windows, recon_train_windows, window_size, raw_train.shape)
    test_recon_scaled = get_per_timestep_reconstruction(test_windows, recon_test_windows, window_size, raw_test.shape)
    
    # Inverse transform to get reconstructions in raw scale (for visualization)
    raw_recon_test = scaler.inverse_transform(test_recon_scaled)
    np.save(os.path.join(PROCESSED_DIR, "reconstructed_test.npy"), raw_recon_test)
    print("Saved raw scale test reconstructions.")
    
    # Compute per-timestep Mean Squared Error (in normalized scale)
    train_errors = np.mean((train_scaled - train_recon_scaled) ** 2, axis=1)
    test_errors = np.mean((test_scaled - test_recon_scaled) ** 2, axis=1)
    
    # Smooth errors using Exponential Moving Average (EMA) with span 10
    train_errors_smoothed = pd.Series(train_errors).ewm(span=10, adjust=False).mean().values
    test_errors_smoothed = pd.Series(test_errors).ewm(span=10, adjust=False).mean().values
    
    # Save anomaly scores
    anomaly_scores_df = pd.DataFrame({
        'timestamp': np.arange(len(test_errors)),
        'raw_error': test_errors,
        'smoothed_error': test_errors_smoothed
    })
    scores_path = os.path.join(RESULTS_DIR, "anomaly_scores.csv")
    anomaly_scores_df.to_csv(scores_path, index=False)
    print(f"Saved anomaly scores to {scores_path}")
    
    # -------------------------------------------------------------
    # Thresholding 1: Percentile
    # -------------------------------------------------------------
    percentile_threshold = np.percentile(train_errors_smoothed, percentile_q * 100)
    print(f"Percentile threshold ({percentile_q * 100}%): {percentile_threshold:.6f}")
    
    anomalies_perc = anomaly_scores_df[anomaly_scores_df['smoothed_error'] > percentile_threshold]
    anomalies_perc_df = anomalies_perc[['timestamp', 'smoothed_error']].rename(columns={'smoothed_error': 'anomaly_score'})
    perc_path = os.path.join(RESULTS_DIR, "anomalies_percentile.csv")
    anomalies_perc_df.to_csv(perc_path, index=False)
    print(f"Saved percentile anomalies to {perc_path} (count: {len(anomalies_perc_df)})")
    
    # -------------------------------------------------------------
    # Thresholding 2: Peak-Over-Threshold (POT)
    # -------------------------------------------------------------
    # 1. Select initial threshold u on train errors
    u = np.percentile(train_errors_smoothed, pot_init_q * 100)
    excesses = train_errors_smoothed[train_errors_smoothed > u] - u
    
    # 2. Fit GPD
    pot_threshold = percentile_threshold # default fallback
    try:
        if len(excesses) > 10:
            c, loc, scale = genpareto.fit(excesses, floc=0)
            # Define target anomaly probability P (e.g. 0.001)
            P_target = 0.001
            # PPF for probability of exceedance
            # P_target / (1 - pot_init_q) represents exceedance probability relative to GPD tail
            q_gpd = 1.0 - (P_target / (1.0 - pot_init_q))
            if 0.0 < q_gpd < 1.0:
                pot_threshold = u + genpareto.ppf(q_gpd, c, loc=loc, scale=scale)
                print(f"POT Threshold (GPD fit): {pot_threshold:.6f}")
            else:
                # If target probability exceeds initial tail size, fallback
                pot_threshold = u + genpareto.ppf(0.98, c, loc=loc, scale=scale)
                print(f"POT Threshold (GPD fallback PPF): {pot_threshold:.6f}")
        else:
            print("Warning: Too few excesses to fit GPD. Using 99.5th percentile fallback.")
            pot_threshold = np.percentile(train_errors_smoothed, 99.5)
    except Exception as e:
        print(f"Error fitting GPD: {e}. Using fallback threshold.")
        pot_threshold = np.percentile(train_errors_smoothed, 99.5)
        
    print(f"Final POT Threshold: {pot_threshold:.6f}")
    
    anomalies_pot = anomaly_scores_df[anomaly_scores_df['smoothed_error'] > pot_threshold]
    anomalies_pot_df = anomalies_pot[['timestamp', 'smoothed_error']].rename(columns={'smoothed_error': 'anomaly_score'})
    pot_path = os.path.join(RESULTS_DIR, "anomalies_pot.csv")
    anomalies_pot_df.to_csv(pot_path, index=False)
    print(f"Saved POT anomalies to {pot_path} (count: {len(anomalies_pot_df)})")
    
    # Save threshold info for the Streamlit app
    thresh_path = os.path.join(MODELS_DIR, "thresholds.json")
    with open(thresh_path, 'w') as f:
        json.dump({
            'percentile_threshold': float(percentile_threshold),
            'pot_threshold': float(pot_threshold)
        }, f)
    print(f"Saved thresholds info to {thresh_path}")

if __name__ == "__main__":
    main()
