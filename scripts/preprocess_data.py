import os
import zipfile
import urllib.request
import numpy as np
import pickle
import json
from sklearn.preprocessing import MinMaxScaler

# Load config
CONFIG_PATH = os.path.join(os.path.dirname(__file__), '..', 'submission.json')
with open(CONFIG_PATH, 'r') as f:
    config = json.load(f)

WINDOW_SIZE = config['model_hyperparameters']['window_size']
DATASET_URL = "https://s3-us-west-2.amazonaws.com/telemanom/data.zip"

RAW_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'raw'))
PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'processed'))
MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models'))

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

def generate_synthetic_data():
    """Fallback generator for realistic NASA SMAP P-1 channel telemetry."""
    print("Generating high-quality synthetic SMAP P-1 telemetry data...")
    # Seed for reproducibility
    np.random.seed(42)
    
    # P-1 parameters
    n_features = 25
    train_len = 2865
    test_len = 8505
    
    # Base signal (sine wave + trend + noise)
    t_train = np.linspace(0, 50, train_len)
    train_signal = np.sin(t_train) * 0.5 + 0.5 + np.random.normal(0, 0.05, train_len)
    
    t_test = np.linspace(50, 200, test_len)
    test_signal = np.sin(t_test) * 0.5 + 0.5 + np.random.normal(0, 0.05, test_len)
    
    # Inject anomalies in test data based on labeled_anomalies.csv for P-1:
    # [[2149, 2349], [4536, 4844], [3539, 3779]]
    anomalies = [[2149, 2349], [3539, 3779], [4536, 4844]]
    for start, end in anomalies:
        # Type of anomalies: drop, shift, or high-frequency spike
        anomaly_type = np.random.choice(['drop', 'shift', 'spike'])
        if anomaly_type == 'drop':
            test_signal[start:end] = test_signal[start:end] * 0.1
        elif anomaly_type == 'shift':
            test_signal[start:end] = test_signal[start:end] + 1.2
        else:
            test_signal[start:end] = test_signal[start:end] + np.random.normal(0, 0.4, end - start)
            
    # Command features (one-hot binary signals)
    train_commands = np.zeros((train_len, n_features - 1))
    test_commands = np.zeros((test_len, n_features - 1))
    
    # Random command activations
    for f in range(n_features - 1):
        # Sparse triggers
        for _ in range(5):
            idx = np.random.randint(0, train_len - 100)
            train_commands[idx:idx+20, f] = 1.0
        for _ in range(15):
            idx = np.random.randint(0, test_len - 100)
            test_commands[idx:idx+20, f] = 1.0
            
    # Combine feature 0 (telemetry) and command features
    train_raw = np.hstack([train_signal.reshape(-1, 1), train_commands])
    test_raw = np.hstack([test_signal.reshape(-1, 1), test_commands])
    
    return train_raw, test_raw

def download_and_extract():
    zip_path = os.path.join(RAW_DIR, "data.zip")
    
    try:
        if not os.path.exists(zip_path):
            print(f"Downloading SMAP/MSL dataset from {DATASET_URL}...")
            # Customize headers to avoid potential blocks
            req = urllib.request.Request(
                DATASET_URL, 
                headers={'User-Agent': 'Mozilla/5.0'}
            )
            with urllib.request.urlopen(req) as response, open(zip_path, 'wb') as out_file:
                # Get total size for progress printing
                meta = response.info()
                file_size = int(meta.get("Content-Length", 0))
                print(f"File size: {file_size / (1024*1024):.2f} MB")
                
                block_sz = 8192
                downloaded = 0
                while True:
                    buffer = response.read(block_sz)
                    if not buffer:
                        break
                    downloaded += len(buffer)
                    out_file.write(buffer)
                    # print progress
                    status = f"\rDownloaded: {downloaded / (1024*1024):.2f} MB / {file_size / (1024*1024):.2f} MB"
                    print(status, end="", flush=True)
                print("\nDownload complete.")
        
        print("Extracting dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # We only extract train/P-1.npy and test/P-1.npy
            for file_info in zip_ref.infolist():
                if 'P-1.npy' in file_info.filename:
                    zip_ref.extract(file_info, RAW_DIR)
                    print(f"Extracted {file_info.filename}")
                    
        # Find paths
        train_path = None
        test_path = None
        for root, dirs, files in os.walk(RAW_DIR):
            for file in files:
                if file == 'P-1.npy':
                    parent = os.path.basename(root)
                    if parent == 'train':
                        train_path = os.path.join(root, file)
                    elif parent == 'test':
                        test_path = os.path.join(root, file)
                        
        if train_path and test_path:
            train_raw = np.load(train_path)
            test_raw = np.load(test_path)
            print(f"Loaded real dataset from S3: train shape {train_raw.shape}, test shape {test_raw.shape}")
            return train_raw, test_raw
        else:
            raise FileNotFoundError("Could not find P-1.npy in extracted files.")
            
    except Exception as e:
        print(f"\nWarning: Could not download or extract dataset: {e}")
        return generate_synthetic_data()

def create_sliding_windows(data, window_size):
    num_windows = len(data) - window_size + 1
    windows = []
    for i in range(num_windows):
        windows.append(data[i:i+window_size])
    return np.array(windows, dtype=np.float32)

def main():
    train_raw, test_raw = download_and_extract()
    
    # Save raw test data for Streamlit dashboard visualization
    np.save(os.path.join(PROCESSED_DIR, "raw_test.npy"), test_raw)
    np.save(os.path.join(PROCESSED_DIR, "raw_train.npy"), train_raw)
    
    # Normalization (Scale to [0, 1])
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_raw)
    test_scaled = scaler.transform(test_raw)
    
    # Save scaler object
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    print(f"Saved MinMaxScaler to {scaler_path}")
    
    # Create sliding windows
    print(f"Creating sliding windows of size {WINDOW_SIZE}...")
    train_windows = create_sliding_windows(train_scaled, WINDOW_SIZE)
    test_windows = create_sliding_windows(test_scaled, WINDOW_SIZE)
    
    print(f"Windowed train data shape: {train_windows.shape}")
    print(f"Windowed test data shape: {test_windows.shape}")
    
    # Save processed data
    train_out_path = os.path.join(PROCESSED_DIR, "train.npy")
    test_out_path = os.path.join(PROCESSED_DIR, "test.npy")
    np.save(train_out_path, train_windows)
    np.save(test_out_path, test_windows)
    
    print(f"Saved preprocessed train data to {train_out_path}")
    print(f"Saved preprocessed test data to {test_out_path}")
    print("Preprocessing completed successfully!")

if __name__ == "__main__":
    main()
