import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import time

# Check device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# -------------------------------------------------------------
# Model Definitions
# -------------------------------------------------------------

class TCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        # PyTorch Conv1d padding must be 0 for manual causal padding
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            dilation=dilation,
            padding=0
        )
        self.padding1 = (kernel_size - 1) * dilation
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu1 = nn.ReLU()

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size,
            dilation=dilation,
            padding=0
        )
        self.padding2 = (kernel_size - 1) * dilation
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu2 = nn.ReLU()

        # Residual projection if channel dims mismatch
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, x):
        res = x
        
        # Block 1
        out = F.pad(x, (self.padding1, 0)) # Pad sequence dimension on the left
        out = self.conv1(out)
        out = self.bn1(out)
        out = self.relu1(out)
        
        # Block 2
        out = F.pad(out, (self.padding2, 0)) # Pad sequence dimension on the left
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu2(out)
        
        if self.residual_conv:
            res = self.residual_conv(res)
            
        return out + res


class CausalConvTranspose1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        # Transposed convolution with stride=1
        self.conv_transpose = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=1,
            dilation=dilation
        )
        self.padding = (kernel_size - 1) * dilation
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.conv_transpose(x)
        # Chomp the right side (future elements) to preserve causality and length L
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        out = self.bn(out)
        out = self.relu(out)
        return out


class TCNAutoencoder(nn.Module):
    def __init__(self, n_features, latent_dim, tcn_layers=3, kernel_size=3):
        super().__init__()
        
        # Encoder layers
        encoder_layers = []
        in_ch = n_features
        
        # Channel progression interpolation
        channels = []
        if tcn_layers == 1:
            channels = [latent_dim]
        else:
            for i in range(tcn_layers - 1):
                ch = max(latent_dim * 2, 32 // (2 ** i))
                channels.append(ch)
            channels.append(latent_dim)
            
        for i in range(tcn_layers):
            dilation = 2 ** i
            out_ch = channels[i]
            encoder_layers.append(TCNBlock(in_ch, out_ch, kernel_size, dilation=dilation))
            in_ch = out_ch
            
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder layers (mirrors the encoder)
        decoder_layers = []
        dec_channels = [n_features] + channels[:-1]
        dec_channels = dec_channels[::-1]
        
        in_ch = latent_dim
        for i in range(tcn_layers - 1):
            dilation = 2 ** (tcn_layers - 1 - i)
            out_ch = dec_channels[i]
            decoder_layers.append(CausalConvTranspose1d(in_ch, out_ch, kernel_size, dilation=dilation))
            in_ch = out_ch
            
        self.decoder_mid = nn.Sequential(*decoder_layers)
        
        # Last decoder layer (linear projection, no activation, no BN)
        self.last_conv = nn.ConvTranspose1d(
            in_ch,
            n_features,
            kernel_size,
            stride=1,
            dilation=1
        )
        self.last_padding = (kernel_size - 1) * 1

    def forward(self, x):
        # Input x shape: (batch_size, n_features, sequence_length)
        latent = self.encoder(x)
        out = self.decoder_mid(latent)
        out = self.last_conv(out)
        if self.last_padding > 0:
            out = out[:, :, :-self.last_padding]
        return out

# -------------------------------------------------------------
# Dataset and Training Loop
# -------------------------------------------------------------

class TimeSeriesDataset(Dataset):
    def __init__(self, data_path):
        # Loading numpy data of shape (num_windows, window_size, n_features)
        self.data = np.load(data_path)
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        # Convert to tensor and transpose to (n_features, window_size) for PyTorch Conv1d
        x = torch.tensor(self.data[idx], dtype=torch.float32)
        return x.permute(1, 0) # (n_features, window_size)

def main():
    # Load config
    CONFIG_PATH = os.path.join(os.path.dirname(__file__), '..', 'submission.json')
    with open(CONFIG_PATH, 'r') as f:
        config = json.load(f)
        
    hyperparams = config['model_hyperparameters']
    window_size = hyperparams['window_size']
    latent_dim = hyperparams['latent_dim']
    tcn_layers = hyperparams['tcn_layers']
    tcn_kernel_size = hyperparams['tcn_kernel_size']
    
    # Load training data
    train_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'train.npy'))
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training data not found at {train_path}. Run scripts/preprocess_data.py first.")
        
    dataset = TimeSeriesDataset(train_path)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    # Inspect first batch to find n_features
    first_batch = next(iter(dataloader))
    n_features = first_batch.shape[1] # shape is (batch_size, n_features, window_size)
    print(f"Features: {n_features}, Window Size: {window_size}")
    
    # Instantiate model
    model = TCNAutoencoder(
        n_features=n_features,
        latent_dim=latent_dim,
        tcn_layers=tcn_layers,
        kernel_size=tcn_kernel_size
    ).to(device)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # Training Loop
    epochs = 15
    print(f"Starting TCN Autoencoder training for {epochs} epochs...")
    start_time = time.time()
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch in dataloader:
            batch = batch.to(device)
            
            optimizer.zero_grad()
            reconstructed = model(batch)
            loss = criterion(reconstructed, batch)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * batch.size(0)
            
        epoch_loss /= len(dataset)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.6f}")
        
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Training completed in {elapsed_time:.2f} seconds.")
    
    # Save training time metadata for doc
    time_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'training_time.txt'))
    with open(time_path, 'w') as f:
        f.write(f"{elapsed_time:.2f}")
        
    # Save model
    model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'tcn_autoencoder.pth'))
    torch.save(model.state_dict(), model_path)
    print(f"Model weights saved to {model_path}")

if __name__ == "__main__":
    main()
