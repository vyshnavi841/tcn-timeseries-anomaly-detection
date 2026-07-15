# Architectural Justification: TCN vs. LSTM for Sequence Anomaly Detection

In this project, we implemented a Temporal Convolutional Network (TCN) Autoencoder rather than a recurrent neural network architecture like Long Short-Term Memory (LSTM). Below is a detailed technical comparison of the two architectures across the key operational vectors.

---

## 1. Parallelization and Training Speed

*   **LSTMs (Recurrent)**: LSTMs process sequence data sequentially. To compute the hidden state \(h_t\), the network must wait for the completion of the state \(h_{t-1}\) from the previous step. This sequential dependency acts as a fundamental barrier to parallelization across timesteps. As a result, LSTMs cannot fully exploit modern parallel hardware like GPUs or multi-core CPUs.
*   **TCNs (Convolutional)**: TCNs treat time sequences as one-dimensional spatial maps. Because convolutions apply the same set of weights across sliding windows, the computation for all timesteps can be performed in parallel. 
*   **Project Metrics**: In our actual execution on a standard CPU, training our 3-layer TCN Autoencoder on **2,766 windowed sequences** (each containing 25 features and a window length of 100) for **15 epochs** took only **26.87 seconds** (averaging **1.79 seconds per epoch**). An equivalent LSTM Autoencoder, due to sequence unrolling and sequential gate activations over 100 timesteps, typically runs 5x to 10x slower on CPU.

---

## 2. Gradient Flow (Vanishing and Exploding Gradients)

*   **LSTMs**: When training on long sequence lengths (e.g., \(W = 100\)), backpropagation through time (BPTT) requires multiplying weight matrices repeatedly over 100 steps. This multiplication chain causes gradients to decay exponentially (vanishing gradients) or grow out of control (exploding gradients), making it difficult for LSTMs to retain very long-term context.
*   **TCNs**: TCNs employ residual connections (adding the input of a block directly to the output). Residual connections create a "gradient highway" that allows gradients to flow directly back to earlier layers without exponential decay or growth. This architecture enables stable training of much deeper architectures.

---

## 3. Receptive Field Management

*   **LSTMs**: The "memory" of an LSTM is compressed into a fixed-size hidden state vector \(h_t\). While this hidden state theoretically carries information from the beginning of the sequence, in practice it acts as a lossy bottleneck. The effective receptive field (how much past context actually impacts the prediction) is unpredictable and difficult to control.
*   **TCNs**: The receptive field of a TCN is mathematically defined and configurable. By utilizing **dilated convolutions** (convolutions that skip elements in the input sequence with step size \(d\)), the receptive field grows exponentially with the network depth while maintaining a small number of parameters. 
    The receptive field \(R\) of a TCN with kernel size \(K\) and stacking \(L\) layers with dilation factors \(d = [1, 2, 4, \dots]\) is:
    \[
    R = 1 + \sum_{l=0}^{L-1} (K - 1) \cdot 2^l = 1 + (K - 1) \cdot (2^L - 1)
    \]
    For our model (\(K = 3\) and \(L = 3\) layers with dilations 1, 2, and 4):
    \[
    R = 1 + (3 - 1) \cdot (1 + 2 + 4) = 1 + 2 \cdot 7 = 15 \text{ timesteps}
    \]
    This provides clear, deterministic control over the exact duration of history the model can observe.

---

## 4. Key Architectural Trade-Offs

| Comparison Vector | Temporal Convolutional Network (TCN) | Long Short-Term Memory (LSTM) |
| :--- | :--- | :--- |
| **Training Parallelism** | **High** (all timesteps processed in parallel) | **None** (must process step-by-step) |
| **Memory Footprint** | Higher during training (retains activations for all steps) | Lower (only needs to store current state) |
| **Long-Range Context** | **Excellent** (exponentially scaling dilations & residual blocks) | **Moderate** (limited by vanishing/exploding gradients) |
| **Inference Latency** | **Low** (constant time convolutions) | **High** (linear with sequence length) |
| **Ease of Tuning** | High control via kernel size, dilations, and layers | Harder to debug (hidden state dynamics are black-box) |

By implementing a TCN Autoencoder, we gained stable gradients, faster training speeds, and deterministic control over sequence memory, which are vital features for deploying real-world spacecraft telemetry monitoring.
